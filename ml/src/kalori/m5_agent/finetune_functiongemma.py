"""FunctionGemma 270M LoRA fine-tune (#28, Rol A). Colab'de (ücretsiz T4) çalışır; adımlar `docs/AJAN_DIYALOG.md`.

    pip install -e ".[agent]"
    # 1) fine-tune ÖNCESİ metrik (temel model):
    python -m kalori.m5_agent.finetune_functiongemma predict --model google/functiongemma-270m-it --out pred_base.jsonl
    python -m kalori.m5_agent.evaluate ../data/m5_agent/dialogs_test.jsonl pred_base.jsonl
    # 2) LoRA (eğitim verisi: generate_dialogs çıktısı, data/processed/agent_dialogs_{train,val}.jsonl):
    python -m kalori.m5_agent.finetune_functiongemma train --out runs/fg-lora
    # 3) fine-tune SONRASI metrik:
    python -m kalori.m5_agent.finetune_functiongemma predict --model runs/fg-lora/merged --out pred_lora.jsonl
    python -m kalori.m5_agent.evaluate ../data/m5_agent/dialogs_test.jsonl pred_lora.jsonl

Sonra `runs/fg-lora/merged` LiteRT-LM (`.litertlm`) biçimine çevrilir (Google'ın FunctionGemma → LiteRT-LM
dönüşüm talimatı; sürüm notu rapora yazılır) ve Releases'a SHA-256 ile yüklenir (`manifest.json`: `m5_functiongemma`).

Girdi biçimi CİHAZLA AYNI olmalı (Dart `LlmBackend` uygulaması da bunu üretir):
- developer mesajı: [DEVELOPER_PROMPT] + araç bildirimleri (`contracts/tools.json` → [tool_declarations]),
- user mesajı: `context_prompt(ctx)` + "\\n" + kullanıcının metni ([user_message]),
- hedef: araç çağrıları; çağrı yoksa kısa bir metin cevabı ([NO_CALL_REPLY]).
Modelin çağrı biçimi tokenizer'ın sohbet şablonundan gelir; [parse_function_calls] onu `evaluate.py`'nin beklediği
`[{"name", "arguments"}]` listesine çevirir.

Ağır kütüphaneler (torch, transformers, peft, trl) yalnızca train/predict içinde import edilir; biçim fonksiyonları
CPU'da ve testte bağımsız çalışır.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from kalori.contracts import tools
from kalori.m5_agent.dialogs import TEST_SET, context_prompt, read_jsonl, validate_call, write_jsonl

BASE_MODEL = "google/functiongemma-270m-it"
# FunctionGemma, fonksiyon çağrısını bu developer cümlesiyle açar (model kartı).
DEVELOPER_PROMPT = "You are a model that can do function calling with the following functions"
# Konu dışı metinde ("selam") hedef: araç çağırmamak. Model kısa bir metin üretir; değerlendirme "çağrı yok" sayar.
NO_CALL_REPLY = "Bu mesaj için bir işlem yapmam gerekmiyor."

ROOT = Path(__file__).resolve().parents[4]
TRAIN = ROOT / "data" / "processed" / "agent_dialogs_train.jsonl"
VAL = ROOT / "data" / "processed" / "agent_dialogs_val.jsonl"


def tool_declarations() -> list[dict]:
    """`tools.json` → Hugging Face sohbet şablonunun beklediği fonksiyon bildirimleri.

    `enum`'u olan ama tipi yazılmamış parametrelere `"type": "string"` eklenir (şablonlar tipi zorunlu bekler).
    `returns` ve şablonun tanımadığı alanlar atılır."""
    out = []
    for t in tools():
        params = json.loads(json.dumps(t["parameters"]))
        for p in params.get("properties", {}).values():
            if "enum" in p and "type" not in p:
                p["type"] = "string"
        params.setdefault("required", [])
        out.append(
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": params}}
        )
    return out


def user_message(rec: dict) -> str:
    """Modelin gördüğü kullanıcı mesajı: bağlam (tek satır JSON) + yeni satır + metin."""
    return f"{context_prompt(rec['context'])}\n{rec['user_text']}"


def messages(rec: dict, *, with_answer: bool) -> list[dict]:
    """Bir kaydın sohbet mesajları. [with_answer] → eğitim hedefi (asistanın araç çağrıları) da eklenir."""
    msgs: list[dict] = [
        {"role": "developer", "content": DEVELOPER_PROMPT},
        {"role": "user", "content": user_message(rec)},
    ]
    if with_answer:
        if rec["calls"]:
            msgs.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                        for c in rec["calls"]
                    ],
                }
            )
        else:
            msgs.append({"role": "assistant", "content": NO_CALL_REPLY})
    return msgs


_CALL_RE = re.compile(r"<start_function_call>\s*call:([A-Za-z_]\w*)\s*\{(.*?)\}\s*<end_function_call>", re.S)
_ESC = "<escape>"


def _parse_value(raw: str) -> object:
    raw = raw.strip()
    if raw.startswith(_ESC) and raw.endswith(_ESC) and len(raw) >= 2 * len(_ESC):
        return raw[len(_ESC) : -len(_ESC)]
    if raw in ("true", "false"):
        return raw == "true"
    if raw == "null":
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _split_args(body: str) -> list[str]:
    """`a:1,b:<escape>x, y<escape>` → ["a:1", "b:<escape>x, y<escape>"]: kaçışlı metinlerin içindeki virgülde bölmez."""
    parts, buf, inside, i = [], [], False, 0
    while i < len(body):
        if body.startswith(_ESC, i):
            inside = not inside
            buf.append(_ESC)
            i += len(_ESC)
            continue
        ch = body[i]
        if ch == "," and not inside:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    if "".join(buf).strip():
        parts.append("".join(buf))
    return parts


def parse_function_calls(text: str) -> list[dict] | None:
    """Modelin ham çıktısı → `[{"name", "arguments"}]`; çağrı yoksa []; çözülemiyorsa ya da bir çağrı tools.json'a
    uymuyorsa None (= geçersiz çıktı).

    Biçimler: FunctionGemma'nın `<start_function_call>call:ad{k:v,...}<end_function_call>` blokları (metin değerleri
    `<escape>...<escape>` arasında); bu yoksa JSON dizisi/nesnesi; ikisi de yoksa düz metin = çağrı yok."""
    calls: list[dict] = []
    if "<start_function_call>" in text:
        for name, body in _CALL_RE.findall(text):
            args: dict = {}
            for part in _split_args(body):
                key, sep, value = part.partition(":")
                if not sep or not key.strip():
                    return None
                args[key.strip()] = _parse_value(value)
            calls.append({"name": name, "arguments": args})
        if not calls:
            return None  # blok açıldı ama çözülemedi
    else:
        stripped = text.strip()
        if stripped.startswith(("[", "{")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return None
            calls = parsed if isinstance(parsed, list) else [parsed]
        else:
            return []
    try:
        for c in calls:
            validate_call(c)
    except (ValueError, TypeError):
        return None
    return calls


def format_function_calls(calls: list[dict]) -> str:
    """[parse_function_calls]'ın tersi (testler ve hata ayıklama için); eğitim hedefini şablon üretir, bu değil."""
    out = []
    for c in calls:
        args = []
        for k, v in c["arguments"].items():
            if isinstance(v, str):
                args.append(f"{k}:{_ESC}{v}{_ESC}")
            elif isinstance(v, bool):
                args.append(f"{k}:{'true' if v else 'false'}")
            else:
                args.append(f"{k}:{v}")
        out.append(f"<start_function_call>call:{c['name']}{{{','.join(args)}}}<end_function_call>")
    return "".join(out)


def _render(tokenizer, rec: dict, *, with_answer: bool) -> str:
    return tokenizer.apply_chat_template(
        messages(rec, with_answer=with_answer),
        tools=tool_declarations(),
        tokenize=False,
        add_generation_prompt=not with_answer,
    )


def use_bf16(cuda: bool, capability: tuple[int, int] | None) -> bool:
    """bfloat16 yalnızca donanımda gerçekten varsa (compute capability ≥ 8.0: A100, L4, H100…).

    `torch.cuda.is_bf16_supported()` yeni PyTorch'ta T4'te (7.5) de True döner (öykünme), ama trl'nin parçalı
    logprob çekirdeği bf16 girdi + fp32 çıktı matris çarpımı ister ve T4'te çöker. T4'te float32: 270M model için
    bellek (~1 GB ağırlık) ve hız sorun değil.
    """
    return cuda and capability is not None and capability[0] >= 8


def _dtype():
    import torch

    cuda = torch.cuda.is_available()
    return torch.bfloat16 if use_bf16(cuda, torch.cuda.get_device_capability() if cuda else None) else torch.float32


def predict(model_path: str, test_path: Path, out_path: Path, max_new_tokens: int = 128) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=_dtype(), device_map="auto")
    model.eval()
    rows = []
    for rec in read_jsonl(test_path):
        prompt = _render(tok, rec, with_answer=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        text = tok.decode(gen[0][ids["input_ids"].shape[1] :], skip_special_tokens=False)
        calls = parse_function_calls(text)
        # evaluate.py: "calls" doğrulanmış liste, "output" ham metin (çözülemeyen = geçersiz sayılır).
        rows.append({"id": rec["id"], "calls": calls} if calls is not None else {"id": rec["id"], "output": text})
    n = write_jsonl(out_path, rows)
    print(f"{n} tahmin → {out_path}")


def train(out_dir: Path, *, epochs: float, lr: float, rank: int, base: str = BASE_MODEL) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(base)

    def ds(path: Path) -> Dataset:
        return Dataset.from_list([{"text": _render(tok, r, with_answer=True)} for r in read_jsonl(path)])

    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=_dtype(), device_map="auto")
    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds(TRAIN),
        eval_dataset=ds(VAL),
        peft_config=LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules="all-linear"),
        args=SFTConfig(
            output_dir=str(out_dir),
            num_train_epochs=epochs,
            learning_rate=lr,
            per_device_train_batch_size=16,
            gradient_accumulation_steps=1,
            eval_strategy="epoch",
            save_strategy="epoch",
            logging_steps=20,
            bf16=model.dtype == torch.bfloat16,
            report_to=[],
        ),
    )
    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out_dir / "merged")
    tok.save_pretrained(out_dir / "merged")
    print(f"birleştirilmiş model → {out_dir / 'merged'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="test setinde tahmin (evaluate.py girdisi)")
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--test", type=Path, default=TEST_SET)
    p.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train", help="LoRA fine-tune + birleştirme")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=float, default=3)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        predict(a.model, a.test, a.out)
    else:
        train(a.out, epochs=a.epochs, lr=a.lr, rank=a.rank)


if __name__ == "__main__":
    main()
