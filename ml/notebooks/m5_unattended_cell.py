# Colab: #28'in kalanını gözetimsiz çalıştırır. Hücrenin tamamını bir kez çalıştırın.
# Sizden istenenler (Drive izni, GitHub token) EN BAŞTA sorulur; sonra uzun iş başlar, bırakıp gidebilirsiniz.
#
# Sırayla, her adım öncekinin çıktısı varsa atlanır (yarıda kalırsa hücreyi yeniden çalıştırmak güvenli):
#   1. git pull (T4 düzeltmesi #98)
#   2. eğitim verisi yoksa: şablonla üret (parafrazsız; rapora not düşülür)
#   3. temel model tahmini (pred_base.jsonl)        4. LoRA eğitimi (runs/fg-lora/merged)
#   5. LoRA tahmini (pred_lora.jsonl)               6. docs/rapor/08-m5-ajan.md "Sonuçlar" tablolarını yaz
#   7. .litertlm dönüşümü + SHA-256                 8. kaydet: Drive + GitHub dalı + Releases
# Her adımın çıktısı run_unattended.log'a ve Drive'a yazılır. Tarayıcı sekmesi açık kalsın (Colab ücretsiz sürümde
# sekme kapanınca oturumu bir süre sonra keser); bilgisayar uykuya geçmesin.

import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import urllib.error
import urllib.request
from getpass import getpass

ROOT = "/content/calorie-tracker"
ML = f"{ROOT}/ml"
os.chdir(ML)
LOG = f"{ML}/run_unattended.log"
BRANCH = "colab/m5-results"
TAG = "m5-fg-v1"
LITERTLM = "m5_functiongemma_dyn8.litertlm"
REPO = "ahmetefeceyhan/calorie-tracker"

# ---- 0. Başta sorulanlar -------------------------------------------------------------------------------------------
from google.colab import drive  # noqa: E402

drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/kalori-m5"
os.makedirs(OUT, exist_ok=True)

if "token" not in globals():  # 1. hücrede girildiyse oturumda duruyor
    token = getpass("GitHub token (Releases'a yükleme için 'contents: write' izni olmalı): ")


def log(msg: str) -> None:
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def run(cmd: str) -> None:
    log(f"$ {cmd}")
    with open(LOG, "a") as f:
        p = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, cwd=ML)
    if p.returncode != 0:
        raise RuntimeError(f"komut başarısız ({p.returncode}): {cmd} — ayrıntı {LOG}")


def save_to_drive() -> None:
    for f in ["pred_base.jsonl", "pred_lora.jsonl", LITERTLM, "run_unattended.log", "sonuclar.md"]:
        if os.path.exists(f):
            shutil.copy(f, OUT)
    rep = f"{ROOT}/docs/rapor/08-m5-ajan.md"
    if os.path.exists(rep):
        shutil.copy(rep, OUT)
    log(f"Drive'a kopyalandı → {OUT}")


notes: list[str] = []
try:
    # ---- 1. Güncel kod ---------------------------------------------------------------------------------------------
    run("git -C .. pull -q")
    run('pip install -q -e ".[agent]"')

    # ---- 2. Eğitim verisi ------------------------------------------------------------------------------------------
    if not os.path.exists(f"{ROOT}/data/processed/agent_dialogs_train.jsonl"):
        notes.append("Eğitim verisi oturumda yoktu; parafrazsız (yalnız şablon) üretildi.")
        log(notes[-1])
        run("python -m kalori.m5_agent.generate_dialogs")

    # ---- 3–5. Tahmin, eğitim, tahmin --------------------------------------------------------------------------------
    if not os.path.exists("pred_base.jsonl"):
        run("python -m kalori.m5_agent.finetune_functiongemma predict --out pred_base.jsonl")
    if not os.path.exists("runs/fg-lora/merged/config.json"):
        run("python -m kalori.m5_agent.finetune_functiongemma train --out runs/fg-lora")
    if not os.path.exists("pred_lora.jsonl"):
        run(
            "python -m kalori.m5_agent.finetune_functiongemma predict --model runs/fg-lora/merged --out pred_lora.jsonl"
        )
    save_to_drive()

    # ---- 6. Rapora sonuçlar ----------------------------------------------------------------------------------------
    sys.path.insert(0, f"{ML}/src")
    from kalori.m5_agent.dialogs import read_jsonl
    from kalori.m5_agent.evaluate import load_predictions, score

    gold = read_jsonl(f"{ROOT}/data/m5_agent/dialogs_test.jsonl")
    base = score(gold, load_predictions("pred_base.jsonl"))
    lora = score(gold, load_predictions("pred_lora.jsonl"))

    def pct(x: float) -> str:
        return f"%{x * 100:.1f}".replace(".", ",")

    def row(name: str, r: dict) -> str:
        return f"| {name} | {pct(r['invalid'])} | {pct(r['name_acc'])} | {pct(r['exact'])} |"

    cats = sorted(k for k in base if k != "all")
    per_cat = [
        "| kategori | n | araç adı (öncesi → sonrası) | tam eşleşme (öncesi → sonrası) |",
        "|---|---:|---:|---:|",
        *[
            f"| {k} | {base[k]['n']} | {pct(base[k]['name_acc'])} → {pct(lora[k]['name_acc'])} | "
            f"{pct(base[k]['exact'])} → {pct(lora[k]['exact'])} |"
            for k in cats
        ],
    ]
    gpu = subprocess.run(
        "nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True
    )
    section = "\n".join(
        [
            "## Sonuçlar",
            "",
            f"Test seti: `data/m5_agent/dialogs_test.jsonl`, {base['all']['n']} kayıt, elle yazılmış ve eğitimden ayrı "
            "(sızıntı kontrolü). Metrikler `python -m kalori.m5_agent.evaluate` ile; açgözlü çözümleme (sıcaklık 0).",
            f"Koşu: Colab, {gpu.stdout.strip() or 'GPU bilinmiyor'}, {datetime.date.today():%d.%m.%Y}.",
            *([""] + [f"_Not: {n}_" for n in notes] if notes else []),
            "",
            "| | geçersiz çıktı | araç adı doğruluğu | tam eşleşme |",
            "|---|---|---|---|",
            row("FunctionGemma 270M (fine-tune öncesi)", base["all"]),
            row("+ LoRA (bizim veri)", lora["all"]),
            "",
            "Kategori başına:",
            "",
            *per_cat,
            "",
            "_Yorum: Claude ile birlikte yazılacak._",
            "",
            "_Cihaz ölçümleri (#34):_ ilk cevap süresi, bellek, gerçek kullanımda düşme oranı ve nedenleri.",
            "",
        ]
    )
    rep = f"{ROOT}/docs/rapor/08-m5-ajan.md"
    text = open(rep, encoding="utf-8").read()
    new, n = re.subn(r"## Sonuçlar\n.*?(?=\n## Sınırlılıklar)", section.rstrip("\n") + "\n", text, flags=re.S)
    if n != 1:
        raise RuntimeError("08-m5-ajan.md'de '## Sonuçlar' … '## Sınırlılıklar' bulunamadı")
    open(rep, "w", encoding="utf-8").write(new)
    open("sonuclar.md", "w", encoding="utf-8").write(section)
    log("Sonuçlar rapora yazıldı:\n" + section)
    save_to_drive()

    # ---- 7. .litertlm dönüşümü -------------------------------------------------------------------------------------
    if not os.path.exists(LITERTLM):
        run('pip install -q "litert-torch==0.12.0" "protobuf>=7.36.1"')  # sentencepiece'in gencode'u 7.36
        run(
            "litert-torch export_hf runs/fg-lora/merged --output_dir=runs/fg-litertlm --bundle_litert_lm=True "
            "--litert_lm_model_type_override=function_gemma --use_jinja_template=True "
            "--quantization_recipe=dynamic_wi8_afp32 '--prefill_lengths=[256]' --cache_length=1024"
        )
        src = glob.glob("runs/fg-litertlm/*.litertlm")
        if len(src) != 1:
            raise RuntimeError(f"tek .litertlm bekleniyordu: {src}")
        shutil.copy(src[0], LITERTLM)
    sha = hashlib.sha256(open(LITERTLM, "rb").read()).hexdigest()
    size = os.path.getsize(LITERTLM)
    meta = {"sha256": sha, "bytes": size, "file": LITERTLM, "tag": TAG}
    open("litertlm.json", "w").write(json.dumps(meta, indent=2))
    log(f"model: {meta}")
    save_to_drive()
    shutil.copy("litertlm.json", OUT)

    # ---- 8a. Sonuçları GitHub dalına -------------------------------------------------------------------------------
    run(
        "git -C .. -c user.name='Efe (Colab)' -c user.email='ahmetefeceyhan@users.noreply.github.com' "
        f"checkout -q -B {BRANCH}"
    )
    shutil.copy("litertlm.json", f"{ROOT}/data/m5_agent/litertlm.json")
    for f in ["pred_base.jsonl", "pred_lora.jsonl"]:
        shutil.copy(f, f"{ROOT}/data/m5_agent/{f}")
    run(
        "git -C .. add docs/rapor/08-m5-ajan.md data/m5_agent/litertlm.json data/m5_agent/pred_base.jsonl "
        "data/m5_agent/pred_lora.jsonl"
    )
    run(
        "git -C .. -c user.name='Efe (Colab)' -c user.email='ahmetefeceyhan@users.noreply.github.com' "
        "commit -q -m 'M5: fine-tune sonuçları ve .litertlm özeti (Colab, gözetimsiz koşu)'"
    )
    try:
        run(f"git -C .. push -q -f origin {BRANCH}")
        log(f"GitHub dalı: {BRANCH}")
    except RuntimeError as e:
        log(f"Dala itilemedi (token yazma izni yok olabilir), sonuçlar Drive'da: {e}")

    # ---- 8b. .litertlm'i Releases'a --------------------------------------------------------------------------------
    def gh(method: str, url: str, data: bytes | None = None, ctype: str = "application/json") -> dict:
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("Content-Type", ctype)
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read() or b"{}")

    try:
        try:
            rel = gh("GET", f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}")
        except urllib.error.HTTPError:
            body = json.dumps({"tag_name": TAG, "name": "M5 FunctionGemma LoRA v1", "prerelease": True}).encode()
            rel = gh("POST", f"https://api.github.com/repos/{REPO}/releases", body)
        if not any(a["name"] == LITERTLM for a in rel.get("assets", [])):
            up = rel["upload_url"].split("{")[0] + f"?name={LITERTLM}"
            gh("POST", up, open(LITERTLM, "rb").read(), "application/octet-stream")
        log(f"Releases: https://github.com/{REPO}/releases/tag/{TAG}")
    except Exception as e:  # noqa: BLE001
        log(f"Releases'a yüklenemedi (token yazma izni?), dosya Drive'da: {e}")

    log("BİTTİ. Claude'a yazın: 'Colab bitti'.")
except Exception:
    log("HATA:\n" + traceback.format_exc())
    save_to_drive()
    raise
