"""M1 — test setinde değerlendirme: PyTorch + her .tflite biçimi (#22).

Ölçülenler: top-1/3/5, ECE, PyTorch ile tahmin uyuşması, embedding kosinüs benzerliği, boyut, CPU gecikmesi (medyan).
Girdi PyTorch'a da .tflite'a da AYNI yoldan verilir (nhwc01 = uygulamadaki ön işleme); fark yalnızca modelden.
.tflite kısmı ai-edge-litert ister (Linux/WSL/macOS); Windows'ta --no-tflite.

  python -m kalori.m1_recognition.eval                   # PyTorch + ml/checkpoints/m1/litert/*.tflite
  python -m kalori.m1_recognition.eval --limit 500       # hızlı deneme
Çıktı: ml/checkpoints/m1/eval.json, eval.md (rapora yapıştırılır), confusion.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from kalori.m1_recognition import train
from kalori.m1_recognition.common import ExportWrapper, Split, device, ece, load_ckpt, load_splits, nhwc01, topk_acc


class _NHWC(Dataset):
    def __init__(self, s: Split):
        self.s = s

    def __len__(self):
        return len(self.s.labels)

    def __getitem__(self, i):
        return torch.from_numpy(nhwc01(self.s.items[i])[0]), self.s.labels[i]


@torch.no_grad()
def eval_torch(wrapper: ExportWrapper, split: Split, bs: int, workers: int):
    dev = device()
    wrapper.to(dev).eval()
    probs, embs = [], []
    for x, _ in DataLoader(_NHWC(split), batch_size=bs, num_workers=workers):
        p, e = wrapper(x.to(dev))
        probs.append(p.float().cpu().numpy())
        embs.append(e.float().cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def eval_tflite(path: Path, split: Split, threads: int, n_classes: int):
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    outs = it.get_output_details()
    probs, embs, times = [], [], []
    for item in split.items:
        it.set_tensor(inp, nhwc01(item))
        t = time.perf_counter()
        it.invoke()
        times.append(time.perf_counter() - t)
        o = [it.get_tensor(d["index"])[0] for d in outs]  # çıktılar ŞEKLE göre ayrılır (sözleşme)
        probs.append(next(a for a in o if a.shape[-1] == n_classes))
        embs.append(next(a for a in o if a.shape[-1] != n_classes))
    return np.stack(probs), np.stack(embs), float(np.median(times) * 1000)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--litert-dir", default=None)
    ap.add_argument("--no-tflite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="test setinden rastgele N örnek (0 = hepsi)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)

    name = a.ckpt or ("finetune" if (train.OUT / "finetune.pt").exists() else "probe")
    model, st = load_ckpt(train.OUT / f"{name}.pt")
    names = st["names"]
    test = load_splits(st["cfg"]["data"])[0]["test"]
    if a.limit and a.limit < len(test.labels):
        idx = np.random.default_rng(0).choice(len(test.labels), a.limit, replace=False)
        test = Split([test.items[i] for i in idx], [test.labels[i] for i in idx])
    y = np.array(test.labels)

    rows = {}
    p_ref, e_ref = eval_torch(ExportWrapper(model.float(), st["temperature"]), test, a.bs, a.workers)
    rows["pytorch"] = {**topk_acc(p_ref, y), "ece": ece(p_ref, y)}

    ld = Path(a.litert_dir) if a.litert_dir else train.OUT / "litert"
    if not a.no_tflite and (ld / "m1_meta.json").exists():
        meta = json.loads((ld / "m1_meta.json").read_text(encoding="utf-8"))
        for fmt, f in meta["files"].items():
            print(f"{fmt} değerlendiriliyor…", flush=True)
            p, e, ms = eval_tflite(ld / f["file"], test, a.threads, len(names))
            cos = (e * e_ref).sum(1) / (np.linalg.norm(e, axis=1) * np.linalg.norm(e_ref, axis=1))
            rows[fmt] = {
                **topk_acc(p, y),
                "ece": ece(p, y),
                "agree_pytorch": float((p.argmax(1) == p_ref.argmax(1)).mean()),
                "emb_cos_mean": float(cos.mean()),
                "mb": f["bytes"] / 1e6,
                "cpu_ms_median": ms,
            }

    cm = np.zeros((len(names), len(names)), int)
    for t, pr in zip(y, p_ref.argmax(1), strict=True):
        cm[t, pr] += 1
    np.savetxt(train.OUT / "confusion.csv", cm, fmt="%d", delimiter=",", header=",".join(names), comments="")
    off = sorted(
        ((cm[i, j], names[i], names[j]) for i in range(len(names)) for j in range(len(names)) if i != j and cm[i, j]),
        reverse=True,
    )[:10]
    per_class = {names[i]: float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(len(names))}

    res = {
        "ckpt": name,
        "n_test": int(len(y)),
        "temperature": st["temperature"],
        "rows": rows,
        "worst_classes": sorted(per_class.items(), key=lambda kv: kv[1])[:5],
        "top_confusions": [{"true": t, "pred": p, "n": int(n)} for n, t, p in off],
    }
    (train.OUT / "eval.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = ["top1", "top3", "top5", "ece", "agree_pytorch", "emb_cos_mean", "mb", "cpu_ms_median"]
    md = ["| model | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for k, r in rows.items():
        md.append(f"| {k} | " + " | ".join(f"{r[c]:.4g}" if c in r else "—" for c in cols) + " |")
    (train.OUT / "eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print("En çok karışanlar:", res["top_confusions"][:5])
    return res


if __name__ == "__main__":
    main()
