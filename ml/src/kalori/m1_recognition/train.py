"""M1 eğitimi — linear probe (#7).

Omurga (SigLIP2-base) donuk. Üç bölümün embedding'leri BİR KEZ çıkarılıp diske yazılır (ml/checkpoints/m1/features/),
lineer baş bunların üstünde saniyeler içinde eğitilir. RTX 3050 (4 GB): toplam ~5-10 dk, ilk çalıştırmada indirme hariç.

  python -m kalori.m1_recognition.train probe
  python -m kalori.m1_recognition.train probe --data path/to/TurkishFoods-25 --workers 0

Yan etkiler (commit'lenir): contracts/classes.json (+ app/assets kopyası), configs/splits/turkishfoods25.json
Çıktılar (commit'lenmez): ml/checkpoints/m1/{probe.pt, probe_results.json, features/}
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from kalori.m1_recognition.common import (
    FoodClassifier,
    ImageDataset,
    check_classes,
    device,
    ece,
    load_backbone,
    load_splits,
    save_ckpt,
    topk_acc,
    write_split_manifest,
)

ML_DIR = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("KALORI_M1_OUT", ML_DIR / "checkpoints" / "m1"))
CONFIG = ML_DIR / "configs" / "m1.yaml"
SPLITS = ML_DIR / "configs" / "splits" / "turkishfoods25.json"


@torch.no_grad()
def extract(model: FoodClassifier, split, bs: int, workers: int) -> np.ndarray:
    dl = DataLoader(ImageDataset(split), batch_size=bs, num_workers=workers)
    dev = next(model.parameters()).device
    out, t0 = [], time.time()
    for i, (x, _) in enumerate(dl):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model.embed(x.to(dev)).float().cpu().numpy())
        if i % 20 == 0:
            print(f"  {i * bs}/{len(split.labels)}  {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(out)


def fit_head(xtr, ytr, xva, yva, n_classes, epochs=300, lr=1e-2, wd=1e-4):
    """Embedding'ler üstünde full-batch AdamW; en iyi val top-1'deki ağırlıklar döner."""
    dev = device()
    xtr_t, ytr_t, xva_t = (torch.tensor(a, device=dev) for a in (xtr, ytr, xva))
    head = torch.nn.Linear(xtr.shape[1], n_classes).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    best, best_state = -1.0, None
    for ep in range(epochs):
        opt.zero_grad()
        F.cross_entropy(head(xtr_t), ytr_t, label_smoothing=0.1).backward()
        opt.step()
        if ep % 10 == 9:
            with torch.no_grad():
                acc = float((head(xva_t).argmax(1).cpu().numpy() == yva).mean())
            if acc > best:
                best, best_state = acc, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.cpu(), best


def cmd_probe(a) -> dict:
    splits, names, info = load_splits(a.data, seed=a.seed)
    check_classes(names)
    write_split_manifest(SPLITS, splits, names, info)
    model = FoodClassifier(load_backbone(a.model), len(names)).to(device()).eval()
    fd = OUT / "features"
    fd.mkdir(parents=True, exist_ok=True)
    feats, ys = {}, {}
    for s in ("train", "val", "test"):
        f = fd / f"{s}.npy"
        if f.exists() and not a.refresh:
            feats[s] = np.load(f)
        else:
            print(f"[{s}] embedding çıkarılıyor…", flush=True)
            feats[s] = extract(model, splits[s], a.bs, a.workers)
            np.save(f, feats[s])
        ys[s] = np.array(splits[s].labels)
        np.save(fd / f"{s}_y.npy", ys[s])
    head, val_top1 = fit_head(feats["train"], ys["train"], feats["val"], ys["val"], len(names))
    model.head.load_state_dict(head.state_dict())
    with torch.no_grad():
        p_val = F.softmax(head(torch.tensor(feats["val"])), -1).numpy()
        p_te = F.softmax(head(torch.tensor(feats["test"])), -1).numpy()
    res = {
        "stage": "probe",
        "model": a.model,
        "data": a.data,
        **{f"val_{k}": v for k, v in topk_acc(p_val, ys["val"]).items()},
        **{f"test_{k}": v for k, v in topk_acc(p_te, ys["test"]).items()},
        "test_ece_uncalibrated": ece(p_te, ys["test"]),
    }
    print(json.dumps(res, indent=2))
    save_ckpt(OUT / "probe.pt", model, names, {"model": a.model, "data": a.data})
    (OUT / "probe_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def build_parser() -> argparse.ArgumentParser:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe"])
    ap.add_argument("--data", default=cfg["data"])
    ap.add_argument("--model", default=cfg["model"])
    ap.add_argument("--seed", type=int, default=cfg["split_seed"])
    ap.add_argument("--bs", type=int, default=cfg["probe"]["batch_size"])
    ap.add_argument("--workers", type=int, default=cfg["num_workers"], help="Windows'ta sorun çıkarsa 0")
    ap.add_argument("--refresh", action="store_true", help="embedding önbelleğini yeniden hesapla")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    return {"probe": cmd_probe}[a.stage](a)


if __name__ == "__main__":  # Windows DataLoader için şart
    main()
