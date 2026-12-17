"""M1 eğitimi — linear probe (#7) ve fine-tune (#13).

Omurga (SigLIP2-base) donuk. Üç bölümün embedding'leri BİR KEZ çıkarılıp diske yazılır (ml/checkpoints/m1/features/),
lineer baş bunların üstünde saniyeler içinde eğitilir. RTX 3050 (4 GB): toplam ~5-10 dk, ilk çalıştırmada indirme hariç.

  python -m kalori.m1_recognition.train probe
  python -m kalori.m1_recognition.train probe --data path/to/TurkishFoods-25 --workers 0

Fine-tune: son N blok + MAP pooler + baş; augmentasyon, AMP, grad accumulation. Baş probe.pt'den başlar.
  python -m kalori.m1_recognition.train finetune                 # configs/m1.yaml → finetune
  python -m kalori.m1_recognition.train finetune --grad-ckpt     # VRAM yetmezse
Epoch süresi ilk 50 adımın çıktısından görülür (RTX 3050'de birkaç dk beklenir).
En iyi val top-1'deki ağırlıklar finetune.pt'ye yazılır.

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
    Split,
    check_classes,
    device,
    ece,
    load_backbone,
    load_ckpt,
    load_splits,
    save_ckpt,
    topk_acc,
    train_augment,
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


@torch.no_grad()
def predict_logits(model: FoodClassifier, split: Split, bs: int, workers: int) -> tuple[torch.Tensor, np.ndarray]:
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for x, _ in DataLoader(ImageDataset(split), batch_size=bs, num_workers=workers):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            logits, _ = model(x.to(dev))
        out.append(logits.float().cpu())
    return torch.cat(out), np.array(split.labels)


def cmd_finetune(a) -> dict:
    splits, names, _ = load_splits(a.data, seed=a.seed)
    check_classes(names)
    dev = device()
    torch.manual_seed(a.seed)
    model = FoodClassifier(load_backbone(a.model), len(names))
    if (OUT / "probe.pt").exists():  # baş probe'dan başlar: daha hızlı ve kararlı
        model.head.load_state_dict(torch.load(OUT / "probe.pt", map_location="cpu", weights_only=False)["head"])
    else:
        print("UYARI: probe.pt yok; baş rastgele başlıyor (önce `train probe` önerilir)")

    vt = getattr(model.backbone, "vision_model", model.backbone)  # transformers 4.x: .vision_model, 5.x: doğrudan
    for p in model.backbone.parameters():
        p.requires_grad = False
    blocks = vt.encoder.layers
    trainable = list(blocks[len(blocks) - a.unfreeze :]) if a.unfreeze > 0 else []
    trainable += [vt.post_layernorm] + ([vt.head] if hasattr(vt, "head") else [])
    for m in trainable:
        for p in m.parameters():
            p.requires_grad = True
    model.to(dev)
    if a.grad_ckpt:
        model.backbone.gradient_checkpointing_enable()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"eğitilen parametre: {n_train / 1e6:.1f} M (son {a.unfreeze} blok + pooler + baş)")

    params = [
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": a.lr_backbone},
        {"params": model.head.parameters(), "lr": a.lr_head},
    ]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    dl = DataLoader(
        ImageDataset(splits["train"], train_augment()),
        batch_size=a.bs,
        shuffle=True,
        num_workers=a.workers,
        drop_last=True,
        persistent_workers=a.workers > 0,
    )
    steps = max(1, a.epochs * len(dl) // a.accum)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr_backbone, a.lr_head], total_steps=steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    best, history = -1.0, []
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        for i, (x, y) in enumerate(dl):
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                logits, _ = model(x.to(dev))
                loss = F.cross_entropy(logits, y.to(dev), label_smoothing=0.1) / a.accum
            scaler.scale(loss).backward()
            if (i + 1) % a.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched.last_epoch < steps:
                    sched.step()
            if i % 50 == 0:
                print(f"ep{ep} {i}/{len(dl)} loss={loss.item() * a.accum:.3f} {time.time() - t0:.0f}s", flush=True)
        logits, yv = predict_logits(model, splits["val"], a.bs * 2, a.workers)
        acc = topk_acc(F.softmax(logits, -1).numpy(), yv)
        history.append({"epoch": ep, **acc, "sec": round(time.time() - t0)})
        print(f"ep{ep} val {acc}", flush=True)
        if acc["top1"] > best:
            best = acc["top1"]
            cfg = {"model": a.model, "data": a.data, "unfreeze": a.unfreeze, "epoch": ep}
            save_ckpt(OUT / "finetune.pt", model, names, cfg, backbone_trained=True)

    model, _ = load_ckpt(OUT / "finetune.pt", dev)
    lt, yt = predict_logits(model, splits["test"], a.bs * 2, a.workers)
    pt = F.softmax(lt, -1).numpy()
    res = {
        "stage": "finetune",
        "model": a.model,
        "unfreeze": a.unfreeze,
        "best_val_top1": best,
        **{f"test_{k}": v for k, v in topk_acc(pt, yt).items()},
        "test_ece_uncalibrated": ece(pt, yt),
        "history": history,
    }
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    (OUT / "finetune_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def build_parser() -> argparse.ArgumentParser:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["probe", "finetune"])
    ap.add_argument("--data", default=cfg["data"])
    ap.add_argument("--model", default=cfg["model"])
    ap.add_argument("--seed", type=int, default=cfg["split_seed"])
    ap.add_argument("--bs", type=int, default=None, help="varsayılan: m1.yaml → <stage>.batch_size")
    ap.add_argument("--workers", type=int, default=cfg["num_workers"], help="Windows'ta sorun çıkarsa 0")
    ap.add_argument("--refresh", action="store_true", help="probe: embedding önbelleğini yeniden hesapla")
    ft = cfg["finetune"]
    ap.add_argument("--unfreeze", type=int, default=ft["unfreeze_last_blocks"])
    ap.add_argument("--epochs", type=int, default=ft["epochs"])
    ap.add_argument("--accum", type=int, default=ft["grad_accum"])
    ap.add_argument("--lr-backbone", type=float, default=ft["lr_backbone"])
    ap.add_argument("--lr-head", type=float, default=ft["lr_head"])
    ap.add_argument("--grad-ckpt", action="store_true", default=ft["grad_checkpointing"])
    ap.set_defaults(_cfg=cfg)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.bs is None:
        a.bs = a._cfg[a.stage]["batch_size"]
    return {"probe": cmd_probe, "finetune": cmd_finetune}[a.stage](a)


if __name__ == "__main__":  # Windows DataLoader için şart
    main()
