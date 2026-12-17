"""M1 — temperature scaling (val seti) + ECE (#13). Sonuç checkpoint'in içine yazılır; export bunu grafa gömer.

  python -m kalori.m1_recognition.calibrate                 # finetune.pt varsa onu, yoksa probe.pt'yi kalibre eder
  python -m kalori.m1_recognition.calibrate --ckpt probe

Çıktı: ml/checkpoints/m1/<ckpt>_calibration.json — T, ECE önce/sonra, güvenilirlik diyagramı kutuları (rapor için)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from kalori.m1_recognition import train
from kalori.m1_recognition.common import device, ece, load_ckpt, load_splits, topk_acc


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """NLL'i minimize eden tek skaler T (log uzayında, LBFGS)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def reliability(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    conf, acc = probs.max(1), (probs.argmax(1) == y)
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append(
                {
                    "lo": float(lo),
                    "hi": float(hi),
                    "n": int(m.sum()),
                    "conf": float(conf[m].mean()),
                    "acc": float(acc[m].mean()),
                }
            )
    return out


@torch.no_grad()
def val_test_logits(name: str, bs: int, workers: int):
    path = train.OUT / f"{name}.pt"
    model, st = load_ckpt(path, device())
    fd = train.OUT / "features"
    if not st["backbone_trained"] and (fd / "val.npy").exists():  # probe: embedding önbelleğinden saniyeler
        head = model.head.cpu()
        return (
            {s: (head(torch.tensor(np.load(fd / f"{s}.npy"))), np.load(fd / f"{s}_y.npy")) for s in ("val", "test")},
            st,
            path,
        )
    splits, _, _ = load_splits(st["cfg"]["data"])
    return {s: train.predict_logits(model, splits[s], bs, workers) for s in ("val", "test")}, st, path


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="probe | finetune (varsayılan: finetune varsa o)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    name = a.ckpt or ("finetune" if (train.OUT / "finetune.pt").exists() else "probe")
    out, st, path = val_test_logits(name, a.bs, a.workers)
    lv, yv = out["val"]
    t = fit_temperature(lv, torch.tensor(yv))
    lt, yt = out["test"]
    p1, pt = F.softmax(lt, -1).numpy(), F.softmax(lt / t, -1).numpy()
    res = {
        "ckpt": name,
        "temperature": t,
        "test_ece_before": ece(p1, yt),
        "test_ece_after": ece(pt, yt),
        "test_nll_before": float(F.cross_entropy(lt, torch.tensor(yt))),
        "test_nll_after": float(F.cross_entropy(lt / t, torch.tensor(yt))),
        **{f"test_{k}": v for k, v in topk_acc(pt, yt).items()},
        "reliability_before": reliability(p1, yt),
        "reliability_after": reliability(pt, yt),
    }
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("reliability")}, indent=2))
    st["temperature"] = t
    torch.save(st, path)
    (train.OUT / f"{name}_calibration.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
