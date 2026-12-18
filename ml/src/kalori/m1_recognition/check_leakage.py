"""Veri sızıntısı kontrolü: train ile val/test arasında aynı ya da neredeyse aynı görüntü var mı?

İnternetten toplanan setlerde aynı fotoğrafın farklı boyut/sıkıştırmayla birden çok bölüme düşmesi yaygındır ve test
doğruluğunu şişirir. Üç ölçüt:
  1. piksel özdeşliği  : 64x64'e küçültülmüş gri görüntünün md5'i (yeniden kaydedilmiş kopyalar)
  2. dHash            : 64 bitlik algısal özet, Hamming ≤ --hash-thr (kırpma/renk farkı az olan kopyalar)
  3. embedding         : SigLIP2 (donuk) embedding kosinüsü ≥ --cos-thr (en güçlü; probe önbelleğini kullanır)
Sonra şüpheli test örnekleri çıkarılıp "temiz" test doğruluğu hesaplanır (probe başıyla).

  python -m kalori.m1_recognition.check_leakage            # önce `train probe` çalışmış olmalı (önbellek)
Çıktı: ml/checkpoints/m1/leakage.json, leakage_pairs.jpg (en şüpheli 24 çift; gözle kontrol için)
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from kalori.m1_recognition import train
from kalori.m1_recognition.common import load_ckpt, load_image, load_splits, topk_acc


def fingerprints(split) -> tuple[list[str], np.ndarray]:
    md5s, hashes = [], []
    for i, item in enumerate(split.items):
        g = load_image(item).convert("L")
        md5s.append(hashlib.md5(np.asarray(g.resize((64, 64), Image.BOX)).tobytes()).hexdigest())
        a = np.asarray(g.resize((9, 8), Image.BOX), np.int16)
        hashes.append(np.packbits((a[:, 1:] > a[:, :-1]).ravel()).view(np.uint64)[0])
        if i % 2000 == 0:
            print(f"  {i}/{len(split.items)}", flush=True)
    return md5s, np.array(hashes, np.uint64)


def min_hamming(q: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.bitwise_count(q[:, None] ^ ref[None, :])
    return d.min(1), d.argmin(1)


def thumb(item, size=128) -> Image.Image:
    return load_image(item).resize((size, size), Image.BOX)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cos-thr", type=float, default=0.95)
    ap.add_argument("--hash-thr", type=int, default=4)
    a = ap.parse_args(argv)

    fd = train.OUT / "features"
    if not (fd / "train.npy").exists():
        raise SystemExit("Önce `python -m kalori.m1_recognition.train probe` (embedding önbelleği gerekli).")
    model, st = load_ckpt(train.OUT / "probe.pt")
    splits, names, _ = load_splits(st["cfg"]["data"])
    emb = {s: F.normalize(torch.tensor(np.load(fd / f"{s}.npy")), dim=1) for s in ("train", "val", "test")}
    ys = {s: np.array(splits[s].labels) for s in emb}

    fp = {}
    for s in ("train", "val", "test"):
        print(f"[{s}] parmak izleri…", flush=True)
        fp[s] = fingerprints(splits[s])
    train_md5 = {m: i for i, m in enumerate(fp["train"][0])}

    res = {"thresholds": {"cos": a.cos_thr, "hamming": a.hash_thr}, "n": {s: len(ys[s]) for s in ys}}
    pairs = []
    for s in ("val", "test"):
        exact = np.array([m in train_md5 for m in fp[s][0]])
        hd, hj = min_hamming(fp[s][1], fp["train"][1])
        sim = emb[s] @ emb["train"].T
        cos, cj = sim.max(1)
        cos, cj = cos.numpy(), cj.numpy()
        near = exact | (hd <= a.hash_thr) | (cos >= a.cos_thr)
        res[s] = {
            "exact_pixel_dup": int(exact.sum()),
            "dhash_dup": int((hd <= a.hash_thr).sum()),
            "emb_cos_ge_thr": int((cos >= a.cos_thr).sum()),
            "emb_cos_ge_0.98": int((cos >= 0.98).sum()),
            "any_suspect": int(near.sum()),
            "suspect_frac": float(near.mean()),
            "suspect_label_mismatch": int((near & (ys[s] != ys["train"][cj])).sum()),
            "nn_cos_quantiles": {q: float(np.quantile(cos, q)) for q in (0.5, 0.9, 0.99)},
        }
        if s == "test":
            with torch.no_grad():
                p = F.softmax(model.head(torch.tensor(np.load(fd / "test.npy"))) / st["temperature"], -1).numpy()
            res["test"]["probe_top1_all"] = topk_acc(p, ys["test"], ks=(1,))["top1"]
            res["test"]["probe_top1_clean"] = topk_acc(p[~near], ys["test"][~near], ks=(1,))["top1"]
            res["test"]["probe_top1_suspect"] = (
                topk_acc(p[near], ys["test"][near], ks=(1,))["top1"] if near.any() else None
            )
            res["test"]["n_clean"] = int((~near).sum())
        for i in np.argsort(-cos)[:12]:
            pairs.append(
                (
                    s,
                    float(cos[i]),
                    int(hd[i]),
                    splits[s].items[i],
                    splits["train"].items[cj[i]],
                    names[ys[s][i]],
                    names[ys["train"][cj[i]]],
                )
            )

    # gözle kontrol: en benzer çiftler (sol: val/test, sağ: en yakın train)
    pairs.sort(key=lambda t: -t[1])
    sheet = Image.new("RGB", (4 * 270, 6 * 150), "white")
    from PIL import ImageDraw

    dr = ImageDraw.Draw(sheet)
    for k, (s, c, h, it, jt, ln, rn) in enumerate(pairs[:24]):
        x, y = (k % 4) * 270, (k // 4) * 150
        sheet.paste(thumb(it), (x, y))
        sheet.paste(thumb(jt), (x + 130, y))
        dr.text((x + 2, y + 129), f"{s} cos={c:.3f} h={h} {ln[:9]}/{rn[:9]}", fill="black")
    sheet.save(train.OUT / "leakage_pairs.jpg", quality=88)

    (train.OUT / "leakage.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    t = res["test"]
    print(
        f"\nTest: {t['any_suspect']}/{res['n']['test']} şüpheli ({t['suspect_frac']:.1%}). "
        f"Probe top-1 tümü {t['probe_top1_all']:.3f} → temiz {t['probe_top1_clean']:.3f}"
    )
    print(f"Gözle kontrol: {train.OUT / 'leakage_pairs.jpg'}")
    return res


if __name__ == "__main__":
    main()
