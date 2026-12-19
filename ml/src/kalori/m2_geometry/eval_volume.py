"""#35 (ikinci yol): derinlikle yemek YÜKSEKLİĞİ/HACMİ porsiyonu alan oranından iyi sıralıyor mu? (FPB)

Bileşen başına (tabak = kutuyu içeren aday elips, eval_fpb'deki ours_box gibi; uygulamada kullanıcı tabağı çeker):
  area     : log(yemek alanı / tabak alanı), görüntü uzayında (M2'nin bugünkü özelliği)
  area3d   : aynı oran, derinlikle tabak düzleminde (perspektif düzeltilmiş)
  vol      : log(yemek hacmi / tabak çapı³) — derinlikle, ölçekten bağımsız
  height   : ortalama yükseklik / tabak çapı
  bbox     : log(etiket kutusu alanı) — referans (cihazda yok)
Ölçüt: porsiyon sıralama doğruluğu (sınıf içi, şans 0,5) ve sınıf içi Spearman.

    python -m kalori.m2_geometry.eval_volume --split val --limit 1000
Çıktı: ml/runs/m2_volume/{results.md, results.json, components.csv}
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from kalori.data.fpb import DEFAULT_ROOT, load_fpb
from kalori.m2_geometry.depth_scale import DepthModel, focal_px, food_volume_features
from kalori.m2_geometry.eval_fpb import _plate_for_box, serving_order_acc, spearman
from kalori.m2_geometry.features import extract, food_mask

OUT = Path(__file__).resolve().parents[3] / "runs" / "m2_volume"
WORK = 640
FEATS = ["area", "area3d", "vol", "height", "bbox"]


def process(path: str, comps: list[tuple[int, tuple[float, float, float, float]]], model) -> list[dict]:
    img = cv2.imread(path)
    if img is None:
        return []
    H, W = img.shape[:2]
    f, dbg = extract(img, return_debug=True)
    s = min(WORK / max(H, W), 1.0)
    small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    h, w = small.shape[:2]
    fpx, _ = focal_px(path, w, h)
    depth = None
    masks = {}
    rows = []
    for row_id, (cx, cy, bw, bh) in comps:
        r = {"row": row_id, "bbox": np.log(bw * bh) if bw * bh > 0 else np.nan}
        bp = _plate_for_box(dbg["candidates"], cx * W, cy * H, bw * bh * W * H)
        if bp is not None:
            if id(bp) not in masks:
                masks[id(bp)] = food_mask(img, bp)
            m = masks[id(bp)]
            x0, x1 = max(int((cx - bw / 2) * W), 0), min(int((cx + bw / 2) * W), W)
            y0, y1 = max(int((cy - bh / 2) * H), 0), min(int((cy + bh / 2) * H), H)
            box = np.zeros_like(m)
            box[y0:y1, x0:x1] = 1
            mb = m * box
            r["area"] = np.log(max(float(mb.sum()), 1.0) / bp.area)
            if depth is None:
                depth = model(small)
            ms = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            v = food_volume_features(bp.scaled(s), ms, depth, fpx)
            if v is not None:
                r.update(area3d=v["log_area_rel"], vol=v["log_vol_rel"], height=v["height_rel"])
        rows.append(r)
    return rows


def summarize(d: pd.DataFrame, min_per_class: int) -> dict:
    """Tüm özellikler AYNI bileşen kümesinde (tabağı bulunanlar) karşılaştırılır."""
    sub = d[d["area"].notna()] if "area" in d else d.iloc[0:0]
    out = {"n_components": int(len(d)), "n_with_plate": int(len(sub)), "features": {}}
    for f in FEATS:
        if f not in sub:
            continue
        acc, ncls = serving_order_acc(sub, f)
        per = [
            spearman(g[f].to_numpy(), g["log_g"].to_numpy())
            for _, g in sub.groupby("class_name")
            if g[f].notna().sum() >= min_per_class
        ]
        per = [x for x in per if np.isfinite(x)]
        out["features"][f] = {
            "serving_order_acc": round(acc, 3) if np.isfinite(acc) else None,
            "n_classes": ncls,
            "spearman_within_class_median": round(float(np.median(per)), 3) if per else None,
        }
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="#35: derinlikle hacim (FPB)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--min-per-class", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    df = load_fpb(a.root, a.split).reset_index(drop=True)
    imgs = df["image"].drop_duplicates()
    if a.limit:
        keep = set(imgs.sample(min(a.limit, len(imgs)), random_state=0))
        df = df[df["image"].isin(keep)]
    model = DepthModel()
    rows, t0 = [], time.time()
    groups = list(df.groupby("image"))
    for k, (img, g) in enumerate(groups):
        rows += process(img, [(i, (r.cx, r.cy, r.w, r.h)) for i, r in g.iterrows()], model)
        if k % 50 == 0:
            print(f"{k}/{len(groups)}  {time.time() - t0:.0f} s", flush=True)
    d = df.join(pd.DataFrame(rows).set_index("row"), how="inner")
    d["log_g"] = np.log(d["grams"])
    s = summarize(d, a.min_per_class)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "components.csv", index=False)
    (a.out / "results.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        f"Bileşen: {s['n_components']}, tabağı bulunan: {s['n_with_plate']}",
        "",
        "| özellik | porsiyon sıralama (şans 0,5) | sınıf sayısı | Spearman sınıf içi medyan |",
        "|---|---|---|---|",
    ]
    for f, v in s["features"].items():
        md.append(f"| {f} | {v['serving_order_acc']} | {v['n_classes']} | {v['spearman_within_class_median']} |")
    (a.out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
