"""#35 değerlendirmesi: derinlikle ölçek FPB fotoğraflarında tutarlı mı?

FPB'de tabakların gerçek çapı etiketli değil, ama fotoğrafların çoğunda boyutu SABİT bir satranç tahtası işareti var.
Derinlikle ölçek doğruysa:
  1. satranç tahtası karesinin derinlikten hesaplanan boyutu (cm) tüm fotoğraflarda aynı çıkar (düşük değişkenlik)
     ve gerçek boyuta (fotoğraflardaki cetvelden okunur) yakın olur;
  2. aynı laboratuvar tabaklarının tahmini çapları dar bir aralıkta toplanır.
İkisi hem ham derinlikle hem görüş açısı düzeltmesiyle (fov_correction) raporlanır.

    python -m kalori.m2_geometry.eval_depth --split val --limit 300     # ilk çalıştırmada model iner (~100 MB)
Çıktı: ml/runs/m2_depth/{results.md, results.json, images.csv}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from kalori.data.fpb import DEFAULT_ROOT, load_fpb
from kalori.m2_geometry.depth_scale import DepthModel, focal_px, plate_diameter_cm, train_focal_px
from kalori.m2_geometry.features import find_plate

OUT = Path(__file__).resolve().parents[3] / "runs" / "m2_depth"
WORK = 640  # derinlik bu çözünürlükte hesaplanır (uzun kenar)
# Satranç tahtası karesinin gerçek boyutu: üstten çekilmiş bir fotoğrafta (udon_big_RGB_ref_Color) aynı düzlemdeki
# 30 cm'lik cetvelden okundu: cetvel 28,75 px/cm, iç köşe aralığı 34,2 px → 1,19 cm. (Tek fotoğraf; ±%3.)
BOARD_SQ_CM_REF = 1.19
BOARD_SIZES = [(4, 4), (3, 3), (5, 5), (4, 3), (3, 4), (5, 4), (4, 5), (6, 6)]  # iç köşe sayısı adayları


def checkerboard_square_px(gray: np.ndarray) -> tuple[float, tuple[float, float]] | None:
    """Satranç tahtası bulunursa (komşu iç köşeler arası medyan uzaklık px, tahtanın merkezi)."""
    for size in BOARD_SIZES:
        ok, corners = cv2.findChessboardCornersSB(gray, size, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        c = corners.reshape(size[1], size[0], 2)
        d = np.concatenate(
            [np.linalg.norm(np.diff(c, axis=1), axis=2).ravel(), np.linalg.norm(np.diff(c, axis=0), axis=2).ravel()]
        )
        return float(np.median(d)), tuple(c.reshape(-1, 2).mean(0))
    return None


def measure(path: str, model) -> dict:
    img = cv2.imread(path)
    H, W = img.shape[:2]
    s = WORK / max(H, W)
    small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    s = min(s, 1.0)
    h, w = small.shape[:2]
    f, f_src = focal_px(path, w, h)
    depth = model(small)
    row = {"image": path, "f_px": f, "f_source": f_src, "f_train_px": train_focal_px(w)}
    plates = find_plate(img, return_all=True)
    if plates:
        p = plates[0].scaled(s)
        row["tilt"] = float(np.degrees(np.arccos(np.clip(p.b / p.a, 0, 1))))
        row["plate_cm"] = plate_diameter_cm(p, depth, f)
        row["plate_cm_fov"] = plate_diameter_cm(p, depth, f, fov_correction=True)
    board = checkerboard_square_px(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    if board is not None:
        sq_px, (bx, by) = board
        z = float(np.median(depth[max(int(by) - 3, 0) : int(by) + 4, max(int(bx) - 3, 0) : int(bx) + 4]))
        row["board_sq_cm"] = sq_px * z / f * 100
        row["board_sq_cm_fov"] = row["board_sq_cm"] * f / train_focal_px(w)
        row["board_z_m"] = z
    return row


def summarize(d: pd.DataFrame) -> dict:
    def stats(col):
        v = d[col].dropna() if col in d else pd.Series(dtype=float)
        if len(v) < 3:
            return {"n": int(len(v))}
        return {
            "n": int(len(v)),
            "median": round(float(v.median()), 2),
            "iqr": [round(float(v.quantile(0.25)), 2), round(float(v.quantile(0.75)), 2)],
            "cv": round(float(v.std() / v.mean()), 3),  # değişkenlik katsayısı: tutarlılık
        }

    def rel_err(col):
        v = d[col].dropna() if col in d else pd.Series(dtype=float)
        return round(float((v / BOARD_SQ_CM_REF - 1).abs().median()), 3) if len(v) else None

    return {
        "board_sq_cm_ref": BOARD_SQ_CM_REF,
        "board_median_abs_rel_err": {"raw": rel_err("board_sq_cm"), "fov": rel_err("board_sq_cm_fov")},
        "n_images": int(len(d)),
        "f_source": d["f_source"].value_counts().to_dict(),
        **{c: stats(c) for c in ["board_sq_cm", "board_sq_cm_fov", "plate_cm", "plate_cm_fov"]},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="#35: derinlikle ölçek tutarlılığı (FPB)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    imgs = load_fpb(a.root, a.split)["image"].drop_duplicates()
    if a.limit:
        imgs = imgs.sample(min(a.limit, len(imgs)), random_state=0)
    model = DepthModel()
    rows = []
    for k, p in enumerate(imgs):
        rows.append(measure(p, model))
        if k % 25 == 0:
            print(f"{k}/{len(imgs)}", flush=True)
    d = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out / "images.csv", index=False)
    s = summarize(d)
    (a.out / "results.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    md = "\n".join(f"- {k}: {v}" for k, v in s.items())
    (a.out / "results.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
