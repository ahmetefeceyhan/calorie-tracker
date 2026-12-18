"""M2'nin FPB'de değerlendirilmesi (#21). Veri: kalori.data.fpb (ortak format, bileşen başına satır).

Ölçülenler:
  - tabak bulma oranı, kap türü dağılımı, eğim dağılımı, foto başına süre
  - Spearman(log gram, özellik) — tüm veride ve SINIF İÇİNDE (asıl önemli olan: sınıf öncülü sınıflar arası farkı
    zaten taşıyor; geometri aynı yemeğin küçük/büyük porsiyonunu ayırt edebilmeli)
      ours   : log(yemek alanı / tabak alanı)            ← M2 (M3'e giden özellik)
      raw_px : log(yemek alanı / görüntü alanı)          ← "ham piksel" baseline (tabak ölçeği yok)
      bbox   : log(etiket kutusu alanı / görüntü alanı)  ← referans: elle çizilmiş kutu (cihazda YOK, üst sınır fikri)
  Bir görüntüde birden çok bileşen varsa yemek maskesi bileşenin kutusuyla kesiştirilir.

  python -m kalori.m2_geometry.eval_fpb --split val                 # tüm val (~2365 görüntü)
  python -m kalori.m2_geometry.eval_fpb --split val --limit 300     # hızlı deneme
Çıktı: ml/runs/m2_eval/{results.json, results.md, per_class.csv, components.csv, debug/*.jpg}
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from kalori.data.fpb import DEFAULT_ROOT, load_fpb
from kalori.m2_geometry.features import draw_debug, extract

OUT = Path(__file__).resolve().parents[3] / "runs" / "m2_eval"
FEATS = ["ours", "raw_px", "bbox"]


def _process(job: tuple[str, list[tuple[int, tuple[float, float, float, float]]]]):
    """Bir görüntü → bileşen başına özellik satırları."""
    path, comps = job
    img = cv2.imread(path)
    if img is None:
        return []
    H, W = img.shape[:2]
    t = time.perf_counter()
    f, dbg = extract(img, return_debug=True)
    ms = (time.perf_counter() - t) * 1000
    m, plate = dbg["mask"], dbg["plate"]
    rows = []
    for row_id, (cx, cy, w, h) in comps:
        if np.isfinite(cx) and len(comps) > 1:
            x0, x1 = max(int((cx - w / 2) * W), 0), min(int((cx + w / 2) * W), W)
            y0, y1 = max(int((cy - h / 2) * H), 0), min(int((cy + h / 2) * H), H)
            px = float(m[y0:y1, x0:x1].sum())
        else:
            px = float(m.sum())
        rows.append(
            {
                "row": row_id,
                "plate_found": f["plate_found"],
                "container": f["container"],
                "tilt": f["tilt_deg"],
                "ms": ms,
                "ours": np.log(max(px, 1.0) / plate.area) if plate is not None else np.nan,
                "raw_px": np.log(max(px, 1.0) / (H * W)),
                "bbox": np.log(w * h) if np.isfinite(w) and w * h > 0 else np.nan,
            }
        )
    return rows


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).statistic)


def evaluate(df: pd.DataFrame, workers: int = 1, min_per_class: int = 10, progress: bool = True) -> dict:
    """df: ortak format. Döner: {"summary": {...}, "components": DataFrame, "per_class": DataFrame}."""
    df = df.reset_index(drop=True)
    jobs = [(img, [(i, (r.cx, r.cy, r.w, r.h)) for i, r in g.iterrows()]) for img, g in df.groupby("image", sort=True)]
    t0, rows = time.time(), []
    if workers > 1:
        with Pool(workers) as pool:
            for k, r in enumerate(pool.imap_unordered(_process, jobs, chunksize=4)):
                rows += r
                if progress and k % 200 == 0:
                    print(f"{k}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    else:
        for k, job in enumerate(jobs):
            rows += _process(job)
            if progress and k % 200 == 0:
                print(f"{k}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    d = df.join(pd.DataFrame(rows).set_index("row"), how="inner")
    d["log_g"] = np.log(d["grams"])

    per_img = d.drop_duplicates("image")
    tilt = per_img["tilt"].dropna()
    s = {
        "n_images": int(len(per_img)),
        "n_components": int(len(d)),
        "plate_found_rate": float(per_img["plate_found"].mean()),
        "container": per_img["container"].value_counts(normalize=True).round(3).to_dict(),
        "tilt_deg_quartiles": [round(float(q), 1) for q in tilt.quantile([0.25, 0.5, 0.75])] if len(tilt) else [],
        "ms_median": float(per_img["ms"].median()),
        "spearman_all": {f: spearman(d[f].to_numpy(), d["log_g"].to_numpy()) for f in FEATS},
        "spearman_within_class_median": {},
        "n_classes_used": 0,
        "min_per_class": min_per_class,
    }
    # Alt gruplar: uygulamanın kullanımına en yakın olanlar (tek yemek, tabak bulunmuş)
    n_comp = d.groupby("image")["image"].transform("size")
    s["subsets"] = {}
    for name, sub in {"tek_bilesen": d[n_comp == 1], "tabak_bulunan": d[d["plate_found"].astype(bool)]}.items():
        wc = _within_class(sub, min_per_class)
        s["subsets"][name] = {
            "n_components": int(len(sub)),
            "n_classes_used": int(len(wc)),
            "spearman_all": {f: spearman(sub[f].to_numpy(), sub["log_g"].to_numpy()) for f in FEATS},
            "spearman_within_class_median": {f: float(wc[f].median()) for f in FEATS} if len(wc) else {},
        }
    pc = []
    for c, g in d.groupby("class_name"):
        if len(g) < min_per_class:
            continue
        pc.append(
            {
                "class": c,
                "n": len(g),
                "plate_found": round(float(g["plate_found"].mean()), 3),
                **{f: spearman(g[f].to_numpy(), g["log_g"].to_numpy()) for f in FEATS},
            }
        )
    pc = pd.DataFrame(pc, columns=["class", "n", "plate_found", *FEATS])
    if len(pc):
        s["n_classes_used"] = int(len(pc))
        s["spearman_within_class_median"] = {f: float(pc[f].median()) for f in FEATS}
    return {"summary": s, "components": d, "per_class": pc.sort_values("ours")}


def _within_class(d: pd.DataFrame, min_per_class: int) -> pd.DataFrame:
    rows = [
        {f: spearman(g[f].to_numpy(), g["log_g"].to_numpy()) for f in FEATS}
        for _, g in d.groupby("class_name")
        if len(g) >= min_per_class
    ]
    return pd.DataFrame(rows, columns=FEATS)


def to_markdown(s: dict) -> str:
    md = [
        f"Görüntü: {s['n_images']}, bileşen: {s['n_components']}, tabak bulma: %{100 * s['plate_found_rate']:.1f}, "
        f"kap: {s['container']}, eğim çeyrekleri: {s['tilt_deg_quartiles']}, medyan süre: {s['ms_median']:.0f} ms",
        "",
        f"| özellik | Spearman (tümü) | Spearman (sınıf içi medyan, {s['n_classes_used']} sınıf) |",
        "|---|---|---|",
    ]
    wc = s["spearman_within_class_median"]
    for f in FEATS:
        md.append(f"| {f} | {s['spearman_all'][f]:.3f} | {wc.get(f, float('nan')):.3f} |")
    for name, sub in s.get("subsets", {}).items():
        md += [
            "",
            f"**{name}** ({sub['n_components']} bileşen, {sub['n_classes_used']} sınıf)",
            "",
            "| özellik | Spearman (tümü) | Spearman (sınıf içi medyan) |",
            "|---|---|---|",
        ]
        swc = sub["spearman_within_class_median"]
        for f in FEATS:
            md.append(f"| {f} | {sub['spearman_all'][f]:.3f} | {swc.get(f, float('nan')):.3f} |")
    return "\n".join(md) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="M2'yi FPB'de değerlendir (#21)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0, help="rastgele bu kadar görüntü (0 = hepsi)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--debug", type=int, default=30, help="kaç görüntünün çizimi kaydedilsin")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    df = load_fpb(a.root, a.split)
    if df.empty:
        raise SystemExit(
            f"{a.root} altında '{a.split}' bölümünde etiketli görüntü yok (python -m kalori.data.fpb --download)"
        )
    if a.limit:
        keep = df["image"].drop_duplicates().sample(min(a.limit, df["image"].nunique()), random_state=0)
        df = df[df["image"].isin(keep)]
    r = evaluate(df, a.workers, a.min_per_class)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(r["summary"], indent=2, ensure_ascii=False), encoding="utf-8")
    (a.out / "results.md").write_text(to_markdown(r["summary"]), encoding="utf-8")
    r["per_class"].to_csv(a.out / "per_class.csv", index=False)
    r["components"].to_csv(a.out / "components.csv", index=False)
    print(to_markdown(r["summary"]))

    dbg_dir = a.out / "debug"
    dbg_dir.mkdir(exist_ok=True)
    imgs = df["image"].drop_duplicates()
    for p in imgs.sample(min(a.debug, len(imgs)), random_state=1):
        img = cv2.imread(p)
        if img is None:
            continue
        f, dbg = extract(img, return_debug=True)
        vis = draw_debug(img, f, dbg)
        s = 800 / max(vis.shape[:2])
        cv2.imwrite(str(dbg_dir / f"{Path(p).stem}_m2.jpg"), cv2.resize(vis, None, fx=s, fy=s))
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
