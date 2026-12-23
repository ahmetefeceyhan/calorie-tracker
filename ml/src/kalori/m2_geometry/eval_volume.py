"""#35 (ikinci yol): derinlikle yemek YÜKSEKLİĞİ/HACMİ porsiyonu alan oranından iyi sıralıyor mu? (FPB)

Bileşen başına (tabak = kutuyu içeren aday elips, eval_fpb'deki ours_box gibi; uygulamada kullanıcı tabağı çeker):
  area     : log(yemek alanı / tabak alanı), görüntü uzayında (M2'nin bugünkü özelliği)
  area3d   : aynı oran, derinlikle tabak düzleminde (perspektif düzeltilmiş)
  vol      : log(yemek hacmi / tabak çapı³) — derinlikle, ölçekten bağımsız
  height   : ortalama yükseklik / tabak çapı
  hsigned  : kırpılmamış ortalama yükseklik / çap (kâse/bardakta doluluk)
  dm_*     : aynıları DERİNLİK MASKESİYLE (tabak içinde düzlemden yüksek pikseller; renk maskesine bağlı değil)
  bbox     : log(etiket kutusu alanı) — referans (cihazda yok)

Önbellek: ilk çalıştırma derinlik haritalarını ve M2 sonuçlarını runs/m2_volume/cache'e yazar; sonraki çalıştırmalar
yalnızca özellikleri yeniden hesaplar (dakikalar). M2 (features.py) değişirse --fresh ile önbelleği yok sayın.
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
from kalori.m2_geometry.features import Ellipse, extract, food_mask

OUT = Path(__file__).resolve().parents[3] / "runs" / "m2_volume"
WORK = 640
FEATS = [
    "area",
    "area3d",
    "vol",
    "height",
    "hsigned",
    "dm_area3d",
    "dm_vol",
    "dm_height",
    "dm_hsigned",
    "fdm_vol",
    "fdm_height",
    "vdm_vol",
    "bbox",
]
_MAP = {
    "log_area_rel": "area3d",
    "log_vol_rel": "vol",
    "height_rel": "height",
    "height_signed": "hsigned",
    "dm_log_area_rel": "dm_area3d",
    "dm_log_vol_rel": "dm_vol",
    "dm_height_rel": "dm_height",
    "dm_height_signed": "dm_hsigned",
}


def _compute(path: str, comps, model) -> dict:
    """Pahalı kısım (M2 + derinlik): önbelleğe yazılacak ham sonuçlar."""
    img = cv2.imread(path)
    H, W = img.shape[:2]
    _, dbg = extract(img, return_debug=True)
    s = min(WORK / max(H, W), 1.0)
    small = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    h, w = small.shape[:2]
    fpx, _ = focal_px(path, w, h)
    masks, out = {}, {"fpx": fpx, "depth": None, "comps": []}
    for row_id, (cx, cy, bw, bh) in comps:
        c = {"row": int(row_id), "bbox": float(np.log(bw * bh)) if bw * bh > 0 else np.nan}
        bp = _plate_for_box(dbg["candidates"], cx * W, cy * H, bw * bh * W * H)
        if bp is not None:
            if id(bp) not in masks:
                masks[id(bp)] = food_mask(img, bp)
            m = masks[id(bp)]
            x0, x1 = max(int((cx - bw / 2) * W), 0), min(int((cx + bw / 2) * W), W)
            y0, y1 = max(int((cy - bh / 2) * H), 0), min(int((cy + bh / 2) * H), H)
            mb = np.zeros_like(m)
            mb[y0:y1, x0:x1] = m[y0:y1, x0:x1]
            c["area"] = float(np.log(max(float(mb.sum()), 1.0) / bp.area))
            ps = bp.scaled(s)
            c["plate"] = [ps.cx, ps.cy, ps.a, ps.b, ps.angle, ps._w, ps._h]
            c["mask"] = cv2.resize(mb.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            if out["depth"] is None:
                out["depth"] = model(small).astype(np.float16)
        out["comps"].append(c)
    return out


def _save(fn: Path, r: dict) -> None:
    arrays = {
        "fpx": np.array(r["fpx"]),
        "meta": np.array(json.dumps([{k: v for k, v in c.items() if k != "mask"} for c in r["comps"]])),
    }
    if r["depth"] is not None:
        arrays["depth"] = r["depth"]
    for i, c in enumerate(r["comps"]):
        if "mask" in c:
            arrays[f"mask{i}"] = np.packbits(c["mask"])
    np.savez_compressed(fn, **arrays)


def _load(fn: Path) -> dict:
    z = np.load(fn)
    comps = json.loads(str(z["meta"]))
    depth = z["depth"] if "depth" in z else None
    for i, c in enumerate(comps):
        if f"mask{i}" in z:
            c["mask"] = np.unpackbits(z[f"mask{i}"])[: depth.size].reshape(depth.shape)
    return {"fpx": float(z["fpx"]), "depth": depth, "comps": comps}


def _name(k: str) -> str | None:
    """food_volume_features anahtarı → tablo adı (dm0.02_log_vol_rel → dm0.02_vol)."""
    if k in _MAP:
        return _MAP[k]
    if (k.startswith("dm") or k.startswith("fdm") or k.startswith("vdm")) and "_" in k:
        pre, rest = k.split("_", 1)
        base = _MAP.get(rest)
        if base in ("vol", "area3d", "height"):
            return f"{pre}_{base}"
    return None


def process(
    path: str,
    comps,
    model,
    cache: Path | None = None,
    mask_hs: tuple[float, ...] = (),
    alt_depth=None,
    alt_tag: str = "",
) -> list[dict]:
    """alt_depth: başka bir derinlik modeli (ör. .tflite); M2 sonuçları önbellekten, yalnız derinlik bununla."""
    fn = cache / (Path(path).stem + ".npz") if cache else None
    if fn is not None and fn.exists():
        r = _load(fn)
    else:
        r = _compute(path, comps, model)
        if fn is not None:
            _save(fn, r)
    depth = None if r["depth"] is None else r["depth"].astype(np.float32)
    if alt_depth is not None and depth is not None:
        afn = cache / f"{Path(path).stem}.{alt_tag}.npy" if cache else None
        if afn is not None and afn.exists():
            depth = np.load(afn).astype(np.float32)
        else:
            img = cv2.imread(path)
            h, w = depth.shape
            depth = alt_depth(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)).astype(np.float32)
            if afn is not None:
                np.save(afn, depth.astype(np.float16))
    rows = []
    for c in r["comps"]:
        row = {"row": c["row"], "bbox": c["bbox"]}
        if "plate" in c:
            row["area"] = c["area"]
            cx, cy, a, b, ang, w_, h_ = c["plate"]
            v = food_volume_features(Ellipse(cx, cy, a, b, ang, _w=w_, _h=h_), c["mask"], depth, r["fpx"], mask_hs)
            if v is not None:
                row.update({_name(k): val for k, val in v.items() if _name(k)})
        rows.append(row)
    return rows


def summarize(d: pd.DataFrame, min_per_class: int, feats: list[str] | None = None) -> dict:
    """Tüm özellikler AYNI bileşen kümesinde (tabağı bulunanlar) karşılaştırılır."""
    sub = d[d["area"].notna()] if "area" in d else d.iloc[0:0]
    out = {"n_components": int(len(d)), "n_with_plate": int(len(sub)), "features": {}}
    for f in feats or FEATS:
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


class _LazyModel:
    """Model yalnızca önbellekte olmayan bir görüntü gelince yüklenir (önbellekli çalıştırma modelsiz, hızlı)."""

    def __init__(self):
        self.m = None

    def __call__(self, img):
        if self.m is None:
            self.m = DepthModel()
        return self.m(img)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="#35: derinlikle hacim (FPB)")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--min-per-class", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--fresh", action="store_true", help="önbelleği yok say ve yeniden yaz (M2 değiştiyse)")
    ap.add_argument("--depth-model", default="", help=".tflite yolu: derinliği bu modelle hesapla (cihaz doğrulaması)")
    ap.add_argument(
        "--mask-h",
        default="",
        help="derinlik maskesi eşik taraması, tabak çapına oran (ör. 0.005,0.02,0.03); varsayılan 0.02 hep var",
    )
    a = ap.parse_args(argv)
    cache = a.out / "cache"
    if a.fresh and cache.exists():
        for f in cache.glob("*.npz"):
            f.unlink()
    cache.mkdir(parents=True, exist_ok=True)
    df = load_fpb(a.root, a.split).reset_index(drop=True)
    imgs = df["image"].drop_duplicates()
    if a.limit:
        keep = set(imgs.sample(min(a.limit, len(imgs)), random_state=0))
        df = df[df["image"].isin(keep)]
    model = _LazyModel()
    mask_hs = tuple(float(x) for x in a.mask_h.split(",") if x.strip())
    alt, alt_tag = None, ""
    if a.depth_model:
        from kalori.m2_geometry.depth_scale import TFLiteDepthModel

        alt, alt_tag = TFLiteDepthModel(a.depth_model), Path(a.depth_model).stem
    feats = FEATS[:-1] + [f"dm{h:g}_{b}" for h in mask_hs for b in ("area3d", "vol", "height")] + ["bbox"]
    rows, t0 = [], time.time()
    groups = list(df.groupby("image"))
    for k, (img, g) in enumerate(groups):
        comps = [(i, (r.cx, r.cy, r.w, r.h)) for i, r in g.iterrows()]
        rows += process(img, comps, model, cache, mask_hs, alt, alt_tag)
        if k % 50 == 0:
            print(f"{k}/{len(groups)}  {time.time() - t0:.0f} s", flush=True)
    d = df.join(pd.DataFrame(rows).set_index("row"), how="inner")
    d["log_g"] = np.log(d["grams"])
    s = summarize(d, a.min_per_class, feats)
    a.out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{alt_tag}" if alt_tag else ""  # .tflite ile çalıştırma temel sonuçların üzerine yazmasın
    d.to_csv(a.out / f"components{sfx}.csv", index=False)
    (a.out / f"results{sfx}.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        f"Bileşen: {s['n_components']}, tabağı bulunan: {s['n_with_plate']}",
        "",
        "| özellik | porsiyon sıralama (şans 0,5) | sınıf sayısı | Spearman sınıf içi medyan |",
        "|---|---|---|---|",
    ]
    for f, v in s["features"].items():
        md.append(f"| {f} | {v['serving_order_acc']} | {v['n_classes']} | {v['spearman_within_class_median']} |")
    (a.out / f"results{sfx}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
