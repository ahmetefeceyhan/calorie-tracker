"""#35: .tflite derinliği PyTorch derinliğine ne kadar yakın? eval_volume önbelleğinden, yeniden hesaplamadan.

    python -m kalori.m2_geometry.compare_depth                        # önbellekteki tüm .tflite etiketleri
    python -m kalori.m2_geometry.compare_depth --tags m2_depth_dyn8

Görüntü başına iki ölçü (sonra görüntüler üzerinde medyan ve %90'lık dilim):
- abs_rel: medyan |d_tfl − d_pt| / d_pt (mutlak ölçek farkı da dahil)
- si_log: ölçek ayıklanmış: medyan |log d_tfl − log d_pt − medyan(fark)|. Hacim özelliği ölçekten bağımsız olduğu için
  asıl önemli olan bu; şekil farkını gösterir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .eval_volume import OUT


def compare(pt: np.ndarray, tf: np.ndarray) -> dict | None:
    pt = pt.astype(np.float64)
    tf = tf.astype(np.float64)
    ok = np.isfinite(pt) & np.isfinite(tf) & (pt > 0) & (tf > 0)
    if ok.sum() < 100:
        return None
    a, b = pt[ok], tf[ok]
    d = np.log(b) - np.log(a)
    return {
        "abs_rel": float(np.median(np.abs(b - a) / a)),
        "si_log": float(np.median(np.abs(d - np.median(d)))),
        "scale": float(np.exp(np.median(d))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=OUT / "cache")
    ap.add_argument("--tags", nargs="*", default=None)
    a = ap.parse_args()

    tags = a.tags or sorted({p.suffixes[-2][1:] for p in a.cache.glob("*.*.npy")})
    if not tags:
        raise SystemExit(f"{a.cache} içinde .tflite derinliği yok (önce eval_volume --depth-model)")
    lines = [
        "| model | görüntü | abs_rel medyan | abs_rel %90 | si_log medyan | si_log %90 | ölçek medyan |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag in tags:
        rs = []
        for afn in sorted(a.cache.glob(f"*.{tag}.npy")):
            fn = a.cache / (afn.name[: -len(f".{tag}.npy")] + ".npz")
            if not fn.exists():
                continue
            z = np.load(fn)
            if "depth" not in z:
                continue
            r = compare(z["depth"], np.load(afn))
            if r is not None:
                rs.append(r)
        if not rs:
            continue
        col = {k: np.array([r[k] for r in rs]) for k in rs[0]}
        lines.append(
            f"| {tag} | {len(rs)} | {np.median(col['abs_rel']):.4f} | {np.percentile(col['abs_rel'], 90):.4f} | "
            f"{np.median(col['si_log']):.4f} | {np.percentile(col['si_log'], 90):.4f} | {np.median(col['scale']):.3f} |"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
