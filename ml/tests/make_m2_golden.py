"""M2 golden: Python ↔ Dart portu (app/lib/m2_geometry) aynı görüntüde aynı özellikleri vermeli (#30).

Üretir: contracts/examples/m2_scene_{plate,bowl,none,tray,napkin,multi}.png + contracts/examples/m2_geometry_golden.json
  cd ml && python tests/make_m2_golden.py
features.py değişirse yeniden çalıştırın; tests/test_m2.py::test_golden_up_to_date eskiyse uyarır.
"""

import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from m2_scenes import multi_scene, scene  # noqa: E402

from kalori.m2_geometry.features import extract, extract_plates  # noqa: E402

EXAMPLES = HERE.parent.parent / "contracts" / "examples"
GOLDEN = EXAMPLES / "m2_geometry_golden.json"
# (ad, tür, eğim, yemek oranı, tohum); 480x640: depoda küçük kalsın
SCENES = [
    ("plate", "plate", 35, 0.30, 7, False),
    ("bowl", "bowl", 30, 0.35, 8, False),
    ("none", "none", 0, 0.30, 9, False),
    ("tray", "plate", 25, 0.30, 10, True),  # tepsi kenarı tabak sanılmamalı (FPB, #21)
    ("napkin", "plate", 30, 0.30, 11, "napkin"),  # tabağa değen peçete: yay parçalarından elips (FPB, #21)
    ("multi", "multi", 30, 0.0, 12, False),  # #36: yan yana üç kap (tabak, kase, tabak)
]
# Dart tarafı GrabCut'ın rastgele başlangıcını tohumlayamıyor (bkz. features._grabcut) → maske birkaç piksel oynar.
TOLERANCE = {
    "center_px": 2.0,
    "axis_rel": 0.02,
    "angle_deg": 2.0,
    "tilt_deg": 1.0,
    "log_area_ratio": 0.05,
    "plate_rel_size_rel": 0.03,
    "food_rel_size_rel": 0.10,
    "box_px": 3,
}


def compute(png: Path) -> dict:
    img = cv2.imread(str(png))
    f, dbg = extract(img, return_debug=True)
    keep = ("plate_found", "container", "ellipse", "log_area_ratio", "plate_rel_size", "tilt_deg")
    plates = [
        {k: p[k] for k in ("ellipse", "box", "container", "log_area_ratio", "tilt_deg")}
        for p in extract_plates(img, dbg["candidates"])
    ]
    for p in plates:
        p["box"] = list(p["box"])
    return {**{k: f[k] for k in keep}, "food_rel_size": dbg["food_rel_size"], "plates": plates}


def main() -> None:
    cases = []
    for name, kind, tilt, frac, seed, extra_kind in SCENES:
        extra = {"napkin": True} if extra_kind == "napkin" else {"tray": bool(extra_kind)}
        if kind == "multi":
            img, _ = multi_scene(3, tilt, seed=seed, size=(480, 640))
        else:
            img, _ = scene(kind, tilt, frac, seed=seed, size=(480, 640), **extra)
        png = EXAMPLES / f"m2_scene_{name}.png"
        cv2.imwrite(str(png), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        cases.append({"image": png.name, "expected": compute(png)})
        print(name, json.dumps(cases[-1]["expected"]))
    GOLDEN.write_text(
        json.dumps({"description": __doc__.strip().splitlines()[0], "tolerance": TOLERANCE, "cases": cases}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"→ {GOLDEN}")


if __name__ == "__main__":
    main()
