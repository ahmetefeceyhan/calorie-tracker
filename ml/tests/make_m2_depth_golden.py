"""#35 Dart portu golden: sentetik 3B sahnenin derinlik haritası + yemek maskesi + tabak → Python'un hacim özellikleri.

Üretir: contracts/examples/m2_depth_scene.f32 (float32, satır sırasıyla H×W, little-endian),
        contracts/examples/m2_depth_scene_mask.png ({0,255}), contracts/examples/m2_depth_golden.json
  cd ml && python tests/make_m2_depth_golden.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from m2_depth_scene import depth_scene  # noqa: E402

from kalori.m2_geometry.depth_scale import DEPTH_MASK_H, food_volume_features  # noqa: E402

EX = HERE.parent.parent / "contracts" / "examples"
W, H, F = 320, 240, 250.0


def main() -> None:
    # kenarı tabandan 2 cm yüksek tabak (gerçek tabaklar gibi): taban düzeltmesi de denensin
    depth, food, plate, true, f = depth_scene(tilt_deg=35, dist=0.6, food_h=0.03, W=W, H=H, f=F, rim_h=0.02)
    depth = depth.astype(np.float32)
    # renk maskesine tabağın sol kısmını da kat (yandan çekimdeki gibi): halka dışlaması + derinlik maskesi denensin
    food = food.copy()
    plate_px = cv2.ellipse(np.zeros((H, W), np.uint8), plate.cv(), 1, -1) > 0
    left = np.zeros((H, W), bool)
    left[:, : int(plate.cx - 0.4 * plate.a)] = True
    food |= (plate_px & left).astype(np.uint8)
    feats = food_volume_features(plate, food, depth, f)
    depth.astype("<f4").tofile(EX / "m2_depth_scene.f32")
    cv2.imwrite(str(EX / "m2_depth_scene_mask.png"), food * 255)
    out = {
        "description": "#35 Dart portu: Python food_volume_features ile aynı sonuç (depth_scale.py)",
        "width": W,
        "height": H,
        "f_px": f,
        "depth_mask_h": DEPTH_MASK_H,
        "plate": {
            "cx": plate.cx,
            "cy": plate.cy,
            "a": plate.a,
            "b": plate.b,
            "angle": plate.angle,
            "w": plate._w,
            "h": plate._h,
        },
        "true_log_vol_rel": float(np.log(true)),
        "expected": feats,
        "tolerance_abs": 1e-3,
    }
    (EX / "m2_depth_golden.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(feats, indent=1))


if __name__ == "__main__":
    main()
