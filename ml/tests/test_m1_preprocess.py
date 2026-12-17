"""contracts/preprocessing.json (v2) referans uygulaması ve golden'ı.

Golden'ı Python üretir, Dart testi (#23) aynı dosyayı okur. Yeniden üretmek için:
    python tests/test_m1_preprocess.py
"""

import json

import numpy as np
from PIL import Image

from kalori.contracts import CONTRACTS_DIR

EX = CONTRACTS_DIR / "examples"
SAMPLES = [[0, 0], [0, 223], [223, 0], [111, 111], [50, 170], [200, 30]]


def reference(img: Image.Image) -> np.ndarray:
    """Sözleşmenin tanımı: tüm görüntü → 224x224 BOX → RGB [0,1] HWC float32."""
    return np.asarray(img.convert("RGB").resize((224, 224), Image.BOX), np.float32) / 255.0


def make_input() -> Image.Image:
    """Yumuşak içerikli deterministik görüntü: kütüphaneler arası kutu-sınırı farkları küçük kalır (<0.02)."""
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([xx / (w - 1) * 255, yy / (h - 1) * 255, 127 + 100 * np.sin(xx / 37.0) * np.cos(yy / 29.0)], -1)
    return Image.fromarray(rgb.astype(np.uint8))


def make_golden() -> None:
    img = make_input()
    img.save(EX / "m1_preprocess_input.png")
    r = reference(img)
    g = {
        "_not": "Dart ön işlemesi bu PNG'den bu değerleri üretmeli (kanal ortalaması ±0.01, piksel ±0.03). "
        "Üreten: ml/tests/test_m1_preprocess.py",
        "input_png": "m1_preprocess_input.png",
        "input_size": [img.height, img.width],
        "channel_mean": r.reshape(-1, 3).mean(0).round(6).tolist(),
        "samples": [{"y": y, "x": x, "rgb": r[y, x].round(6).tolist()} for y, x in SAMPLES],
    }
    (EX / "m1_preprocess_golden.json").write_text(json.dumps(g, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def test_contract_v2():
    c = json.loads((CONTRACTS_DIR / "preprocessing.json").read_text(encoding="utf-8"))
    assert c["schema_version"] == 2 and c["interpolation"] == "box" and c["input"]["range"] == [0, 1]


def test_golden_matches_reference():
    g = json.loads((EX / "m1_preprocess_golden.json").read_text(encoding="utf-8"))
    png = reference(Image.open(EX / g["input_png"]))
    np.testing.assert_allclose(png.reshape(-1, 3).mean(0), g["channel_mean"], atol=1e-5)
    for s in g["samples"]:
        np.testing.assert_allclose(png[s["y"], s["x"]], s["rgb"], atol=1e-5)
    # PNG kayıpsız: kayıtlı girdi, üreteçle birebir aynı
    assert np.array_equal(np.asarray(Image.open(EX / g["input_png"])), np.asarray(make_input()))


def _dart_average(a: np.ndarray, size=224) -> np.ndarray:
    """package:image copyResize(Interpolation.average) yaklaşımı: tamsayı sınırlı kutular, uint8'e kesme."""
    h, w = a.shape[:2]
    sx, sy = w / size, h / size
    out = np.zeros((size, size, 3), np.float32)
    for y in range(size):
        y1, y2 = int(y * sy), max(int((y + 1) * sy), int(y * sy) + 1)
        for x in range(size):
            x1, x2 = int(x * sx), max(int((x + 1) * sx), int(x * sx) + 1)
            out[y, x] = a[y1:y2, x1:x2].reshape(-1, 3).mean(0)
    return np.floor(out) / 255.0


def test_box_close_to_dart_average():
    """Tolerans gerekçesi: Dart'ın kutu sınırları biraz farklı; bu görüntüde fark < golden toleransı."""
    img = make_input()
    d = np.abs(reference(img) - _dart_average(np.asarray(img)))
    assert d.max() < 0.03 and d.mean() < 0.01


if __name__ == "__main__":
    make_golden()
    print("golden yazıldı:", EX)
