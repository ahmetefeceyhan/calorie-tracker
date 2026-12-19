"""#35 — Depth Anything V2 Metric Indoor Small → LiteRT (.tflite). LINUX GEREKİR (litert-torch): WSL2.
M1 ile aynı ortam: ~/venv-export (pip install -e ".[train,export]").

Girdi SABİT: 1×392×518×3 NHWC float32 [0,1], yatay (en 518 = 37·14, boy 392 = 28·14; 4:3'e yakın). Dikey fotoğraf
uygulamada 90° döndürülüp verilir, çıktı geri döndürülür (depth_scale.TFLiteDepthModel ve Dart portu bunu yapar).
ImageNet normalizasyonu grafiğin içinde. Çıktı: 1×392×518 derinlik (metre).

Biçimler (ml/checkpoints/m2_depth/):
  m2_depth_fp32.tflite  referans (~100 MB)
  m2_depth_fp16.tflite  ağırlıklar fp16 (~50 MB)
  m2_depth_dyn8.tflite  dinamik int8, yalnız FC/conv (~25 MB) — M1'deki gibi CPU'da en hızlısı olmalı
  m2_depth_meta.json, m2_depth_manifest_entry.json

    python -m kalori.m2_geometry.export_depth
    python -m kalori.m2_geometry.export_depth --formats fp32,fp16,dyn8 --ship dyn8 --release-tag m2-depth-v1
Doğrulama (Windows'ta da olur, ai-edge-litert yeter): eval_volume --depth-model <tflite>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from kalori.m1_recognition.export_litert import quantize, sha256
from kalori.m2_geometry.depth_scale import MODEL_ID

IN_H, IN_W = 392, 518
OUT = Path(__file__).resolve().parents[3] / "checkpoints" / "m2_depth"
ALL = ["fp32", "fp16", "dyn8", "wi8"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DepthWrapper(torch.nn.Module):
    """NHWC [0,1] → normalize → model → (1, H, W) metre."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.permute(0, 3, 1, 2) - self.mean) / self.std
        d = self.model(pixel_values=x).predicted_depth  # (1, h, w)
        if d.shape[-2:] != (IN_H, IN_W):
            d = torch.nn.functional.interpolate(d[:, None], size=(IN_H, IN_W), mode="bilinear", align_corners=False)
            d = d[:, 0]
        return d


def load_wrapper(model_id: str = MODEL_ID) -> DepthWrapper:
    from transformers import AutoModelForDepthEstimation

    return DepthWrapper(AutoModelForDepthEstimation.from_pretrained(model_id).float().eval()).eval()


def convert_fp32(wrapper: torch.nn.Module, path: Path) -> float:
    import litert_torch

    sample = (torch.rand(1, IN_H, IN_W, 3),)
    edge = litert_torch.convert(wrapper, sample)
    edge.export(str(path))
    with torch.no_grad():
        ref = wrapper(*sample).numpy()
    got = np.asarray(edge(*sample))
    diff = float(np.abs(ref - got.reshape(ref.shape)).max() / (np.abs(ref).max() + 1e-9))
    print(f"  fp32 dönüşüm, PyTorch'a göre en büyük göreli fark: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Dönüşüm PyTorch ile uyuşmuyor")
    return diff


def cpu_ms(path: Path, threads: int = 4, n: int = 10) -> float:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path), num_threads=threads)
    it.allocate_tensors()
    inp = it.get_input_details()[0]["index"]
    x = np.random.rand(1, IN_H, IN_W, 3).astype(np.float32)
    ts = []
    for _ in range(n + 2):
        it.set_tensor(inp, x)
        t = time.perf_counter()
        it.invoke()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts[2:]))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="#35: derinlik modeli → LiteRT")
    ap.add_argument("--formats", default="fp32,fp16,dyn8", help=f"virgülle: {ALL}")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--ship", default="dyn8")
    ap.add_argument("--release-tag", default="m2-depth-v1")
    ap.add_argument("--repo", default="ahmetefeceyhan/calorie-tracker")
    a = ap.parse_args(argv)
    fmts = a.formats.split(",")
    if bad := set(fmts) - set(ALL):
        raise SystemExit(f"bilinmeyen biçim: {bad}")
    a.out.mkdir(parents=True, exist_ok=True)

    wrapper = load_wrapper()
    fp32 = a.out / "m2_depth_fp32.tflite"
    print("fp32 dönüştürülüyor…", flush=True)
    diff = convert_fp32(wrapper, fp32)
    for f in fmts:
        if f != "fp32":
            print(f"{f} quantize ediliyor…", flush=True)
            quantize(fp32, f, a.out / f"m2_depth_{f}.tflite")
    files = {f: a.out / f"m2_depth_{f}.tflite" for f in fmts}
    meta = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "license": "Apache-2.0 (Depth-Anything-V2-Small)",
        "input": {"shape": [1, IN_H, IN_W, 3], "dtype": "float32", "layout": "NHWC", "range": [0, 1]},
        "input_note": "yatay; dikey görüntü 90° saat yönünde döndürülüp verilir, çıktı geri döndürülür",
        "output": {"shape": [1, IN_H, IN_W], "unit": "m"},
        "fp32_max_rel_diff_vs_pytorch": diff,
        "files": {},
    }
    for f, p in files.items():
        meta["files"][f] = {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p), "cpu_ms_4t": cpu_ms(p)}
    (a.out / "m2_depth_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.ship in meta["files"]:
        f = meta["files"][a.ship]
        entry = {
            "id": "m2_depth",
            "file": f["file"],
            "url": f"https://github.com/{a.repo}/releases/download/{a.release_tag}/{f['file']}",
            "sha256": f["sha256"],
            "bytes": f["bytes"],
            "required": False,
            "title": "Derinlik (porsiyon hacmi)",
        }
        (a.out / "m2_depth_manifest_entry.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
    for f, d in meta["files"].items():
        print(f"  {f:5s} {d['bytes'] / 1e6:7.1f} MB  {d['cpu_ms_4t']:6.0f} ms (CPU, 4 iş parçacığı)")
    print(f"→ {a.out}")
    return meta


if __name__ == "__main__":
    main()
