"""M1 — PyTorch → LiteRT (.tflite) + quantization (#11). LINUX GEREKİR (litert-torch Windows'u desteklemiyor):
WSL2 ya da Colab. Kurulum: pip install -e ".[train,export]". transformers sürümü eğitim ortamıyla AYNI olmalı.

Biçimler (ml/checkpoints/m1/litert/):
  m1_fp32.tflite    referans (~370 MB)
  m1_fp16.tflite    ağırlıklar fp16 (~190 MB) — GPU delegate için
  m1_wi8.tflite     ağırlıklar int8, aktivasyon float (~95 MB)
  m1_dyn8.tflite    dinamik int8, yalnız FC/conv (~95 MB) — CPU'da en hızlısı (rastgele ağırlıkla fp32'den ~6x)
  m1_w8a16.tflite   statik int8 ağırlık + int16 aktivasyon; yalnız --formats ile. NPU biçimi, CPU'da ~4 sn!
  m1_meta.json      sınıflar, temperature, girdi/çıktı tanımı, boyutlar, SHA-256
  m1_manifest_entry.json  app/assets/models/manifest.json'a eklenecek satır (--release-tag ile URL dolu)

Not: Hazır int8 tarifleri attention'daki BATCH_MATMUL'u da quantize edip modeli bozuyor; bu yüzden dyn8 ve w8a16
yalnızca FULLY_CONNECTED + CONV_2D katmanlarına uygulanır.

  python -m kalori.m1_recognition.export_litert                     # kalibre edilmiş en son checkpoint
  python -m kalori.m1_recognition.export_litert --formats fp32,dyn8
  python -m kalori.m1_recognition.export_litert --random-init       # ağırlık indirmeden hattı dene (#5 hız denemesi)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from kalori.m1_recognition import train
from kalori.m1_recognition.common import (
    IMG_SIZE,
    ExportWrapper,
    FoodClassifier,
    load_backbone,
    load_ckpt,
    load_splits,
    nhwc01,
)

ALL = ["fp32", "fp16", "wi8", "dyn8", "w8a16"]
DEFAULT = ["fp32", "fp16", "wi8", "dyn8"]


def convert_fp32(wrapper: torch.nn.Module, path: Path) -> float:
    """Dönüştürür ve aynı rastgele girdide PyTorch ile karşılaştırır; en büyük farkı döndürür."""
    import litert_torch

    sample = (torch.rand(1, IMG_SIZE, IMG_SIZE, 3),)
    edge = litert_torch.convert(wrapper.eval(), sample)
    edge.export(str(path))
    with torch.no_grad():
        ref = [t.numpy() for t in wrapper(*sample)]
    got = edge(*sample)
    diff = max(float(np.abs(r - np.asarray(g)).max()) for r, g in zip(ref, got, strict=True))
    print(f"  fp32 dönüşüm, PyTorch'a göre en büyük fark: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("Dönüşüm PyTorch ile uyuşmuyor")
    return diff


def _recipe(fmt: str):
    from ai_edge_quantizer import qtyping, recipe, recipe_manager

    ops = (qtyping.TFLOperationName.FULLY_CONNECTED, qtyping.TFLOperationName.CONV_2D)
    rm = recipe_manager.RecipeManager()
    if fmt == "fp16":
        rm.add_weight_only_config(
            regex=".*",
            operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
            num_bits=16,
            algorithm_key=recipe.AlgorithmName.FLOAT_CASTING,
        )
    elif fmt == "dyn8":
        for op in ops:
            rm.add_dynamic_config(regex=".*", operation_name=op, num_bits=8)
    elif fmt == "w8a16":
        for op in ops:
            rm.add_static_config(regex=".*", operation_name=op, activation_num_bits=16, weight_num_bits=8)
    else:
        return recipe.weight_only_wi8_afp32()
    return rm.get_quantization_recipe()


def quantize(fp32: Path, fmt: str, out: Path, calib: list[np.ndarray] | None = None) -> None:
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_quantizer import quantizer

    qt = quantizer.Quantizer(str(fp32), _recipe(fmt))
    if fmt == "w8a16":
        in_name = next(iter(Interpreter(model_path=str(fp32)).get_signature_runner().get_input_details()))
        res = qt.quantize(qt.calibrate({"serving_default": [{in_name: x} for x in calib]}))
    else:
        res = qt.quantize()
    res.export_model(str(out), overwrite=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="probe | finetune (varsayılan: finetune varsa o)")
    ap.add_argument("--formats", default=",".join(DEFAULT), help=f"virgülle: {ALL}")
    ap.add_argument("--calib-n", type=int, default=128, help="w8a16 kalibrasyon görüntüsü")
    ap.add_argument("--random-init", action="store_true", help="base boyutlarında rastgele ağırlık")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ship", default="dyn8", help="uygulamaya gidecek biçim (manifest satırı bunun için)")
    ap.add_argument("--release-tag", default="m1-v1", help="GitHub Release etiketi (manifest URL'si)")
    ap.add_argument("--repo", default="ahmetefeceyhan/calorie-tracker")
    a = ap.parse_args(argv)
    fmts = a.formats.split(",")
    if bad := set(fmts) - set(ALL):
        raise SystemExit(f"bilinmeyen biçim: {bad}")
    out = Path(a.out) if a.out else train.OUT / "litert"
    out.mkdir(parents=True, exist_ok=True)

    if a.random_init:
        model = FoodClassifier(load_backbone("random"), 25).eval()
        st = {"names": [f"c{i}" for i in range(25)], "temperature": 1.0, "cfg": {"model": "random", "data": None}}
        tag = "random"
    else:
        name = a.ckpt or ("finetune" if (train.OUT / "finetune.pt").exists() else "probe")
        model, st = load_ckpt(train.OUT / f"{name}.pt")
        if st["temperature"] == 1.0:
            print("UYARI: temperature=1.0 — önce `calibrate` çalıştırdın mı?")
        tag = f"{name}-u{st['cfg'].get('unfreeze', 0)}"
    wrapper = ExportWrapper(model.cpu().float(), st["temperature"]).eval()

    fp32 = out / "m1_fp32.tflite"
    print("fp32 dönüştürülüyor…", flush=True)
    diff = convert_fp32(wrapper, fp32)

    calib = None
    if "w8a16" in fmts:
        if st["cfg"]["data"] is None:
            calib = [np.random.rand(1, IMG_SIZE, IMG_SIZE, 3).astype(np.float32) for _ in range(8)]
        else:
            tr = load_splits(st["cfg"]["data"])[0]["train"]
            idx = np.random.default_rng(0).choice(len(tr.labels), min(a.calib_n, len(tr.labels)), replace=False)
            calib = [nhwc01(tr.items[i]) for i in idx]
    for f in fmts:
        if f != "fp32":
            print(f"{f} quantize ediliyor…", flush=True)
            quantize(fp32, f, out / f"m1_{f}.tflite", calib)
    if "fp32" not in fmts:
        fp32.unlink()

    files = {f: out / f"m1_{f}.tflite" for f in fmts}
    meta = {
        "schema_version": 1,
        "model_id_prefix": f"siglip2-base-tf25-{tag}",
        "classes": st["names"],
        "temperature": st["temperature"],
        "preprocessing_schema_version": 2,
        "input": {"shape": [1, IMG_SIZE, IMG_SIZE, 3], "dtype": "float32", "layout": "NHWC", "range": [0, 1]},
        "outputs": {"probs": [1, len(st["names"])], "embedding": [1, model.head.in_features]},
        "recommended": {"cpu": "dyn8", "gpu_delegate": "fp16"},
        "fp32_max_abs_diff_vs_pytorch": diff,
        "files": {f: {"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)} for f, p in files.items()},
    }
    (out / "m1_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if a.ship in meta["files"]:
        f = meta["files"][a.ship]
        entry = {
            "id": "m1_classifier",
            "file": f["file"],
            "url": f"https://github.com/{a.repo}/releases/download/{a.release_tag}/{f['file']}",
            "sha256": f["sha256"],
            "bytes": f["bytes"],
            "required": True,
            "title": "Yemek tanıma",
        }
        (out / "m1_manifest_entry.json").write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
        print(f"manifest satırı → {out / 'm1_manifest_entry.json'}")
    for f, d in meta["files"].items():
        print(f"  {f:6s} {d['bytes'] / 1e6:7.1f} MB  {d['sha256'][:12]}…")
    print(f"→ {out}")
    return meta


if __name__ == "__main__":
    main()
