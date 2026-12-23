"""M1 linear probe: sentetik veri + küçük rastgele SigLIP ile uçtan uca.
torch / transformers kurulu değilse atlanır (CI yalnızca [dev] kurar; GPU ve veri gerekmez)."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")


def _make_data(root, n_cls=25, per=(6, 2, 2)):
    from PIL import Image

    rng = np.random.default_rng(0)
    for split, n in zip(("train", "val", "test"), per, strict=True):
        for c in range(n_cls):
            d = root / split / f"yemek_{c:02d}"
            d.mkdir(parents=True)
            base = np.array([c * 10 % 255, (c * 37) % 255, (c * 91) % 255], np.float32)
            for i in range(n):
                img = np.clip(base + rng.normal(0, 25, (64, 80, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(img).save(d / f"{i}.jpg")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    from kalori.m1_recognition import common, train

    _make_data(tmp_path / "data")
    for d in ("contracts", "app_contracts"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "classes.json").write_text('{"schema_version": 1, "classes": []}')
    monkeypatch.setattr(common, "CONTRACTS_DIR", tmp_path / "contracts")
    monkeypatch.setattr(common, "APP_CONTRACTS_DIR", tmp_path / "app_contracts")
    monkeypatch.setattr(train, "OUT", tmp_path / "out")
    monkeypatch.setattr(train, "SPLITS", tmp_path / "splits.json")
    return tmp_path


def test_probe_end_to_end(sandbox):
    from kalori.m1_recognition import train

    args = ["probe", "--data", str(sandbox / "data"), "--model", "random-tiny", "--workers", "0", "--bs", "16"]
    res = train.main(args)
    assert res["test_top1"] > 0.3  # renkler sınıfı ele veriyor; rastgele omurga bile öğrenmeli
    assert (sandbox / "out" / "probe.pt").exists()

    classes = json.loads((sandbox / "contracts" / "classes.json").read_text())["classes"]
    assert len(classes) == 25 and classes == sorted(classes)
    assert (sandbox / "app_contracts" / "classes.json").read_text() == (
        sandbox / "contracts" / "classes.json"
    ).read_text()

    m = json.loads((sandbox / "splits.json").read_text())
    assert m["n"] == {"train": 150, "val": 50, "test": 50}

    # ikinci çalıştırma önbellekten gelir ve aynı sınıf sırasını kabul eder (eğitim CPU'da tam deterministik değil:
    # Windows'ta 50 test örneğinden biri değişebiliyor)
    assert train.main(args)["test_top1"] == pytest.approx(res["test_top1"], abs=0.05)


def test_finetune_and_calibrate(sandbox):
    from kalori.m1_recognition import calibrate, train

    common = ["--data", str(sandbox / "data"), "--model", "random-tiny", "--workers", "0"]
    train.main(["probe", *common, "--bs", "16"])
    res = train.main(["finetune", *common, "--epochs", "1", "--bs", "8", "--accum", "1", "--unfreeze", "1"])
    assert (sandbox / "out" / "finetune.pt").exists() and len(res["history"]) == 1

    cal = calibrate.main(["--workers", "0"])  # finetune.pt'yi seçmeli
    assert cal["ckpt"] == "finetune" and cal["temperature"] > 0
    assert (
        cal["test_nll_after"] <= cal["test_nll_before"] + 1e-4
    )  # T, NLL'i val'de minimize eder; test'te kötüleşmemeli
    cal_p = calibrate.main(["--ckpt", "probe", "--workers", "0"])  # probe: önbellekten
    assert cal_p["ckpt"] == "probe"

    import torch

    assert torch.load(sandbox / "out" / "finetune.pt", weights_only=False)["temperature"] == cal["temperature"]


def test_export_and_eval(sandbox):
    """Tam hat: probe → calibrate → LiteRT (fp32/fp16/dyn8) → eval. litert-torch yoksa (Windows, CI) atlanır."""
    pytest.importorskip("litert_torch")
    pytest.importorskip("ai_edge_quantizer")
    from kalori.m1_recognition import calibrate, eval, export_litert, train

    train.main(["probe", "--data", str(sandbox / "data"), "--model", "random-tiny", "--workers", "0", "--bs", "16"])
    calibrate.main(["--workers", "0"])
    meta = export_litert.main(["--formats", "fp32,fp16,dyn8"])
    assert set(meta["files"]) == {"fp32", "fp16", "dyn8"} and meta["fp32_max_abs_diff_vs_pytorch"] < 1e-3
    assert meta["outputs"]["probs"] == [1, 25]
    entry = json.loads((sandbox / "out" / "litert" / "m1_manifest_entry.json").read_text())
    assert entry["file"] == "m1_dyn8.tflite" and entry["url"].startswith("https://") and len(entry["sha256"]) == 64
    res = eval.main(["--workers", "0", "--threads", "1"])
    assert res["rows"]["fp32"]["agree_pytorch"] > 0.98
    assert res["rows"]["fp16"]["agree_pytorch"] > 0.95
    assert (sandbox / "out" / "eval.md").exists()


def test_export_wrapper_contract():
    """Grafın sözleşmesi: NHWC [0,1] girer; olasılıklar toplamı 1, embedding birim uzunlukta."""
    import torch

    from kalori.m1_recognition.common import ExportWrapper, FoodClassifier, load_backbone

    w = ExportWrapper(FoodClassifier(load_backbone("random-tiny"), 25), temperature=1.7).eval()
    with torch.no_grad():
        p, e = w(torch.rand(2, 224, 224, 3))
    assert p.shape == (2, 25) and e.shape == (2, 64)
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    torch.testing.assert_close(e.norm(dim=1), torch.ones(2))


def test_class_order_mismatch_fails(sandbox):
    from kalori.m1_recognition import common

    common.check_classes(["a", "b"])
    with pytest.raises(SystemExit):
        common.check_classes(["b", "a"])


def test_metrics():
    from kalori.m1_recognition.common import ece, topk_acc

    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.5, 0.4, 0.1]])
    y = np.array([0, 1, 1])
    acc = topk_acc(p, y, ks=(1, 2))
    assert acc["top1"] == pytest.approx(1 / 3) and acc["top2"] == pytest.approx(1.0)
    assert 0 <= ece(p, y) <= 1


def test_leakage_check_finds_planted_duplicates(sandbox):
    """Test bölümüne train'den kopyalanmış 3 görüntü konur; kontrol bunları bulmalı."""
    import shutil

    from kalori.m1_recognition import check_leakage, train

    src = sorted((sandbox / "data" / "train" / "yemek_00").glob("*.jpg"))[:3]
    for i, p in enumerate(src):
        shutil.copy(p, sandbox / "data" / "test" / "yemek_00" / f"dup{i}.jpg")
    train.main(["probe", "--data", str(sandbox / "data"), "--model", "random-tiny", "--workers", "0", "--bs", "16"])
    res = check_leakage.main([])
    assert res["test"]["exact_pixel_dup"] >= 3 and res["test"]["any_suspect"] >= 3
    assert res["test"]["n_clean"] <= res["n"]["test"] - 3
    assert (train.OUT / "leakage_pairs.jpg").exists()
