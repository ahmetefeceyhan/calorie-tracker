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

    # ikinci çalıştırma önbellekten gelir ve aynı sınıf sırasını kabul eder
    assert train.main(args)["test_top1"] == res["test_top1"]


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
