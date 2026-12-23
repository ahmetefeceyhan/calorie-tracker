import json

from kalori.eval_weighed import class_names, evaluate, main, weighed_meals


def _meal(i, pred, grams, label="weighed", cid=0, corrected=False, kcal=200.0, ts="2026-12-24T12:00:00"):
    return {
        "schema_version": 1,
        "id": f"m{i}",
        "timestamp": ts,
        "class_id": cid,
        "predicted_g": pred,
        "grams": grams,
        "label_type": label,
        "class_corrected": corrected,
        "nutrition": {"kcal": kcal, "protein_g": 1, "carb_g": 1, "fat_g": 1},
    }


def _export(meals):
    return {"format": "kalori-ajan-export", "schema_version": 1, "meals": meals, "model_state": {}}


def test_only_weighed_with_prediction():
    ms = [_meal(1, 200, 250), _meal(2, 200, 250, label="slider_moved"), {**_meal(3, 0, 100), "predicted_g": None}]
    assert [m["id"] for m in weighed_meals(_export(ms))] == ["m1"]


def test_summary_numbers_and_coverage(tmp_path):
    ms = [_meal(1, 200, 250), _meal(2, 300, 250, corrected=True)]
    text = evaluate(weighed_meals(_export(ms)), {"m1": (180.0, 260.0), "m2": (280.0, 330.0)}, class_names())
    assert "ortalama mutlak **50 g**" in text
    assert "ortanca mutlak yüzde **20 %**" in text
    assert "1 tanesinde top-1 sınıf doğru" in text
    assert "**1/2**" in text  # m1 içinde, m2 dışında
    assert "| 1 | Aşure | evet | 200 | 250 | -50 | 20 | 180–260 ✓ |" in text


def test_cli_with_interval_rows(tmp_path, capsys):
    f = tmp_path / "yedek.json"
    f.write_text(json.dumps(_export([_meal(1, 200, 250), _meal(2, 100, 100, ts="2026-12-20T09:00:00")])), "utf-8")
    iv = tmp_path / "iv.csv"
    iv.write_text("sira,lo,hi\n1,150,300\n", "utf-8")
    main([str(f), "--intervals", str(iv), "--since", "2026-12-24", "--out", str(tmp_path / "t.md")])
    out = capsys.readouterr().out
    assert "**1** tartılı öğün" in out and "**1/1**" in out
    assert (tmp_path / "t.md").read_text("utf-8").startswith("| # |")


def test_empty_is_explained():
    assert "Tartılı öğün yok" in evaluate([], {}, {})
