import copy
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from kalori.contracts import CONTRACTS_DIR
from kalori.m5_agent.dialogs import (
    CATEGORIES,
    TEST_SET,
    canonical_context,
    context_prompt,
    read_jsonl,
    skeleton,
    validate_call,
    validate_record,
)
from kalori.m5_agent.evaluate import parse_json_calls, score, to_markdown
from kalori.m5_agent.generate_dialogs import CONFIG, generate, paraphrase, time_phrases

TEST = read_jsonl(TEST_SET)
CTX = json.loads((CONTRACTS_DIR / "examples" / "agent_context.example.json").read_text(encoding="utf-8"))


def _cfg(n=400):
    cfg = yaml.safe_load(Path(CONFIG).read_text(encoding="utf-8"))
    return {**cfg, "n": n}


# --- test seti ---------------------------------------------------------------------------------------------------


def test_test_set_valid_and_covers_every_category():
    ids = [r["id"] for r in TEST]
    assert len(ids) == len(set(ids))
    for r in TEST:
        validate_record(r)
        assert r["context"] == canonical_context(r["context"]), r["id"]
    counts = Counter(r["category"] for r in TEST)
    assert set(counts) == set(CATEGORIES)
    assert min(counts.values()) >= 3, counts


def test_gold_scores_perfect():
    res = score(TEST, {r["id"]: r["calls"] for r in TEST})
    assert res["all"] == {"n": len(TEST), "invalid": 0, "name_acc": 1, "exact": 1}


# --- bağlam ------------------------------------------------------------------------------------------------------


def test_context_prompt_matches_dart():
    """Dart'taki eşi: app/test/core/contracts_test.dart 'AgentContext istem metni Python context_prompt ile aynı'."""
    assert context_prompt(CTX) == (
        '{"schema_version":1,"now":"2026-12-20T13:05","photo_id":"photo-1","candidates":['
        '{"class_id":3,"name":"Kuru fasulye","prob":0.62},{"class_id":7,"name":"Pilav","prob":0.21},'
        '{"class_id":12,"name":"Nohut","prob":0.09}],"selected":{"class_id":3,"name":"Kuru fasulye",'
        '"grams":250.0,"lo90_g":180.0,"hi90_g":340.0},"plate_diameter_cm":26.0}'
    )


def test_canonical_context_casts_ints_to_float():
    ctx = copy.deepcopy(CTX)
    ctx["selected"]["grams"] = 250
    ctx["plate_diameter_cm"] = 26
    assert context_prompt(ctx) == context_prompt(CTX)


def test_skeleton_masks_names_and_numbers():
    assert skeleton("Bu Kuru Fasulye değil, PİLAV! 250 gr", CTX) == "bu <yemek> değil <yemek> <n> gr"


# --- doğrulama ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        {"name": "eat", "arguments": {}},
        {"name": "log_meal", "arguments": {}},  # grams zorunlu
        {"name": "log_meal", "arguments": {"grams": 100, "porsiyon": 1}},  # fazladan argüman
        {"name": "ask_user", "arguments": {"kind": "slider_big"}},
        {"name": "show_topk", "arguments": {"k": 9}},
        {"name": "log_meal", "arguments": {"grams": 100, "eaten_fraction": 1.5}},
        {"name": "log_meal", "arguments": {"grams": "100"}},
        {"name": "log_meal"},
    ],
)
def test_validate_call_rejects(call):
    with pytest.raises(ValueError):
        validate_call(call)


def _rec(calls, ctx=CTX):
    return {"id": "x", "category": "confirm", "context": ctx, "user_text": "tamam", "calls": calls}


@pytest.mark.parametrize(
    "calls",
    [
        [{"name": "log_meal", "arguments": {"class_id": 99, "grams": 100.0}}],  # bağlamda olmayan sınıf
        [{"name": "estimate_grams", "arguments": {"photo_id": "photo-9", "class_id": 7}}],  # başka fotoğraf
        [{"name": "log_meal", "arguments": {"grams": 100.0}}],  # class_id'siz
        [{"name": "log_meal", "arguments": {"class_id": 3, "grams": 1.0, "timestamp": "2026-12-21T09:00"}}],  # gelecek
        [{"name": "log_meal", "arguments": {"class_id": 3, "grams": 1.0, "timestamp": "2026-12-19 19:00"}}],
    ],
)
def test_validate_record_rejects(calls):
    with pytest.raises(ValueError):
        validate_record(_rec(calls))


def test_validate_record_rejects_bad_context():
    ctx = {**CTX, "now": "2026-12-20T13:05:00"}
    with pytest.raises(ValueError, match="bağlam"):
        validate_record(_rec([], ctx))


# --- generator ---------------------------------------------------------------------------------------------------


def test_time_phrases():
    now = datetime(2026, 12, 20, 9, 15)
    t = dict(time_phrases(now))
    assert t["dün akşam"] == datetime(2026, 12, 19, 19, 0)
    assert t["dün öğlen"] == datetime(2026, 12, 19, 12, 30)
    assert t["iki saat önce"] == t["2 saat önce"] == datetime(2026, 12, 20, 7, 15)
    assert "bu sabah" not in t and "bugün öğlen" not in t  # henüz olmadı
    t = dict(time_phrases(datetime(2026, 12, 20, 14, 0)))
    assert t["bu sabah"] == datetime(2026, 12, 20, 8, 30)
    assert t["bugün öğlen"] == datetime(2026, 12, 20, 12, 30)


def test_generate_is_deterministic_valid_and_leak_free():
    train, val, stats = generate(_cfg(), TEST)
    train2, val2, _ = generate(_cfg(), TEST)
    assert train == train2 and val == val2
    recs = train + val
    assert len(recs) == 400 - stats["dropped_test_overlap"]
    for r in recs:
        validate_record(r)
        assert "anchors" not in r
        assert r["context"] == canonical_context(r["context"])
    assert {r["category"] for r in recs} == set(CATEGORIES)
    test_skeletons = {skeleton(r["user_text"], r["context"]) for r in TEST}
    assert not any(skeleton(r["user_text"], r["context"]) in test_skeletons for r in recs)
    assert len(val) == int(len(recs) * 0.1)


def test_generate_drops_records_matching_test_skeleton():
    fake_test = [{**TEST[0], "user_text": "tamam"}]  # şablonlardan biri
    _, _, stats = generate(_cfg(), fake_test)
    assert stats["dropped_test_overlap"] > 0


def test_paraphrase_keeps_anchors_and_calls():
    rec = {"id": "g", "category": "fraction", "user_text": "yarısını yedim", "anchors": ["yarısını"], "calls": [1]}
    out = paraphrase(
        rec,
        3,
        lambda prompt: 'Tabii: ["Yarısını yedim sadece", "yarısını yedim", "yarım yedim", 5, "ancak YARISINI yedim"]',
    )
    assert [r["user_text"] for r in out] == ["Yarısını yedim sadece", "ancak YARISINI yedim"]
    assert all(r["calls"] == [1] and r["source"] == "paraphrase" for r in out)


@pytest.mark.parametrize("reply", ["anlamadım", "[bozuk", '{"a": 1}'])
def test_paraphrase_survives_bad_output(reply):
    rec = {"id": "g", "user_text": "tamam", "anchors": [], "calls": []}
    assert paraphrase(rec, 2, lambda _: reply) == []


def test_generate_with_paraphraser():
    cfg = _cfg(100)
    cfg["paraphrase"] = {**cfg["paraphrase"], "fraction": 1.0}
    train, val, stats = generate(cfg, TEST, llm=lambda prompt: '["' + prompt.rsplit("Cümle: ", 1)[1] + ' lütfen"]')
    assert stats["paraphrase"] > 0
    assert all(r["user_text"].endswith(" lütfen") for r in train + val if r["source"] == "paraphrase")


# --- metrikler ---------------------------------------------------------------------------------------------------


def test_parse_json_calls():
    assert parse_json_calls('[{"name": "show_topk", "arguments": {"k": 5}}]') == [
        {"name": "show_topk", "arguments": {"k": 5}}
    ]
    assert parse_json_calls('{"name": "show_topk", "arguments": {"k": 5}}') == [
        {"name": "show_topk", "arguments": {"k": 5}}
    ]
    assert parse_json_calls("[]") == []
    assert parse_json_calls("show_topk(5)") is None
    assert parse_json_calls('[{"name": "show_topk", "arguments": {"k": 50}}]') is None


def test_score():
    gold = [
        {"id": "a", "category": "fraction", "calls": [{"name": "log_meal", "arguments": {"class_id": 1, "grams": 2}}]},
        {"id": "b", "category": "none", "calls": []},
        {"id": "c", "category": "none", "calls": []},
        {"id": "d", "category": "plate", "calls": [{"name": "ask_user", "arguments": {"kind": "plate_size"}}]},
    ]
    preds = {
        # eaten_fraction=1 varsayılanı yazılmamış saymak doğru; 2 ile 2.0 aynı
        "a": [{"name": "log_meal", "arguments": {"class_id": 1, "grams": 2.0, "eaten_fraction": 1}}],
        "b": [],
        "c": [{"name": "show_topk", "arguments": {"k": 5}}],
        # "d" yok → geçersiz sayılır
    }
    res = score(gold, preds)
    assert res["all"] == {"n": 4, "invalid": 0.25, "name_acc": 0.5, "exact": 0.5}
    assert res["none"]["name_acc"] == 0.5
    assert "| all | 4 | 25.0% | 50.0% | 50.0% |" in to_markdown(res)


def test_score_args_mismatch_counts_name_only():
    gold = [{"id": "a", "category": "grams", "calls": [{"name": "log_meal", "arguments": {"class_id": 1, "grams": 2}}]}]
    res = score(gold, {"a": [{"name": "log_meal", "arguments": {"class_id": 1, "grams": 3}}]})
    assert (res["all"]["name_acc"], res["all"]["exact"]) == (1, 0)


def test_display_names_cover_all_classes():
    from kalori.contracts import classes, display_names

    names = display_names()
    assert len(names) == len(classes())
    assert names[classes().index("cig_kofte")] == "Çiğ köfte"
    assert all("_" not in n for n in names), "her sınıfın Türkçe adı olmalı"
