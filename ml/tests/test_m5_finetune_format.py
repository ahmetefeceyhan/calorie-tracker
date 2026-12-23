"""#28 fine-tune betiğinin GPU gerektirmeyen kısmı: girdi biçimi, araç bildirimleri, çıktı çözücü."""

import json

from kalori.contracts import tools
from kalori.m5_agent.dialogs import TEST_SET, context_prompt, read_jsonl
from kalori.m5_agent.finetune_functiongemma import (
    DEVELOPER_PROMPT,
    NO_CALL_REPLY,
    format_function_calls,
    messages,
    parse_function_calls,
    tool_declarations,
    user_message,
)

GOLD = read_jsonl(TEST_SET)


def test_tool_declarations_cover_tools_json():
    decl = tool_declarations()
    assert [d["function"]["name"] for d in decl] == [t["name"] for t in tools()]
    ask = next(d for d in decl if d["function"]["name"] == "ask_user")["function"]["parameters"]
    assert ask["properties"]["kind"]["type"] == "string"  # enum'a tip eklendi
    assert all("returns" not in d["function"] for d in decl)
    assert "type" not in tools()[4]["parameters"]["properties"]["kind"]  # kaynak değişmedi


def test_user_message_is_context_line_then_text():
    rec = GOLD[0]
    msg = user_message(rec)
    line, text = msg.split("\n", 1)
    assert line == context_prompt(rec["context"])
    assert text == rec["user_text"]


def test_messages_with_and_without_answer():
    with_call = next(r for r in GOLD if r["calls"])
    m = messages(with_call, with_answer=True)
    assert [x["role"] for x in m] == ["developer", "user", "assistant"]
    assert m[0]["content"] == DEVELOPER_PROMPT
    assert [c["function"]["name"] for c in m[2]["tool_calls"]] == [c["name"] for c in with_call["calls"]]
    assert len(messages(with_call, with_answer=False)) == 2
    no_call = next(r for r in GOLD if not r["calls"])
    assert messages(no_call, with_answer=True)[2] == {"role": "assistant", "content": NO_CALL_REPLY}


def test_parse_roundtrip_on_every_gold_record():
    for rec in GOLD:
        text = format_function_calls(rec["calls"])
        parsed = parse_function_calls(text) if rec["calls"] else parse_function_calls(NO_CALL_REPLY)
        assert parsed == rec["calls"], rec["id"]


def test_parse_handles_commas_inside_strings_and_json_fallback():
    t = "<start_function_call>call:lookup_nutrition{name:<escape>yoğurt, sade<escape>}<end_function_call>"
    assert parse_function_calls(t) == [{"name": "lookup_nutrition", "arguments": {"name": "yoğurt, sade"}}]
    js = json.dumps([{"name": "show_topk", "arguments": {"k": 5}}])
    assert parse_function_calls(js) == [{"name": "show_topk", "arguments": {"k": 5}}]


def test_parse_rejects_invalid_output():
    assert (
        parse_function_calls("<start_function_call>call:log_meal{class_id:2}<end_function_call>") is None
    )  # grams yok
    assert parse_function_calls("<start_function_call>call:format_disk{}<end_function_call>") is None
    assert parse_function_calls("<start_function_call>bozuk") is None
    assert parse_function_calls("[{bozuk json") is None
    assert parse_function_calls("Merhaba!") == []


def test_bf16_only_on_real_hardware_support():
    from kalori.m5_agent.finetune_functiongemma import use_bf16

    assert not use_bf16(True, (7, 5))  # Colab T4: float32
    assert use_bf16(True, (8, 0))  # A100
    assert use_bf16(True, (8, 9))  # L4
    assert not use_bf16(False, None)
