"""M5 ajanının araç çağrısı metrikleri (fine-tune öncesi / sonrası tablosu, #28).

    python -m kalori.m5_agent.evaluate <gold.jsonl> <pred.jsonl>

`pred.jsonl` satırı: {"id": ..., "calls": [...]} ya da modelin ham çıktısı {"id": ..., "output": "..."}.
Ham çıktı JSON dizisi olarak çözülür; FunctionGemma'nın kendi çağrı biçimi #28'de `parse` ile bu biçime çevrilir.

Metrikler (hepsi örnek başına, oran):
- `invalid`: çıktı çözülemedi ya da bir çağrı tools.json'a uymuyor
- `name_acc`: araç adları dizisi aynı (boş = boş: konu dışı metinde araç çağırmamak da doğru sayılır)
- `exact`: adlar + argümanlar tam aynı (sayılar 1e-6 toleransla)
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

from kalori.m5_agent.dialogs import read_jsonl, validate_call


def parse_json_calls(text: str) -> list[dict] | None:
    """Ham çıktı → çağrı listesi. JSON dizisi değilse ya da bir çağrı geçersizse None."""
    try:
        calls = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list):
        return None
    try:
        for c in calls:
            validate_call(c)
    except ValueError:
        return None
    return calls


def _same(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(a - b) < 1e-6
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _default_args(call: dict) -> dict:
    """Varsayılan değeri açıkça yazılmış argümanı yazılmamış saymak için (log_meal eaten_fraction=1)."""
    args = dict(call["arguments"])
    if call["name"] == "log_meal" and args.get("eaten_fraction") == 1:
        del args["eaten_fraction"]
    return {"name": call["name"], "arguments": args}


def score(gold: list[dict], preds: dict[str, list[dict] | None]) -> dict:
    """gold: kayıtlar; preds: id → çağrı listesi (None = geçersiz çıktı). Eksik tahmin geçersiz sayılır."""
    rows = defaultdict(lambda: {"n": 0, "invalid": 0, "name_acc": 0, "exact": 0})
    for rec in gold:
        pred = preds.get(rec["id"])
        for key in ("all", rec["category"]):
            r = rows[key]
            r["n"] += 1
            if pred is None:
                r["invalid"] += 1
                continue
            r["name_acc"] += [c["name"] for c in pred] == [c["name"] for c in rec["calls"]]
            r["exact"] += _same([_default_args(c) for c in pred], [_default_args(c) for c in rec["calls"]])
    return {k: {"n": v["n"], **{m: v[m] / v["n"] for m in ("invalid", "name_acc", "exact")}} for k, v in rows.items()}


def to_markdown(result: dict) -> str:
    lines = ["| kategori | n | geçersiz | araç adı doğru | tam eşleşme |", "|---|---:|---:|---:|---:|"]
    for k in ["all", *sorted(k for k in result if k != "all")]:
        r = result[k]
        lines.append(f"| {k} | {r['n']} | {r['invalid']:.1%} | {r['name_acc']:.1%} | {r['exact']:.1%} |")
    return "\n".join(lines)


def load_predictions(path: str) -> dict[str, list[dict] | None]:
    out: dict[str, list[dict] | None] = {}
    for p in read_jsonl(path):
        if "calls" in p:
            out[p["id"]] = parse_json_calls(json.dumps(p["calls"]))
        else:
            out[p["id"]] = parse_json_calls(p.get("output", ""))
    return out


def main(gold_path: str, pred_path: str) -> None:
    print(to_markdown(score(read_jsonl(gold_path), load_predictions(pred_path))))


if __name__ == "__main__":
    main(*sys.argv[1:3])
