"""M5 diyalog kayıtları: biçim, doğrulama, okuma/yazma.

Bir kayıt = (ajanın bağlamı + kullanıcının serbest metni) → ajanın yapması gereken SIRADAKİ araç çağrıları.

    {"id": "t001", "category": "fraction",
     "context": {... contracts/agent_context.schema.json ...},
     "user_text": "yarısını yedim",
     "calls": [{"name": "log_meal", "arguments": {"class_id": 3, "grams": 250, "eaten_fraction": 0.5}}]}

`calls` boş liste = ajan hiçbir araç çağırmamalı (konu dışı metin). Beklenen çağrıların kuralları
(hangi metin → hangi araç) `docs/AJAN_DIYALOG.md`'de; generator ve elle yazılan test seti aynı kurallara uyar.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import jsonschema

from kalori.contracts import tools, validate

CATEGORIES = (
    "confirm",  # "tamam kaydet" → log_meal(seçili, ekrandaki gramaj)
    "grams",  # "200 gram" → log_meal(seçili, 200)
    "fraction",  # "yarısını yedim" → log_meal(..., eaten_fraction=0.5)
    "time",  # "dün akşam yedim" → log_meal(..., timestamp=...)
    "fraction_time",  # ikisi birden
    "correct_known",  # "bu pilav değil bulgur" (adaylarda var) → estimate_grams(photo_id, class_id)
    "correct_unknown",  # "bu karnıyarık" (adaylarda yok) → lookup_nutrition(name)
    "addon",  # "üstüne yoğurt ekledim" → lookup_nutrition(name)
    "nutrition",  # "kaç kalori" → lookup_nutrition(class_id)
    "alternatives",  # "başka seçenek göster" → show_topk(k=5)
    "plate",  # "tabak küçük" → ask_user(plate_size)
    "unsure",  # "emin değilim" → ask_user(slider, wide)
    "none",  # konu dışı → []
)

TEST_SET = Path(__file__).resolve().parents[4] / "data" / "m5_agent" / "dialogs_test.jsonl"
MINUTE = "%Y-%m-%dT%H:%M"
_MINUTE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")


@lru_cache
def _tool_schemas() -> dict[str, dict]:
    """tools.json'daki parametre şemaları; fazladan argümana izin verilmez."""
    return {t["name"]: {**t["parameters"], "additionalProperties": False} for t in tools()}


def validate_call(call: dict) -> None:
    """Çağrı tools.json'a uyuyor mu (ad, zorunlu argümanlar, tipler, aralıklar). Uymuyorsa ValueError."""
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        raise ValueError(f"çağrı {{name, arguments}} olmalı: {call!r}")
    schemas = _tool_schemas()
    if call["name"] not in schemas:
        raise ValueError(f"bilinmeyen araç: {call['name']!r}")
    try:
        jsonschema.validate(call["arguments"], schemas[call["name"]])
    except jsonschema.ValidationError as e:
        raise ValueError(f"{call['name']}: {e.message}") from None


def validate_record(rec: dict) -> dict:
    """Biçim + tools.json + bağlamla tutarlılık. Geçersizse ValueError; geçerliyse kaydı döner."""
    missing = {"id", "category", "context", "user_text", "calls"} - set(rec)
    if missing:
        raise ValueError(f"{rec.get('id')}: eksik alan {sorted(missing)}")
    rid = rec["id"]
    if rec["category"] not in CATEGORIES:
        raise ValueError(f"{rid}: bilinmeyen kategori {rec['category']!r}")
    if not rec["user_text"].strip():
        raise ValueError(f"{rid}: boş metin")
    ctx = rec["context"]
    try:
        validate("agent_context", ctx)
    except jsonschema.ValidationError as e:
        raise ValueError(f"{rid}: bağlam şemaya uymuyor: {e.message}") from None

    known_ids = {c["class_id"] for c in ctx["candidates"]}
    if ctx["selected"]:
        known_ids.add(ctx["selected"]["class_id"])
    now = datetime.strptime(ctx["now"], MINUTE)
    for call in rec["calls"]:
        try:
            validate_call(call)
        except ValueError as e:
            raise ValueError(f"{rid}: {e}") from None
        args = call["arguments"]
        if "photo_id" in args and args["photo_id"] != ctx["photo_id"]:
            raise ValueError(f"{rid}: photo_id bağlamdakiyle aynı değil")
        if "class_id" in args and args["class_id"] not in known_ids:
            raise ValueError(f"{rid}: class_id {args['class_id']} bağlamda yok")
        if call["name"] == "log_meal":
            if "class_id" not in args:
                raise ValueError(f"{rid}: log_meal class_id'siz yazılmaz (kural: seçili yemeğin kimliği verilir)")
            ts = args.get("timestamp")
            if ts is not None and (not _MINUTE_RE.match(ts) or datetime.strptime(ts, MINUTE) > now):
                raise ValueError(f"{rid}: timestamp {ts!r} geçersiz ya da gelecekte")
    return rec


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    return n


def tr_lower(s: str) -> str:
    """Türkçe küçük harf: I → ı, İ → i."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def skeleton(text: str, ctx: dict) -> str:
    """Metnin kalıbı: bağlamdaki yemek adları ve sayılar yer tutucuyla değişir, noktalama atılır.

    Test seti ile eğitim verisi arasında sızıntı kontrolü için: aynı kalıp (yalnızca yemek adı ya da sayı farklı)
    iki tarafta birden olmamalı.
    """
    t = tr_lower(text)
    names = {tr_lower(c["name"]) for c in ctx["candidates"]}
    if ctx["selected"]:
        names.add(tr_lower(ctx["selected"]["name"]))
    for n in sorted(names, key=len, reverse=True):
        t = t.replace(n, "<yemek>")
    t = re.sub(r"\d+([.,]\d+)?", "<n>", t)
    t = re.sub(r"[^\w<>\s]", " ", t)
    return " ".join(t.split())


def canonical_context(ctx: dict) -> dict:
    """Bağlamı Dart'ın `AgentContext.toJson` çıktısıyla aynı anahtar sırasına ve sayı tiplerine getirir.

    Dart'ta double her zaman `250.0` diye yazılır; Python'da 250 (int) gelirse model eğitimde ve cihazda farklı
    metin görür. Bu yüzden gramaj, olasılık ve çap her zaman float'a çevrilir.
    """
    sel = ctx["selected"]
    return {
        "schema_version": ctx["schema_version"],
        "now": ctx["now"],
        "photo_id": ctx["photo_id"],
        "candidates": [
            {"class_id": c["class_id"], "name": c["name"], "prob": float(c["prob"])} for c in ctx["candidates"]
        ],
        "selected": None
        if sel is None
        else {
            "class_id": sel["class_id"],
            "name": sel["name"],
            "grams": float(sel["grams"]),
            "lo90_g": float(sel["lo90_g"]),
            "hi90_g": float(sel["hi90_g"]),
        },
        "plate_diameter_cm": float(ctx["plate_diameter_cm"]),
    }


def context_prompt(ctx: dict) -> str:
    """Bağlamın modele verilen metni: tek satır JSON. Dart'ta `jsonEncode(context.toJson())` ile birebir aynı
    (iki tarafın testi aynı örnek için aynı metni bekler)."""
    return json.dumps(canonical_context(ctx), ensure_ascii=False, separators=(",", ":"))
