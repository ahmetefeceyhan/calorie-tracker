"""FunctionGemma için sentetik diyalog üretimi (Rol A).

    python -m kalori.m5_agent.generate_dialogs [--config configs/m5.yaml] [--paraphrase-url URL --paraphrase-model M]

1. Şablon + yuva doldurma (CPU, deterministik): her kategori için bağlam üretilir, metin şablondan doldurulur,
   beklenen çağrılar kurallardan (`docs/AJAN_DIYALOG.md`) hesaplanır.
2. İsteğe bağlı parafraz (GPU): OpenAI uyumlu bir uç noktadaki büyük açık model (ör. vLLM) metni farklı
   söyleyişlerle yeniden yazar. Çağrılar DEĞİŞMEZ; yuva değerleri ("çapa"lar: yemek adı, sayı, oran/zaman ifadesi)
   parafrazda aynen geçmiyorsa parafraz atılır.
3. Her kayıt `dialogs.validate_record`'dan geçer. Kalıbı (`dialogs.skeleton`) elle yazılmış test setindeki bir
   kayıtla aynı olan kayıt atılır: test seti eğitimde görülmez.

Çıktı: `<out_dir>/agent_dialogs_{train,val}.jsonl` (data/processed/ commit'lenmez).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import urllib.request
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from kalori.contracts import display_names
from kalori.m5_agent.dialogs import (
    CATEGORIES,
    MINUTE,
    TEST_SET,
    canonical_context,
    read_jsonl,
    skeleton,
    tr_lower,
    validate_record,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / "ml" / "configs" / "m5.yaml"

# ---------------------------------------------------------------------------------------------------------------
# Şablonlar. Yuvalar: {sel} seçili yemek, {other} başka aday, {dish} listede olmayan yemek, {item} eklenen şey,
# {n} gram, {frac} oran ifadesi, {time} zaman ifadesi, {cm} tabak çapı.
# Test setindeki cümleler bunlardan FARKLI yazıldı; generator aynı kalıbı yakalarsa o kaydı atar.

TEMPLATES: dict[str, list[str]] = {
    "confirm": [
        "tamam",
        "kaydet",
        "evet doğru kaydet",
        "aynen öyle",
        "bu kadar yedim",
        "hepsini yedim",
        "doğru, ekle",
        "onayla",
        "olur kaydet",
        "tamamını bitirdim",
        "{sel} doğru, kaydet",
        "evet {sel}",
        "tabağın hepsini yedim",
        "doğru tahmin, günlüğe yaz",
    ],
    "grams": [
        "{n} gram",
        "{n} gr",
        "{n}g",
        "tarttım {n} gram geldi",
        "tam {n} gram",
        "{n} gram kadar vardı",
        "porsiyon {n} gramdı",
        "{n} gram yaz",
        "tartıda {n} çıktı",
        "{sel} {n} gramdı",
        "yaklaşık {n} gram yedim",
    ],
    "fraction": [
        "{frac} yedim",
        "sadece {frac} yiyebildim",
        "{frac} bitirdim gerisi kaldı",
        "ancak {frac} yedim",
        "{sel} tabağının {frac} yedim",
        "tabağın {frac} yedim",
        "{frac} yedim kalanı duruyor",
    ],
    "time": [
        "bunu {time} yedim",
        "{time} yemiştim bunu",
        "{time} yedim kaydet",
        "{time} yediğim yemek bu",
        "{sel} {time} yemiştim",
        "bu {time} yediğim tabak",
        "fotoğrafı {time} çekmiştim",
    ],
    "fraction_time": [
        "{time} {frac} yedim",
        "bunun {frac} {time} yemiştim",
        "{time} yedim ama {frac}",
        "{sel} tabağının {frac} {time} yedim",
    ],
    "correct_known": [
        "bu {sel} değil {other}",
        "{other} bu",
        "yanlış, {other} olacak",
        "aslında {other}",
        "{other} seç",
        "hayır bu {other}",
        "{sel} değil, {other}",
        "doğrusu {other}",
    ],
    "correct_unknown": [
        "bu {dish}",
        "hiçbiri değil, {dish}",
        "{dish} yedim aslında",
        "listede yok, bu {dish}",
        "bu {sel} değil {dish}",
        "yanlış bildin {dish} bu",
        "seçeneklerde yok {dish}",
    ],
    "addon": [
        "üstüne {item} ekledim",
        "yanında {item} vardı",
        "bir de {item}",
        "yanında biraz {item} vardı",
        "ayrıca {item}",
        "{item} ile birlikte yedim",
        "üzerine {item} koydum",
    ],
    "nutrition": [
        "kaç kalori",
        "bunun kalorisi ne",
        "protein ne kadar",
        "kaç kalori var bunda",
        "{sel} kaç kalori",
        "yağ oranı nedir",
        "karbonhidratı yüksek mi",
        "besin değerleri neler",
    ],
    "alternatives": [
        "başka seçenek göster",
        "diğerleri neydi",
        "daha fazla seçenek",
        "listede başka ne var",
        "başka tahminlerin var mı",
        "diğer seçenekleri göster",
    ],
    "plate": [
        "tabak küçük",
        "tabak normalden büyük",
        "bu tabak daha küçük",
        "tabağın boyu yanlış",
        "küçük tabakta yedim",
        "tabak {cm} cm",
        "tabağın çapı {cm} santim",
        "büyük servis tabağıydı",
    ],
    "unsure": [
        "emin değilim",
        "bilmiyorum ne kadar",
        "daha fazlaydı galiba",
        "bundan azdı",
        "gramajı değiştirmek istiyorum",
        "porsiyon farklıydı",
        "miktar yanlış",
    ],
    "none": [
        "merhaba",
        "teşekkürler",
        "hava nasıl",
        "nasılsın",
        "bugün çok yorgunum",
        "naber",
        "sen kimsin",
        "akşama ne pişirsem",
        "iyi geceler",
        "saat kaç",
    ],
}

FRACTIONS: list[tuple[str, float]] = [
    ("yarısını", 0.5),
    ("yarısı kadarını", 0.5),
    ("çeyreğini", 0.25),
    ("dörtte birini", 0.25),
    ("dörtte üçünü", 0.75),
    ("%30'unu", 0.3),
    ("%40'ını", 0.4),
    ("%60'ını", 0.6),
    ("%70'ini", 0.7),
    ("%80'ini", 0.8),
    ("%90'ını", 0.9),
]

_HOURS_TR = {1: "bir", 2: "iki", 3: "üç", 4: "dört", 5: "beş"}


def time_phrases(now: datetime) -> list[tuple[str, datetime]]:
    """Zaman ifadesi → kayıt zamanı. Kurallar docs/AJAN_DIYALOG.md'de; test seti aynılarını kullanır."""
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    prev = day - timedelta(days=1)
    out = [
        ("dün sabah", prev.replace(hour=8, minute=30)),
        ("dün öğlen", prev.replace(hour=12, minute=30)),
        ("dün akşam", prev.replace(hour=19)),
        ("dün gece", prev.replace(hour=22)),
        ("yarım saat önce", now - timedelta(minutes=30)),
    ]
    for h in range(1, 6):
        out.append((f"{h} saat önce", now - timedelta(hours=h)))
        out.append((f"{_HOURS_TR[h]} saat önce", now - timedelta(hours=h)))
    if now.hour >= 10:
        out.append(("bu sabah", day.replace(hour=8, minute=30)))
    if (now.hour, now.minute) >= (13, 30):
        out.append(("bugün öğlen", day.replace(hour=12, minute=30)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Bağlam


def _now(rng: random.Random) -> datetime:
    base = datetime(2026, 11, 1) + timedelta(days=rng.randrange(92))
    return base.replace(hour=rng.randrange(7, 24), minute=rng.randrange(60))


def make_context(rng: random.Random, names: list[str], *, selected: bool, photo: bool = True) -> dict:
    ids = rng.sample(range(len(names)), k=rng.choice([3, 3, 3, 4, 5]) if photo else 0)
    raw = sorted((rng.random() ** 2 for _ in ids), reverse=True)
    total = sum(raw) / rng.uniform(0.75, 0.98) if raw else 1
    cands = [{"class_id": i, "name": names[i], "prob": round(p / total, 2)} for i, p in zip(ids, raw, strict=True)]
    sel = None
    if selected and cands:
        c = rng.choice(cands[:3])
        grams = rng.randrange(12, 101) * 5.0
        s = rng.uniform(0.08, 0.45)
        sel = {
            "class_id": c["class_id"],
            "name": c["name"],
            "grams": grams,
            "lo90_g": round(grams * math.exp(-1.645 * s), 1),
            "hi90_g": round(grams * math.exp(1.645 * s), 1),
        }
    return canonical_context(
        {
            "schema_version": 1,
            "now": _now(rng).strftime(MINUTE),
            "photo_id": f"photo-{rng.randrange(1, 500)}" if photo else None,
            "candidates": cands,
            "selected": sel,
            "plate_diameter_cm": rng.choice([26.0, 26.0, 24.0, 22.0, 28.0]),
        }
    )


# ---------------------------------------------------------------------------------------------------------------
# Bir kayıt


def _name(s: str) -> str:
    """Kullanıcının yazdığı biçim: çoğunlukla küçük harf."""
    return tr_lower(s)


def make_record(rng: random.Random, category: str, cfg: dict, names: list[str]) -> dict:
    needs_sel = category not in {"correct_known", "correct_unknown", "alternatives", "none"}
    ctx = make_context(
        rng,
        names,
        selected=needs_sel or rng.random() < 0.5,
        photo=category != "none" or rng.random() < 0.7,
    )
    sel = ctx["selected"]
    templates = [t for t in TEMPLATES[category] if sel or "{sel}" not in t]
    template = rng.choice(templates)
    now = datetime.strptime(ctx["now"], MINUTE)
    slots: dict[str, str] = {}
    anchors: list[str] = []
    if sel:
        slots["sel"] = _name(sel["name"])
        if "{sel}" in template:
            anchors.append(slots["sel"])

    log_args: dict = {}
    if sel:
        log_args = {"class_id": sel["class_id"], "grams": sel["grams"]}
    calls: list[dict]

    if category == "confirm":
        calls = [{"name": "log_meal", "arguments": log_args}]
    elif category == "grams":
        n = rng.randrange(6, 121) * 5
        slots["n"] = str(n)
        anchors.append(str(n))
        calls = [{"name": "log_meal", "arguments": {**log_args, "grams": float(n)}}]
    elif category in {"fraction", "time", "fraction_time"}:
        args = dict(log_args)
        if "fraction" in category:
            slots["frac"], f = rng.choice(FRACTIONS)
            anchors.append(slots["frac"])
            args["eaten_fraction"] = f
        if "time" in category:
            slots["time"], ts = rng.choice(time_phrases(now))
            anchors.append(slots["time"])
            args["timestamp"] = ts.strftime(MINUTE)
        calls = [{"name": "log_meal", "arguments": args}]
    elif category == "correct_known":
        others = [c for c in ctx["candidates"] if not sel or c["class_id"] != sel["class_id"]]
        other = rng.choice(others)
        slots["other"] = _name(other["name"])
        anchors.append(slots["other"])
        calls = [{"name": "estimate_grams", "arguments": {"photo_id": ctx["photo_id"], "class_id": other["class_id"]}}]
    elif category == "correct_unknown":
        in_ctx = {c["name"] for c in ctx["candidates"]}
        pool = [n for n in names if n not in in_ctx] + cfg["extra_dishes"]
        slots["dish"] = _name(rng.choice(pool))
        anchors.append(slots["dish"])
        calls = [{"name": "lookup_nutrition", "arguments": {"name": slots["dish"]}}]
    elif category == "addon":
        slots["item"] = rng.choice(cfg["addon_items"])
        anchors.append(slots["item"])
        calls = [{"name": "lookup_nutrition", "arguments": {"name": slots["item"]}}]
    elif category == "nutrition":
        calls = [{"name": "lookup_nutrition", "arguments": {"class_id": sel["class_id"]}}]
    elif category == "alternatives":
        calls = [{"name": "show_topk", "arguments": {"k": 5}}]
    elif category == "plate":
        slots["cm"] = str(rng.randrange(16, 33))
        if "{cm}" in template:
            anchors.append(slots["cm"])
        calls = [{"name": "ask_user", "arguments": {"kind": "plate_size"}}]
    elif category == "unsure":
        calls = [{"name": "ask_user", "arguments": {"kind": "slider", "slider_width": "wide"}}]
    else:
        calls = []

    text = template.format(**slots)
    if rng.random() < 0.15:
        text = text.capitalize()
    return {"category": category, "context": ctx, "user_text": text, "calls": calls, "anchors": anchors}


# ---------------------------------------------------------------------------------------------------------------
# Parafraz (isteğe bağlı, GPU)

PARAPHRASE_PROMPT = """Aşağıdaki Türkçe cümle, bir kalori takip uygulamasında kullanıcının yemeği hakkında
yazdığı kısa bir mesaj.
Aynı anlamı taşıyan {k} farklı kısa mesaj yaz: günlük dil, bazen yazım hatası ya da kısaltma olabilir.
Şu ifadeler HER cümlede aynen geçmeli: {anchors}
Yalnızca JSON dizisi döndür, ör. ["...", "..."].

Cümle: {text}"""


def openai_chat(url: str, model: str) -> Callable[[str], str]:
    """OpenAI uyumlu /chat/completions çağrısı (vLLM, llama.cpp server, TGI…). Ek paket gerektirmez."""

    def call(prompt: str) -> str:
        body = json.dumps(
            {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.9}
        ).encode()
        req = urllib.request.Request(
            url.rstrip("/") + "/chat/completions", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    return call


def paraphrase(rec: dict, k: int, llm: Callable[[str], str]) -> list[dict]:
    """Kaydın metnini k farklı biçimde yazdırır; çapaları korumayan ya da bozuk çıktı atılır."""
    anchors = rec["anchors"]
    prompt = PARAPHRASE_PROMPT.format(
        k=k, anchors=", ".join(f'"{a}"' for a in anchors) or "(yok)", text=rec["user_text"]
    )
    try:
        raw = llm(prompt)
        texts = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
    except (ValueError, KeyError, OSError):
        return []
    out = []
    seen = {tr_lower(rec["user_text"]).strip()}
    for t in texts:
        if not isinstance(t, str) or not t.strip():
            continue
        low = tr_lower(t).strip()
        if low in seen or not all(tr_lower(a) in low for a in anchors):
            continue
        seen.add(low)
        out.append({**rec, "user_text": t.strip(), "source": "paraphrase"})
    return out


# ---------------------------------------------------------------------------------------------------------------


def generate(cfg: dict, test_set: list[dict], llm: Callable[[str], str] | None = None) -> tuple[list, list, Counter]:
    """(train, val, istatistik). Deterministik: aynı cfg + seed → aynı kayıtlar (parafraz hariç)."""
    rng = random.Random(cfg["seed"])
    # Uygulamanın gösterdiği adlar (ajan bağlamında da bunlar geçer): "Kuru fasulye", "Pirinç pilavı".
    names = display_names() or cfg["fallback_classes"]
    weights = [cfg["weights"][c] for c in CATEGORIES]
    banned = {skeleton(r["user_text"], r["context"]) for r in test_set}
    stats: Counter = Counter()

    records = []
    for i in range(cfg["n"]):
        rec = make_record(rng, rng.choices(CATEGORIES, weights)[0], cfg, names)
        rec = {"id": f"g{cfg['seed']}-{i:05d}", **rec, "source": "template"}
        records.append(rec)
        if llm and rng.random() < cfg["paraphrase"]["fraction"]:
            for j, p in enumerate(paraphrase(rec, cfg["paraphrase"]["per_record"], llm)):
                records.append({**p, "id": f"{rec['id']}-p{j}"})

    kept = []
    for rec in records:
        if skeleton(rec["user_text"], rec["context"]) in banned:
            stats["dropped_test_overlap"] += 1
            continue
        validate_record(rec)
        rec.pop("anchors")
        stats[rec["source"]] += 1
        stats[rec["category"]] += 1
        kept.append(rec)

    rng.shuffle(kept)
    n_val = int(len(kept) * cfg["val_frac"])
    return kept[n_val:], kept[:n_val], stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--paraphrase-url")
    ap.add_argument("--paraphrase-model")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    url = a.paraphrase_url or cfg["paraphrase"]["url"]
    model = a.paraphrase_model or cfg["paraphrase"]["model"]
    llm = openai_chat(url, model) if url and model else None

    train, val, stats = generate(cfg, read_jsonl(TEST_SET), llm)
    out = ROOT / cfg["out_dir"]
    write_jsonl(out / "agent_dialogs_train.jsonl", train)
    write_jsonl(out / "agent_dialogs_val.jsonl", val)
    print(f"train {len(train)}, val {len(val)} → {out}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
