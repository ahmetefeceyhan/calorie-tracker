"""#40: tartılı örneklerle uçtan uca doğruluk. Uygulamanın yedeğinden (Ayarlar → Yedekle, JSON) okur.

    python -m kalori.eval_weighed yedek.json
    python -m kalori.eval_weighed yedek.json --intervals araliklar.csv --since 2026-12-24

Yedekte "Tarttım" ile girilen öğünler (`label_type = weighed`) değerlendirilir: `predicted_g` uygulamanın o fotoğraf
için önerdiği gram (slider'ın başlangıcı), `grams` tartılan gram. Sınıf doğru mu: `class_corrected` (kullanıcı top-1'i
değiştirdiyse true).

%90 aralık yedekte saklanmaz. Prova sırasında slider'ın iki ucu not edildiyse `--intervals` ile verilir: sütunlar
`id,lo,hi` (öğün kimliği yedekte) ya da `sira,lo,hi` (tablodaki sıra, 1'den). Verilirse kapsama da hesaplanır.

Çıktı: Markdown tablo + özet (MAE, ortanca mutlak yüzde hata, kcal hatası) → docs/rapor/09-degerlendirme.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CONTRACTS = Path(__file__).resolve().parents[3] / "contracts"


def class_names() -> dict[int, str]:
    """class_id → Türkçe ad (classes.json sırası + class_names_tr.json)."""
    folders = json.loads((CONTRACTS / "classes.json").read_text(encoding="utf-8"))["classes"]
    tr = json.loads((CONTRACTS / "class_names_tr.json").read_text(encoding="utf-8"))["names"]
    return {i: tr.get(f, f.replace("_", " ").capitalize()) for i, f in enumerate(folders)}


def weighed_meals(export: dict, since: str | None = None) -> list[dict]:
    if export.get("format") != "kalori-ajan-export":
        raise SystemExit("Kalori Ajanı yedeği değil (format alanı)")
    out = [
        m
        for m in export["meals"]
        if m.get("label_type") == "weighed"
        and m.get("predicted_g") is not None
        and (not since or m["timestamp"] >= since)
    ]
    return sorted(out, key=lambda m: m["timestamp"])


def read_intervals(path: Path | None, meals: list[dict]) -> dict[str, tuple[float, float]]:
    if path is None:
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mid = r.get("id") or meals[int(r["sira"]) - 1]["id"]
            out[mid] = (float(r["lo"]), float(r["hi"]))
    return out


def evaluate(meals: list[dict], intervals: dict[str, tuple[float, float]], names: dict[int, str]) -> str:
    if not meals:
        return "Tartılı öğün yok (yedekte `label_type = weighed` ve `predicted_g` dolu öğün bulunamadı)."
    rows = [
        "| # | Yemek | Sınıf doğru | Tahmin g | Tartılan g | Hata g | Hata % | %90 aralık | kcal (kaydedilen) |",
        "|---:|---|---|---:|---:|---:|---:|---|---:|",
    ]
    err, ape, kcal_err, cover = [], [], [], []
    for i, m in enumerate(meals, 1):
        pred, true = float(m["predicted_g"]), float(m["grams"])
        e = pred - true
        err.append(e)
        ape.append(abs(e) / true * 100)
        kcal = float(m["nutrition"]["kcal"])
        kcal_err.append(kcal * e / true)  # aynı yemekte kcal gramla orantılı: tahminle kaydedilseydi fark
        cid = m.get("class_id")
        name = names.get(cid, f"Sınıf {cid}") if cid is not None else m.get("free_text_name", "?")
        ok = "hayır" if m.get("class_corrected") else "evet"
        iv = intervals.get(m["id"])
        if iv:
            cover.append(iv[0] <= true <= iv[1])
        iv_s = f"{iv[0]:.0f}–{iv[1]:.0f} {'✓' if iv[0] <= true <= iv[1] else '✗'}" if iv else "–"
        rows.append(
            f"| {i} | {name} | {ok} | {pred:.0f} | {true:.0f} | {e:+.0f} | {abs(e) / true * 100:.0f} | {iv_s} "
            f"| {kcal:.0f} |"
        )
    err_a, ape_a, kcal_a = np.abs(err), np.array(ape), np.abs(kcal_err)
    summary = [
        "",
        f"- Örnek: **{len(meals)}** tartılı öğün"
        f" ({sum(not m.get('class_corrected') for m in meals)} tanesinde top-1 sınıf doğru).",
        f"- Gram hatası: ortalama mutlak **{err_a.mean():.0f} g**, ortanca mutlak yüzde **{np.median(ape_a):.0f} %**"
        f" (ortalama yüzde {ape_a.mean():.0f} %), sapma (tahmin − gerçek) ortalaması {np.mean(err):+.0f} g.",
        f"- Tahmin edilen gramla kaydedilseydi kcal farkı: ortalama mutlak **{kcal_a.mean():.0f} kcal**/öğün.",
    ]
    if cover:
        summary.append(f"- %90 aralık kapsaması: **{sum(cover)}/{len(cover)}** ({np.mean(cover) * 100:.0f} %).")
    return "\n".join(rows + summary)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path, help="uygulamanın JSON yedeği")
    ap.add_argument("--intervals", type=Path, help="slider uçları: id,lo,hi ya da sira,lo,hi")
    ap.add_argument("--since", help="bu tarihten sonraki öğünler (ISO, ör. 2026-12-24)")
    ap.add_argument("--out", type=Path, help="Markdown'ı ayrıca bu dosyaya yaz")
    a = ap.parse_args(argv)

    meals = weighed_meals(json.loads(a.export.read_text(encoding="utf-8")), a.since)
    text = evaluate(meals, read_intervals(a.intervals, meals), class_names())
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
