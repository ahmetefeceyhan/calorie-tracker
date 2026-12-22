"""#36 çoklu kap: FPB'de etiketli yemek bileşenlerinin ne kadarı ayrı bir kaba düşüyor?

    python -m kalori.m2_geometry.eval_multi --split val
    python -m kalori.m2_geometry.eval_multi --split val --limit 300

Bir bileşen "kapsanır": kutusunun merkezi seçilen bir kabın içinde ve kutu alanı kabın 0,1–1,5 katı. Karşılaştırma:
- tek: bugünkü akış, yalnız en iyi tabak
- çoklu: select_plates (uygulamanın göreceği)
- tümü: tüm adaylar (üst sınır; uygulamada kullanılamaz, çok sayıda yanlış kap)
"Boş kap": içine hiçbir bileşen düşmeyen seçilmiş kap (yanlış alarm ya da etiketsiz nesne).
Tabak adayları runs/m2_multi/cands.jsonl'e yazılır; tekrar çalıştırmada yalnız sayım yapılır.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from ..data.fpb import DEFAULT_ROOT, load_fpb
from .features import Ellipse, _inside, find_plate, select_plates

OUT = Path("runs/m2_multi")


def _to_json(e: Ellipse) -> list[float]:
    return [e.cx, e.cy, e.a, e.b, e.angle, e.score, e._w, e._h]


def _from_json(v: list[float]) -> Ellipse:
    cx, cy, a, b, ang, score, w, h = v
    return Ellipse(cx, cy, a, b, ang, score=score, _w=w, _h=h)


def candidates(paths: list[str], cache: Path) -> dict[str, tuple[int, int, list[Ellipse]]]:
    done: dict[str, tuple[int, int, list[Ellipse]]] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["image"]] = (r["H"], r["W"], [_from_json(v) for v in r["cands"]])
    todo = [p for p in paths if p not in done]
    t0 = time.perf_counter()
    with cache.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo):
            img = cv2.imread(p)
            H, W = img.shape[:2]
            cs = find_plate(img, return_all=True)
            done[p] = (H, W, cs)
            f.write(json.dumps({"image": p, "H": H, "W": W, "cands": [_to_json(e) for e in cs]}) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(todo)}  {time.perf_counter() - t0:.0f} s", flush=True)
    return done


def score(d, cands, select) -> dict:
    cov = tot = multi_cov = multi_tot = n_plates = empty = 0
    img_multi_ok = img_multi = 0
    for path, g in d.groupby("image"):
        H, W, cs = cands[path]
        sel = select(cs)
        n_plates += len(sel)
        used: set[int] = set()
        hits_img = set()
        for r in g.itertuples():
            x, y, ba = r.cx * W, r.cy * H, r.w * r.h * W * H
            hit = [i for i, e in enumerate(sel) if _inside(e, x, y) and 0.1 * e.area <= ba <= 1.5 * e.area]
            tot += 1
            cov += bool(hit)
            used |= set(hit[:1])
            hits_img |= set(hit[:1])
            if len(g) > 1:
                multi_tot += 1
                multi_cov += bool(hit)
        empty += len(sel) - len(used)
        if len(g) > 1:
            img_multi += 1
            img_multi_ok += len(hits_img) >= 2  # en az iki bileşen iki ayrı kapta
    return {
        "kapsanan": cov / tot,
        "kapsanan_coklu_gorselde": multi_cov / max(multi_tot, 1),
        "iki_ayri_kap_bulunan_coklu_gorsel": img_multi_ok / max(img_multi, 1),
        "kap_sayisi": n_plates,
        "bos_kap": empty,
        "n_bilesen": tot,
        "n_coklu_gorsel": img_multi,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=0, help="ilk N görüntü (0: hepsi)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)

    d = load_fpb(a.root, a.split)
    paths = sorted(d["image"].unique())
    if a.limit:
        paths = paths[: a.limit]
        d = d[d["image"].isin(paths)]
    a.out.mkdir(parents=True, exist_ok=True)
    cands = candidates(paths, a.out / "cands.jsonl")

    res = {
        "tek": score(d, cands, lambda c: c[:1]),
        "çoklu": score(d, cands, select_plates),
        "tümü (üst sınır)": score(d, cands, lambda c: c),
    }
    lines = [
        f"FPB {a.split}: {len(paths)} görüntü, {len(d)} bileşen, {res['tek']['n_coklu_gorsel']} çok bileşenli görüntü",
        "",
        "| seçim | bileşen kapsanan | çok bileşenli görüntüde kapsanan | ≥2 ayrı kap bulunan çoklu görüntü "
        "| kap | boş kap |",
        "|---|---|---|---|---|---|",
    ]
    for k, r in res.items():
        lines.append(
            f"| {k} | {r['kapsanan']:.3f} | {r['kapsanan_coklu_gorselde']:.3f} | "
            f"{r['iki_ayri_kap_bulunan_coklu_gorsel']:.3f} | {r['kap_sayisi']} | {r['bos_kap']} |"
        )
    text = "\n".join(lines)
    print(text)
    (a.out / "results.md").write_text(text + "\n", encoding="utf-8")
    (a.out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
