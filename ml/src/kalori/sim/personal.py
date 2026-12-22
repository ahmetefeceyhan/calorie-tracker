"""Kişisel Bayesçi modeli sanal kullanıcılarda çalıştırır (#24).

Her öğünde: model tahmin eder → slider o tahminden başlar → kullanıcı etiketler (anchoring dahil) → model günceller.
Tahmin etiketten ÖNCE kaydedilir; hata gerçek (tartılmış) grama göre ölçülür.

Çalıştırma (veri data/raw altında; havuz için bkz. sim/pool.py):
    python -m kalori.sim.personal --users 200 --meals 50
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.m3_personal.features import build_x
from kalori.m3_personal.prior_fit import ASSETS
from kalori.sim.pool import load_pool
from kalori.sim.users import Portion, VirtualUser, make_users, meal_stream

BUCKETS = (0, 1, 3, 5, 10)  # sınıf başına önceki etiket sayısı


class Record(NamedTuple):
    class_id: int
    n_labels: int  # tahmin anında bu sınıftaki etiket sayısı
    true_g: float
    predicted_g: float
    lo90_g: float
    hi90_g: float


class Refs(NamedTuple):
    """x'in merkezleme değerleri (m3_priors.json)."""

    log_area: float
    volume: tuple[float, float]  # (log_volume_ratio, depth_log_area_ratio)


def load_assets(assets: Path = ASSETS) -> tuple[list[ClassPrior], dict, Refs]:
    """(sınıf öncülleri, PCA, x referansları) — cihazın okuduğu dosyalardan."""
    priors = json.loads((assets / "m3_priors.json").read_text(encoding="utf-8"))
    pca = json.loads((assets / "m3_pca.json").read_text(encoding="utf-8"))
    classes = [ClassPrior(c["mu"], np.array(c["beta"]), c["var"]) for c in priors["classes"]]
    return classes, pca, Refs(priors["log_area_ref"], (priors["log_volume_ref"], priors["depth_log_area_ref"]))


def run_user(
    model: PersonalGramModel,
    user: VirtualUser,
    pool: Sequence[Portion],
    meals: int,
    features: Callable[[Portion], np.ndarray],
) -> list[Record]:
    records = []
    uses_portion = getattr(
        model, "uses_portion", False
    )  # açık bayrak: ad yazım hatası sessizce dışlamasız yola düşmesin
    for i, portion in enumerate(meal_stream(user, pool, meals)):
        x = features(portion)
        # k-NN'li modeller porsiyonun kendisini (embedding, alan, görüntü kimliği) ister
        p = model.posterior_for(portion, x) if uses_portion else model.posterior(portion.class_id, x)
        records.append(
            Record(portion.class_id, p["n_user_labels"], portion.grams, p["mean_g"], p["lo90_g"], p["hi90_g"])
        )
        grams, kind = user.label(p["mean_g"], portion.grams, meal=i)
        if uses_portion:
            model.update_for(portion, x, grams, kind)
        else:
            model.update(portion.class_id, x, grams, kind)
    return records


def summarize(records: Sequence[Record], buckets: Sequence[int] = BUCKETS) -> list[dict]:
    table = []
    for low, high in zip(buckets, [*buckets[1:], None], strict=True):
        part = [r for r in records if r.n_labels >= low and (high is None or r.n_labels < high)]
        if not part:
            continue
        true = np.array([r.true_g for r in part])
        predicted = np.array([r.predicted_g for r in part])
        inside = [r.lo90_g <= r.true_g <= r.hi90_g for r in part]
        label = f"{low}+" if high is None else str(low) if high == low + 1 else f"{low}-{high - 1}"
        table.append(
            {
                "labels": label,
                "meals": len(part),
                "mape": float(np.mean(np.abs(predicted - true) / true)),
                "log_mae": float(np.mean(np.abs(np.log(predicted / true)))),
                "coverage90": float(np.mean(inside)),
            }
        )
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Kişisel model simülasyonu")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--meals", type=int, default=50)
    parser.add_argument("--anchoring", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    priors, pca, refs = load_assets()
    pool = load_pool()
    class_ids = sorted({p.class_id for p in pool})

    def features(portion: Portion) -> np.ndarray:
        return build_x(portion.geometry, portion.embedding, pca, refs.log_area, refs.volume)

    for title, habit_scale in (("alışkanlığı olan kullanıcılar", 1.0), ("kontrol (alışkanlık yok)", 0.0)):
        users = make_users(args.users, class_ids, seed=args.seed, habit_scale=habit_scale, anchoring=args.anchoring)
        records = [r for u in users for r in run_user(PersonalGramModel(priors), u, pool, args.meals, features)]
        print(f"\n{title} — {len(class_ids)} sınıf, α={args.anchoring}")
        print("etiket  öğün   MAPE  log-MAE  %90 aralık kapsaması")
        for row in summarize(records):
            errors = f"{row['mape']:.3f}   {row['log_mae']:.3f}   {row['coverage90']:.2f}"
            print(f"{row['labels']:>6} {row['meals']:>5}  {errors}")


if __name__ == "__main__":
    main()
