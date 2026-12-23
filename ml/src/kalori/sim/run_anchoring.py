"""Anchoring ablation (#37): 3 önlem x etiketleme davranışındaki anchoring şiddeti α.

    python -m kalori.sim.run_anchoring --users 150 --meals 50      # ≈ 30 dk; ml/runs/anchoring.csv

Kollar (hepsi aynı kullanıcılar, aynı öğün ve etiket rastgeleliğiyle eşleşik; model: gönderilen k-NN'li kişisel model):
  hepsi_acik   (1) %15 sınıf öncülünden başlat, (2) untouched işaretli, (3) weighed işaretli
  hepsi_kapali önlem yok: slider hep model tahmininden, untouched/weighed sıradan slider_moved sanılır
  m1_kapali, m2_kapali, m3_kapali   hepsi açıkken tek önlem kapalı
Ölçü: tahminin GERÇEK grama log-MAE'si (etiket kullanıcının anchoring'li girdisidir; model onunla öğrenir).
Varsayım: sınıf öncülünden başlayan slider'da kullanıcı, model tahmininde olduğu gibi, öncüle α payıyla yaklaşır.
`fark:*` satırları: log-MAE(önlem kapalı) − log-MAE(hepsi_acik); + = hepsi_acik daha iyi (eşleşik, %95 GA).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from kalori.m3_personal.bayes import ClassPrior
from kalori.sim.personal import BUCKETS, Measures, Record, load_assets, run_user, summarize
from kalori.sim.pool import load_pool
from kalori.sim.run_learning_curve import RUNS, _make, paired_gain, write_csv
from kalori.sim.users import Portion, make_users

CLASS_START = 0.15  # m3.yaml: class_prior_start_prob
ARMS = {
    "hepsi_acik": Measures(CLASS_START, True, True),
    "hepsi_kapali": Measures(0.0, False, False),
    "m1_kapali": Measures(0.0, True, True),
    "m2_kapali": Measures(CLASS_START, False, True),
    "m3_kapali": Measures(CLASS_START, True, False),
}
ALPHAS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.8)
METHOD = "personal_knn"


def class_prior_g(priors: Sequence[ClassPrior]) -> Callable[[int, np.ndarray], float]:
    """Sınıf öncülünün gramı (kullanıcı etiketlerinden bağımsız): exp(μ_c + βᵀx)."""
    return lambda c, x: float(np.exp(priors[c].mu + priors[c].beta @ x))


def run_arms(
    alpha: float, users: int, meals: int, seed: int, pool, priors, features, method: str = METHOD
) -> list[dict]:
    """Bir α için tüm kollar. Satır: alpha, arm, labels, meals, mape, log_mae, coverage90, gain_vs_off, ci_lo, ci_hi."""
    class_ids = sorted({p.class_id for p in pool})
    cohort = make_users(users, class_ids, seed=seed, anchoring=alpha)
    prior_g = class_prior_g(priors)
    results: dict[str, list[list[Record]]] = {
        arm: [run_user(_make(method, priors), u, pool, meals, features, measures, prior_g) for u in cohort]
        for arm, measures in ARMS.items()
    }
    off = {r["labels"]: r["log_mae"] for r in summarize([r for u in results["hepsi_kapali"] for r in u], BUCKETS)}
    rows = []
    for arm, per_user in results.items():
        for row in summarize([r for recs in per_user for r in recs], BUCKETS):
            rows.append(
                {"alpha": alpha, "arm": arm, **row, "gain_vs_off": off[row["labels"]] - row["log_mae"]}
                | {"ci_lo": float("nan"), "ci_hi": float("nan")}
            )
    rows += _paired_rows(alpha, results)
    return rows


def _paired_rows(alpha: float, results: dict[str, list[list[Record]]]) -> list[dict]:
    """Kullanıcı başına eşleşik fark ve %95 GA (3+ ve 10+ etiket): hepsi_acik − hepsi_kapali ve tek önlemin katkısı."""
    out = []
    for better, worse, label in (
        ("hepsi_acik", "hepsi_kapali", "tum_onlemler"),
        ("hepsi_acik", "m1_kapali", "onlem1"),
        ("hepsi_acik", "m2_kapali", "onlem2"),
        ("hepsi_acik", "m3_kapali", "onlem3"),
    ):
        for bucket, name in (((3, None), "3+"), ((10, None), "10+")):
            mean, lo, hi = paired_gain(results, better, worse, bucket)
            out.append(
                {"alpha": alpha, "arm": f"fark:{label}", "labels": name, "meals": 0, "mape": float("nan"),
                 "log_mae": mean, "coverage90": float("nan"), "gain_vs_off": mean, "ci_lo": lo, "ci_hi": hi}
            )  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    from kalori.m3_personal.features import build_x

    parser = argparse.ArgumentParser(description="Anchoring ablation (#37)")
    parser.add_argument("--users", type=int, default=150)
    parser.add_argument("--meals", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alphas", type=float, nargs="*", default=list(ALPHAS))
    parser.add_argument("--out", type=Path, default=RUNS / "anchoring.csv")
    args = parser.parse_args(argv)

    priors, pca, refs = load_assets()
    pool = load_pool()

    def features(portion: Portion) -> np.ndarray:
        return build_x(portion.geometry, portion.embedding, pca, refs.log_area, refs.volume)

    rows: list[dict] = []
    for alpha in args.alphas:
        part = run_arms(alpha, args.users, args.meals, args.seed, pool, priors, features)
        rows += part
        print(f"\nα={alpha}  ({args.users} kullanıcı x {args.meals} öğün, {METHOD}, 10+ etiket log-MAE)")
        for r in part:
            if r["labels"] == "10+" and not r["arm"].startswith("fark"):
                print(f"  {r['arm']:<13} {r['log_mae']:.4f}   kazanç(kapalıya göre) {r['gain_vs_off']:+.4f}")
            elif r["arm"].startswith("fark") and r["labels"] == "10+":
                print(f"  {r['arm']:<20} {r['gain_vs_off']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    write_csv(args.out, rows)
    print(f"\nCSV: {args.out}")


if __name__ == "__main__":
    main()
