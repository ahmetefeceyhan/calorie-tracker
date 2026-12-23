"""M4 bandit ablation (#38): ödül tanımı, hiperparametreler, bağlam özellikleri ve kural eşikleri.

    python -m kalori.sim.run_bandit_ablation --users 150 --meals 50 --out runs/bandit_ablation.csv

Her kol, ilk deneyle (policy_run) aynı kullanıcılar, öğünler ve sınıflandırıcı çıktılarıyla koşar (eşleşik).
Karşılaştırma ölçütü `true_reward`: ödülle aynı formül ama GERÇEK gram hatasıyla; böylece ödül tanımı değişen kollar
adil karşılaştırılır.
Satır türleri (`row`): ozet (kol x öğün aralığı), fark (kol − bandit, kullanıcı başına eşleşik, %95 GA),
log_std_dagilimi (kural politikasında posterior log_std yüzdelikleri ve eşik payları: M4 eşiklerinin kontrolü).
Aile: temel, odul (G-008), v, warmup, ozellik (bağlam özelliği çıkarma), kural_esik (kural politikası eşikleri).
Not: `bandit_quick_expected` kolunda `reward`, `log_err` ve `regret` sütunları o kolun kendi (değiştirilmiş) ödülüyle
hesaplanır, diğer kollarla karşılaştırılamaz; karşılaştırma yalnız `true_reward` ile. Ödül düzeltmesi doğru sınıfın
posterior log_std'ini kullanır (bağlamdaki değer top-1 tahmininden gelir).
Model: yalnız Bayes bileşeni (k-NN yok); posterior log_std zaten Bayes'ten gelir, politika bağlamı onu kullanır.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.sim.policy_run import (
    CONTEXT_FEATURES,
    SEGMENTS,
    Step,
    load_config,
    paired_difference,
    run_policy,
)
from kalori.sim.run_learning_curve import RUNS, write_csv
from kalori.sim.users import Portion, make_users

BASE = load_config()
# posterior log_std ≈ 0,31-0,42 (sınıf artık varyansı tabanı): 0,10 ve 0,20 eşikleri hiç tetiklenmez; 0,30-0,33 de var
QUICK_GRID = (0.05, 0.10, 0.20, 0.30, 0.33)
WIDE_GRID = (0.35, 0.45, 0.60)
FAMILIES = ("temel", "odul", "v", "warmup", "ozellik", "kural_esik")


def _arm(policy: str, family: str, **config) -> dict:
    return {"policy": policy, "family": family, "config": config}


def _build_arms() -> dict[str, dict]:
    arms = {
        "bandit": _arm("bandit", "temel"),
        "rules": _arm("rules", "temel"),
        "never_ask": _arm("never_ask", "temel"),
        "always_topk": _arm("always_topk", "temel"),
        "bandit_quick_expected": _arm("bandit", "odul", reward_mode="quick_expected"),
        "bandit_v0.25": _arm("bandit", "v", v=0.25),
        "bandit_v1.0": _arm("bandit", "v", v=1.0),
        "bandit_warmup0": _arm("bandit", "warmup", warmup_meals=0),
        "bandit_warmup20": _arm("bandit", "warmup", warmup_meals=20),
    }
    for feature in CONTEXT_FEATURES:
        arms[f"bandit_drop_{feature}"] = _arm("bandit", "ozellik", drop_features=[feature])
    for quick in QUICK_GRID:
        for wide in WIDE_GRID:
            rules = {**BASE["rules"], "quick_log_log_std": quick, "wide_log_std": wide}
            arms[f"rules_q{quick}_w{wide}"] = _arm("rules", "kural_esik", rules=rules)
    return arms


ARMS = _build_arms()
_FIELDS = ("true_reward", "reward", "taps", "seconds", "log_err", "true_err", "class_corrected", "regret")
_EMPTY = {"n": 0, **{f: float("nan") for f in _FIELDS}, "ci_lo": float("nan"), "ci_hi": float("nan")} | {
    k: float("nan") for k in ("p10", "p50", "p90", "share_below_quick", "share_above_wide")
}


def _row(kind: str, arm: str, meals: str, **values) -> dict:
    return {"row": kind, "arm": arm, "family": ARMS[arm]["family"], "meals": meals} | _EMPTY | values


def _config(arm: str) -> dict:
    return {**BASE, **ARMS[arm]["config"]}


def run_ablation(
    arms: Sequence[str],
    users: int,
    meals: int,
    seed: int,
    pool: Sequence[Portion],
    priors: Sequence[ClassPrior],
    features: Callable[[Portion], np.ndarray],
    anchoring: float = 0.3,
) -> list[dict]:
    class_ids = sorted({p.class_id for p in pool})
    cohort = make_users(users, class_ids, seed=seed, anchoring=anchoring)
    results: dict[str, list[list[Step]]] = {
        arm: [
            run_policy(ARMS[arm]["policy"], u, pool, meals, PersonalGramModel(list(priors)), features, _config(arm))
            for u in cohort
        ]
        for arm in arms
    }
    segments = tuple((a, min(b, meals)) for a, b in SEGMENTS if a < meals)
    rows = []
    for arm, per_user in results.items():
        for low, high in segments:
            part = [s for steps in per_user for s in steps if low <= s.meal < high]
            means = {f: float(np.mean([getattr(s, f) for s in part])) for f in _FIELDS}
            rows.append(_row("ozet", arm, f"{low + 1}-{high}", n=len(part), **means))
    if "bandit" in results:
        for arm in results:
            if arm == "bandit":
                continue
            for low, high in segments:
                mean, lo, hi = paired_difference(results, arm, "bandit", (low, high), "true_reward")
                rows.append(_row("fark", arm, f"{low + 1}-{high}", true_reward=mean, ci_lo=lo, ci_hi=hi))
    if "rules" in results:
        rows += _log_std_rows("rules", results["rules"], segments)
    return rows


def _log_std_rows(arm: str, per_user: Sequence[Sequence[Step]], segments: Sequence[tuple[int, int]]) -> list[dict]:
    """M4 eşiklerinin (m4.yaml: rules) kontrolü: posterior log_std dağılımı ve eşiklerin altı/üstü payları."""
    quick, wide = BASE["rules"]["quick_log_log_std"], BASE["rules"]["wide_log_std"]
    rows = []
    for low, high in segments:
        spread = np.array([s.log_std for steps in per_user for s in steps if low <= s.meal < high])
        p10, p50, p90 = (float(v) for v in np.percentile(spread, [10, 50, 90]))
        shares = {
            "share_below_quick": float((spread < quick).mean()),
            "share_above_wide": float((spread > wide).mean()),
        }
        rows.append(
            _row("log_std_dagilimi", arm, f"{low + 1}-{high}", n=len(spread), p10=p10, p50=p50, p90=p90, **shares)
        )
    return rows


def _print(rows: list[dict], last: str) -> None:
    print(f"\n{'kol':<28} {'aile':<11} {'gerçek ödül':>11}   bandit'e göre fark [%95 GA]  (öğün {last})")
    diff = {r["arm"]: r for r in rows if r["row"] == "fark" and r["meals"] == last}
    for r in (r for r in rows if r["row"] == "ozet" and r["meals"] == last):
        d = diff.get(r["arm"])
        tail = f"{d['true_reward']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]" if d else "-"
        print(f"{r['arm']:<28} {r['family']:<11} {r['true_reward']:>11.4f}   {tail}")
    for r in (r for r in rows if r["row"] == "log_std_dagilimi"):
        print(
            f"posterior log_std, öğün {r['meals']}: p10 {r['p10']:.3f} p50 {r['p50']:.3f} p90 {r['p90']:.3f} | "
            f"quick eşiğinin altı {r['share_below_quick']:.2f}, wide eşiğinin üstü {r['share_above_wide']:.2f}"
        )


def main(argv: list[str] | None = None) -> None:
    from kalori.m3_personal.features import build_x
    from kalori.sim.personal import load_assets
    from kalori.sim.pool import load_pool

    parser = argparse.ArgumentParser(description="M4 bandit ablation (#38)")
    parser.add_argument("--users", type=int, default=150)
    parser.add_argument("--meals", type=int, default=50)
    parser.add_argument("--anchoring", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arms", nargs="*", default=list(ARMS))
    parser.add_argument("--out", type=Path, default=RUNS / "bandit_ablation.csv")
    args = parser.parse_args(argv)
    unknown = set(args.arms) - set(ARMS)
    if unknown:
        parser.error(f"bilinmeyen kol: {sorted(unknown)}")

    priors, pca, refs = load_assets()
    pool = load_pool()

    def features(portion: Portion) -> np.ndarray:
        return build_x(portion.geometry, portion.embedding, pca, refs.log_area, refs.volume)

    rows = run_ablation(args.arms, args.users, args.meals, args.seed, pool, priors, features, args.anchoring)
    print(f"{args.users} kullanıcı x {args.meals} öğün, α={args.anchoring}")
    _print(rows, [r for r in rows if r["row"] == "ozet"][-1]["meals"])
    write_csv(args.out, rows)
    print(f"\nCSV: {args.out}")


if __name__ == "__main__":
    main()
