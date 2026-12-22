"""M4 politika deneyi (#31): aynı kullanıcılar ve öğünler üzerinde dört politika.

    python -m kalori.sim.policy_run --users 200 --meals 50 --anchoring 0.3 --seed 0

Politikalar: always_topk (hep show_topk), never_ask (hiç sorma: auto_accept_top1), rules (kural politikası), bandit
(LinTS; ilk `warmup_meals` öğün kural politikası). Her politika kendi M3 modeliyle çalışır; kullanıcı davranışı ve
sınıflandırıcı çıktıları (kullanıcı, öğün) çiftine bağlıdır, yani karşılaştırma eşleştirilmiştir. Ortam varsayımları
`sim/policy_env.py` başında.

Regret: her öğünde, o anki modelle 6 eylemin ödülü hesaplanır (play saftır); regret = en iyi eylem − seçilen eylem.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from kalori.m3_personal.bayes import PersonalGramModel
from kalori.m4_policy.bandit import ACTIONS, LinTS, rule_policy
from kalori.m4_policy.past_corrections import past_corrections
from kalori.sim.policy_env import Costs, draw_classifier, play
from kalori.sim.run_learning_curve import write_csv
from kalori.sim.users import Portion, VirtualUser, make_users, meal_stream

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "m4.yaml"
POLICIES = ("always_topk", "never_ask", "rules", "bandit")
SEGMENTS = ((0, 10), (10, 30), (30, 50))


class Step(NamedTuple):
    meal: int
    action: str
    source: str
    reward: float
    taps: int
    seconds: float
    log_err: float
    true_err: float
    class_corrected: bool
    past_corrections: float
    regret: float


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class _Fixed:
    """Öğrenmeyen politika: bağlama bakmadan (ya da kuralla) seçer."""

    def __init__(self, decide: Callable[[dict], str], source: str):
        self.decide, self.source = decide, source

    def select(self, ctx: dict) -> tuple[str, str]:
        return self.decide(ctx), self.source

    def update(self, ctx: dict, action: str, r: float) -> None:
        return None


def _policy(name: str, user: VirtualUser, config: dict):
    rules = config["rules"]
    if name == "always_topk":
        return _Fixed(lambda ctx: "show_topk", "fixed")
    if name == "never_ask":
        return _Fixed(lambda ctx: "auto_accept_top1", "fixed")
    if name == "rules":
        return _Fixed(lambda ctx: rule_policy(ctx, **rules), "rules")
    if name == "bandit":
        return LinTS(v=config["v"], warmup=config["warmup_meals"], seed=user.seed, rules=rules)
    raise ValueError(f"bilinmeyen politika: {name}")


def run_policy(
    name: str,
    user: VirtualUser,
    pool: Sequence[Portion],
    meals: int,
    model: PersonalGramModel,
    features: Callable[[Portion], np.ndarray],
    config: dict,
    costs: Costs | None = None,
) -> list[Step]:
    costs, weights, rules = costs or Costs(), config["reward"], config["rules"]
    pc = config["past_corrections"]
    class_ids = sorted({p.class_id for p in pool})
    policy = _policy(name, user, config)
    log: list[dict] = []
    steps = []
    for i, portion in enumerate(meal_stream(user, pool, meals)):
        x = features(portion)
        draw = draw_classifier(user, i, portion.class_id, class_ids)
        guess = model.posterior(draw.top1_class, x)  # ajan top-1 için tahmin eder (yanlış olabilir)
        true_post = model.posterior(portion.class_id, x)
        ctx = {
            "top1_prob": draw.top1_prob,
            "margin12": draw.margin12,
            "plate_found": bool(portion.geometry.get("plate_found")),
            "posterior_log_std": guess["log_std"],
            "past_corrections": past_corrections(log, draw.top1_class, pc["window"], pc["m"], pc["p0"]),
        }
        action, source = policy.select(ctx)

        outcomes = {
            a: play(a, draw, true_post, user, portion.grams, i, ctx["plate_found"], costs, rules) for a in ACTIONS
        }
        chosen = outcomes[action]
        rewards = {a: o.reward(weights) for a, o in outcomes.items()}
        r = chosen.reward(weights)
        steps.append(
            Step(
                i,
                action,
                source,
                r,
                chosen.taps,
                chosen.seconds,
                chosen.log_err,
                chosen.true_err,
                chosen.class_corrected,
                ctx["past_corrections"],
                max(rewards.values()) - r,
            )
        )
        if chosen.label_type is not None:
            model.update(portion.class_id, x, chosen.label_g, chosen.label_type)
        log.append({"top1_class_id": draw.top1_class, "class_corrected": chosen.class_corrected})
        policy.update(ctx, action, r)
    return steps


METRICS = ("reward", "taps", "seconds", "log_err", "true_err", "class_corrected", "regret")


def summarize(
    results: Mapping[str, Sequence[Sequence[Step]]], segments: Sequence[tuple[int, int]] = SEGMENTS
) -> list[dict]:
    """`results[politika]` = kullanıcı başına adım listeleri; öğün aralığı ([başlangıç, bitiş)) başına ortalama."""
    table = []
    for name, users in results.items():
        for low, high in segments:
            part = [s for steps in users for s in steps if low <= s.meal < high]
            if part:
                table.append(
                    {"policy": name, "meals": f"{low + 1}-{high}", "n": len(part)}
                    | {m: float(np.mean([getattr(s, m) for s in part])) for m in METRICS}
                )
    return table


def paired_difference(
    results: Mapping[str, Sequence[Sequence[Step]]], a: str, b: str, segment: tuple[int, int], metric: str = "reward"
) -> tuple[float, float, float]:
    """`a` − `b`: kullanıcı başına ortalama farkların ortalaması ve %95 GA (normal yaklaşım; kullanıcılar bağımsız)."""
    low, high = segment

    def per_user(name: str) -> np.ndarray:
        return np.array(
            [np.mean([getattr(s, metric) for s in steps if low <= s.meal < high]) for steps in results[name]]
        )

    diff = per_user(a) - per_user(b)
    mean = float(diff.mean())
    if len(diff) < 2:
        return mean, float("nan"), float("nan")  # tek kullanıcıyla güven aralığı tanımsız
    half = 1.96 * float(diff.std(ddof=1)) / np.sqrt(len(diff))
    return mean, mean - half, mean + half


def write_table(path: Path, rows: Sequence[dict]) -> None:
    """Özet tablosu CSV (LF); rapor figürleri bunu okur (kalori.report.figures)."""
    write_csv(path, rows)


def _print(table: list[dict]) -> None:
    print(
        f"{'politika':<12} {'öğün':<7} {'ödül':>7} {'dokunuş':>8} {'sn':>6} "
        f"{'gözl.hata':>10} {'gerçek hata':>12} {'sınıf düz.':>11} {'regret':>7}"
    )
    for r in table:
        print(
            f"{r['policy']:<12} {r['meals']:<7} {r['reward']:>7.3f} {r['taps']:>8.2f} {r['seconds']:>6.1f} "
            f"{r['log_err']:>10.3f} {r['true_err']:>12.3f} {r['class_corrected']:>11.2f} {r['regret']:>7.3f}"
        )


def main(argv: list[str] | None = None) -> None:
    from kalori.m3_personal.bayes import PersonalGramModel as Model
    from kalori.m3_personal.features import build_x
    from kalori.sim.personal import load_assets
    from kalori.sim.pool import load_pool

    parser = argparse.ArgumentParser(description="M4 politika deneyi")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--meals", type=int, default=50)
    parser.add_argument("--anchoring", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="özet tablosu CSV (verilmezse yazılmaz; küçük denemeler gerçek sonucu ezmesin)",
    )
    parser.add_argument("--v", type=float, default=None, help="Thompson örnekleme ölçeği (varsayılan: m4.yaml)")
    parser.add_argument("--warmup", type=int, default=None, help="kural ısınması, öğün (varsayılan: m4.yaml)")
    args = parser.parse_args(argv)

    priors, pca, refs = load_assets()
    pool = load_pool()
    config = load_config()
    config = {**config, **{k: v for k, v in (("v", args.v), ("warmup_meals", args.warmup)) if v is not None}}
    class_ids = sorted({p.class_id for p in pool})

    def features(portion: Portion) -> np.ndarray:
        return build_x(portion.geometry, portion.embedding, pca, refs.log_area, refs.volume)

    users = make_users(args.users, class_ids, seed=args.seed, anchoring=args.anchoring)
    results = {
        name: [run_policy(name, u, pool, args.meals, Model(priors), features, config) for u in users]
        for name in POLICIES
    }
    print(f"{args.users} kullanıcı x {args.meals} öğün, {len(class_ids)} sınıf, α={args.anchoring}")
    segments = tuple((a, min(b, args.meals)) for a, b in SEGMENTS if a < args.meals)
    table = summarize(results, segments)
    _print(table)
    if args.out is not None:
        write_table(args.out, table)
        print(f"CSV: {args.out}")
    last = segments[-1]
    print(f"\neşleştirilmiş ödül farkı, öğün {last[0] + 1}-{last[1]} (ortalama [%95 GA]):")
    for a, b in (("bandit", "rules"), ("bandit", "never_ask"), ("bandit", "always_topk"), ("never_ask", "rules")):
        mean, lo, hi = paired_difference(results, a, b, last)
        print(f"  {a} − {b}: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    shares = {}
    for steps in results["bandit"]:
        for s in steps[config["warmup_meals"] :]:
            shares[s.action] = shares.get(s.action, 0) + 1
    total = sum(shares.values()) or 1
    print("\nbandit eylem payları (ısınma sonrası):", {a: round(shares.get(a, 0) / total, 3) for a in ACTIONS})


if __name__ == "__main__":
    main()
