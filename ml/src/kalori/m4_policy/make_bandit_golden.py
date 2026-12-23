"""Dart portu için golden: app/test/m4_policy/m4_bandit_golden.json.

    python -m kalori.m4_policy.make_bandit_golden

LinTS rastgeleliği dışarıdan verilir: her `select` 6 eylem x 6 boyut = 36 standart normal tüketir (eylem sırası
ACTIONS). Aynı z dizisi ve aynı güncellemelerle Dart aynı eylemi seçmelidir. Her adımda eylem, kaynak ve B/f özetleri
(izleme) saklanır.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kalori.m4_policy.bandit import ACTIONS, LinTS, reward

GOLDEN = Path(__file__).resolve().parents[4] / "app" / "test" / "m4_policy" / "m4_bandit_golden.json"
RULES = {"auto_accept_conf": 0.85, "quick_log_log_std": 0.10, "wide_log_std": 0.35}
V, WARMUP, STEPS = 0.5, 4, 40


def scenario() -> dict:
    rng = np.random.default_rng(11)
    zs = rng.standard_normal((STEPS, len(ACTIONS) * 6))
    bandit = LinTS(v=V, warmup=WARMUP, rules=RULES)
    steps = []
    for i in range(STEPS):
        ctx = {
            "top1_prob": round(float(rng.uniform(0.4, 1.0)), 4),
            "margin12": round(float(rng.uniform(0.0, 0.8)), 4),
            "plate_found": bool(rng.random() < 0.8),
            "posterior_log_std": round(float(rng.uniform(0.05, 0.5)), 4),
            "past_corrections": round(float(rng.uniform(0.0, 0.6)), 4),
        }
        it = iter(zs[i].tolist())
        bandit.normal = lambda it=it: next(it)
        action, source = bandit.select(ctx)
        r = reward(
            taps=int(rng.integers(1, 6)),
            seconds=round(float(rng.uniform(2, 14)), 2),
            log_err=round(float(rng.normal(0, 0.2)), 4),
            class_corrected=bool(rng.random() < 0.2),
        )
        steps.append({"ctx": ctx, "z": zs[i].tolist(), "action": action, "source": source, "reward": r})
        bandit.update(ctx, action, r)
    final = {a: {"B": bandit.B[a].tolist(), "f": bandit.f[a].tolist()} for a in ACTIONS}
    return {"v": V, "warmup": WARMUP, "rules": RULES, "actions": ACTIONS, "steps": steps, "t": bandit.t, "final": final}


def main() -> None:
    with GOLDEN.open("w", encoding="utf-8", newline="\n") as f:  # LF
        f.write(json.dumps(scenario(), ensure_ascii=False, indent=1) + "\n")
    print(f"yazıldı: {GOLDEN}")


if __name__ == "__main__":
    main()
