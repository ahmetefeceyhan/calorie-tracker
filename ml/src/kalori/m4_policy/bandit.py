"""M4 — Soru sorma politikası: lineer Thompson sampling, kural politikası ile ısınma.

Bağlam x = [1, top1_prob, margin12, plate_found, posterior_log_std, past_corrections]
Ödül  r = -(w_taps·taps + w_seconds·sn + w_log_err·|log hata| + w_class_corr·sınıf_düzeltmesi)
Dart karşılığı: app/lib/m4_policy/bandit.dart
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ACTIONS = ["auto_accept_top1", "show_topk", "ask_plate", "slider_narrow", "slider_wide", "quick_log"]


def context_vector(ctx: dict) -> np.ndarray:
    return np.array(
        [
            1.0,
            ctx["top1_prob"],
            ctx["margin12"],
            float(ctx["plate_found"]),
            ctx["posterior_log_std"],
            ctx["past_corrections"],
        ]
    )


def rule_policy(ctx: dict, auto_accept_conf=0.85, quick_log_log_std=0.10, wide_log_std=0.35) -> str:
    if ctx["top1_prob"] < auto_accept_conf:
        return "show_topk"
    if not ctx["plate_found"]:
        return "slider_wide"
    if ctx["posterior_log_std"] < quick_log_log_std:
        return "quick_log"
    return "slider_wide" if ctx["posterior_log_std"] > wide_log_std else "slider_narrow"


def reward(
    taps: int,
    seconds: float,
    log_err: float,
    class_corrected: bool,
    w_taps=0.05,
    w_seconds=0.01,
    w_log_err=1.0,
    w_class_corr=1.0,
) -> float:
    return -(w_taps * taps + w_seconds * seconds + w_log_err * abs(log_err) + w_class_corr * class_corrected)


class LinTS:
    def __init__(
        self,
        d: int = 6,
        actions=ACTIONS,
        v: float = 0.5,
        warmup: int = 10,
        lam: float = 1.0,
        seed=None,
        rules: dict | None = None,
        normal: Callable[[], float] | None = None,
    ):
        self.actions, self.v, self.warmup = list(actions), v, warmup
        self.rules = rules or {}  # ısınmada kullanılan kural eşikleri (m4.yaml: rules)
        self.B = {a: lam * np.eye(d) for a in self.actions}
        self.f = {a: np.zeros(d) for a in self.actions}
        self.t = 0
        self.rng = np.random.default_rng(seed)
        # standart normal kaynağı; testlerde/golden'da dışarıdan verilir (Dart portu aynı değerlerle aynı kararı verir)
        self.normal = normal or (lambda: float(self.rng.standard_normal()))

    def sample_theta(self, action: str, z: np.ndarray | None = None) -> np.ndarray:
        """θ ~ N(B⁻¹f, v²B⁻¹): θ = B⁻¹f + v·chol(B⁻¹)·z. `z` verilmezse `self.normal` ile çekilir."""
        binv = np.linalg.inv(self.B[action])
        binv = (binv + binv.T) / 2
        if z is None:
            z = np.array([self.normal() for _ in range(len(binv))])
        return binv @ self.f[action] + self.v * (np.linalg.cholesky(binv) @ z)

    def select(self, ctx: dict) -> tuple[str, str]:
        """(eylem, kaynak). Isınma süresince kural politikası; güvenli keşif."""
        if self.t < self.warmup:
            return rule_policy(ctx, **self.rules), "rules"
        x = context_vector(ctx)
        best, best_val = None, -np.inf
        for a in self.actions:
            val = x @ self.sample_theta(a)
            if val > best_val:
                best, best_val = a, val
        return best, "bandit"

    def update(self, ctx: dict, action: str, r: float) -> None:
        x = context_vector(ctx)
        self.B[action] += np.outer(x, x)
        self.f[action] += r * x
        self.t += 1
