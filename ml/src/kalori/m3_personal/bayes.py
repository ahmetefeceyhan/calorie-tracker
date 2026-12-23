"""M3 — Kişisel gramaj modeli.

log ĝ = μ_c + β_cᵀx + δ_u + δ_{u,c} + ε

Popülasyon kısmı (μ_c, β_c, σ²_c) offline fit edilir (prior_fit.py) ve sabittir.
Kullanıcı kısmı θ = [δ_u, δ_{u,0..C-1}] sıfır ortalamalı Gauss öncülle başlar ve her slider
etiketiyle KAPALI FORMDA güncellenir (Gauss–Gauss eşlenik). Cold start = genel model.
Dart karşılığı: app/lib/m3_personal/bayes.dart — aynı sayıları üretmeli (golden test).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z90 = 1.6448536269514722
RESID_FLOOR = 0.1  # tabak-içi artığın sınıf varyansına oranı tabanı (dar sınıfta aralık çökmesin)


class BayesLinear:
    """Bilinen gürültü varyanslı Bayesçi lineer regresyon. Bilgi formunda tutulur: Λ = Σ⁻¹, η = Λm."""

    def __init__(self, prior_mean: np.ndarray, prior_cov: np.ndarray):
        self.Lam = np.linalg.inv(prior_cov)
        self.eta = self.Lam @ prior_mean

    def update(self, x: np.ndarray, y: float, noise_var: float) -> None:
        self.Lam += np.outer(x, x) / noise_var
        self.eta += x * y / noise_var

    @property
    def cov(self) -> np.ndarray:
        return np.linalg.inv(self.Lam)

    @property
    def mean(self) -> np.ndarray:
        return np.linalg.solve(self.Lam, self.eta)

    def predict(self, x: np.ndarray) -> tuple[float, float]:
        """Parametre belirsizliğinden gelen (ortalama, varyans); gürültü hariç."""
        return float(x @ self.mean), float(x @ self.cov @ x)

    def to_dict(self) -> dict:
        return {"Lam": self.Lam.tolist(), "eta": self.eta.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> BayesLinear:
        obj = cls.__new__(cls)
        obj.Lam, obj.eta = np.array(d["Lam"]), np.array(d["eta"])
        return obj


@dataclass
class ClassPrior:
    mu: float  # log-gram sabiti
    beta: np.ndarray  # geometri özellik katsayıları
    var: float  # popülasyon artık varyansı (log-gram)


UPDATE_NOISES = ("class", "resid")


class PersonalGramModel:
    def __init__(
        self,
        priors: list[ClassPrior],
        prior_var_user=0.09,
        prior_var_user_class=0.04,
        noise_var=0.04,
        noise_var_weighed=0.005,
        weak_label_var=0.16,
        class_var_base=0.18,
        update_noise: str = "resid",
    ):
        if update_noise not in UPDATE_NOISES:
            raise ValueError(f"update_noise {UPDATE_NOISES} değerlerinden biri olmalı: {update_noise!r}")
        # "resid" (varsayılan, K-081): güncelleme gürültüsü = etiket gürültüsü + tabak-içi artık varyans·küçülme
        # (öncülün kullanıcı payı iki kez sayılmaz; Dart portu ve golden bu).
        # "class": eski davranış, sınıfın tüm varyansı·küçülme; yalnız deneylerde karşılaştırma tabanı.
        self.update_noise = update_noise
        self.priors = priors
        self.C = len(priors)
        # Öncülü geniş sınıfta belirsizliğin fazlası "bu kullanıcının bu sınıftaki sapması" sayılır: bilgi az olduğu
        # için etiketler orayı daha hızlı düzeltir. Dar (veriye dayanan) sınıflarda taban değer kalır.
        per_class = [max(prior_var_user_class, p.var - class_var_base) for p in priors]
        cov = np.diag([prior_var_user, *per_class])
        # Soğuk başlangıçta toplam belirsizlik sınıfın popülasyon varyansı olmalı: kullanıcı öncülünün (δ_u + δ_{u,c})
        # payını düşünce kalan, tahmin aralığına giren tabak-içi artıktır. Aksi halde aynı varyans iki kez sayılır.
        self.resid_var = [
            max(p.var - prior_var_user - pc, RESID_FLOOR * p.var) for p, pc in zip(priors, per_class, strict=True)
        ]
        self.user = BayesLinear(np.zeros(self.C + 1), cov)
        self.noise = {"slider_moved": noise_var, "weighed": noise_var_weighed, "slider_untouched": weak_label_var}
        self.n_labels = np.zeros(self.C, dtype=int)

    def _e(self, c: int) -> np.ndarray:
        e = np.zeros(self.C + 1)
        e[0] = 1.0
        e[1 + c] = 1.0
        return e

    def _pop(self, c: int, x: np.ndarray) -> float:
        p = self.priors[c]
        return p.mu + float(p.beta @ x)

    def posterior(self, c: int, x: np.ndarray) -> dict:
        m_u, v_u = self.user.predict(self._e(c))
        mean = self._pop(c, x) + m_u
        std = float(np.sqrt(self.resid_var[c] + v_u))
        return {
            "schema_version": 1,
            "class_id": c,
            "log_mean": mean,
            "log_std": std,
            "mean_g": float(np.exp(mean)),
            "lo90_g": float(np.exp(mean - Z90 * std)),
            "hi90_g": float(np.exp(mean + Z90 * std)),
            "n_user_labels": int(self.n_labels[c]),
            "knn_mean_g": None,
            "slider_start": "posterior",
        }

    def _shrink(self, c: int) -> float:
        # Popülasyon artığı kullanıcı için tamamen rastgele değil; etiket arttıkça bir kısmı δ'lara geçer.
        # Basit varsayım: kalan oran 1/(1+n/3). YALNIZ update'te kullanılır (öğrenme hızı); tahmin aralığı kullanmaz.
        return 1.0 / (1.0 + self.n_labels[c] / 3.0)

    def update(self, c: int, x: np.ndarray, grams: float, label_type: str = "slider_moved") -> None:
        y = np.log(grams) - self._pop(c, x)
        spread = self.priors[c].var if self.update_noise == "class" else self.resid_var[c]
        self.user.update(self._e(c), y, self.noise[label_type] + spread * self._shrink(c))
        self.n_labels[c] += 1
