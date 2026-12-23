"""M3 bütünü: Bayesçi kişisel model + k-NN hafızası (Dart: app/lib/m3_personal/personal_model.dart).

Posterior ortalaması, Bayesçi tahmin ile k-NN tahmininin ters-varyans ağırlıklı birleşimidir (`knn.combine`); tahmin
aralığı (log_std) Bayesçi posterior'dan gelir. k-NN belleğine yalnız `slider_moved` ve `weighed` etiketleri girer:
`slider_untouched` kullanıcının kendi tahminimizi onayladığı etikettir, belleğe alınırsa tahmin kendi yankısını döner.
"""

from __future__ import annotations

import numpy as np

from kalori.m3_personal.bayes import Z90, ClassPrior, PersonalGramModel
from kalori.m3_personal.features import plate_usable
from kalori.m3_personal.knn import MIN_RECORDS, KnnMemory, combine


def knn_area(geometry) -> float | None:
    """k-NN'in log alan oranı: `build_x` ile aynı tabak kuralı (`plate_usable`); kullanılamıyorsa None."""
    return float(geometry["log_area_ratio"]) if plate_usable(geometry) else None


REMEMBERED = ("slider_moved", "weighed")


class PersonalModel:
    def __init__(
        self,
        priors: list[ClassPrior],
        use_knn: bool = True,
        k: int = 3,
        w_area: float = 2.0,
        min_records: int = MIN_RECORDS,
        **bayes,
    ):
        self.bayes = PersonalGramModel(priors, **bayes)
        self.use_knn, self.k, self.w_area, self.min_records = use_knn, k, w_area, min_records
        self.memory = KnnMemory(k, w_area, min_records=min_records)

    def posterior(
        self, c: int, x: np.ndarray, emb: np.ndarray, log_area_ratio: float | None, exclude_key: int | None = None
    ) -> dict:
        out = self.bayes.posterior(c, x)
        found = self.memory.query(c, emb, log_area_ratio, exclude_key) if self.use_knn else None
        if found is None:
            return out
        knn_log, n = found
        mean = combine(out["log_mean"], out["log_std"], knn_log, n)
        std = out["log_std"]
        return {
            **out,
            "log_mean": mean,
            "mean_g": float(np.exp(mean)),
            "lo90_g": float(np.exp(mean - Z90 * std)),
            "hi90_g": float(np.exp(mean + Z90 * std)),
            "knn_mean_g": float(np.exp(knn_log)),
        }

    def update(
        self,
        c: int,
        x: np.ndarray,
        emb: np.ndarray,
        log_area_ratio: float | None,
        grams: float,
        label_type: str = "slider_moved",
        key: int | None = None,
    ) -> None:
        self.bayes.update(c, x, grams, label_type)
        if label_type in REMEMBERED:
            self.memory.add(c, emb, log_area_ratio, grams, key)

    def to_state(self) -> dict:
        """Dart `toJson` ile aynı alan adları (lam, eta, n_labels) + k-NN belleği."""
        return {
            "lam": self.bayes.user.Lam.tolist(),
            "eta": self.bayes.user.eta.tolist(),
            "n_labels": self.bayes.n_labels.tolist(),
            "memory": self.memory.to_state(),
        }

    @classmethod
    def from_state(cls, priors: list[ClassPrior], state: dict, **kwargs) -> PersonalModel:
        """Doğrular, sonra atar (kısmi durum yazılmaz). Eksik/bozuk alanda ValueError (Dart: sıfırlar)."""
        model = cls(priors, **kwargs)
        size = len(priors) + 1
        try:
            lam, eta = np.array(state["lam"], dtype=float), np.array(state["eta"], dtype=float)
            raw_n = state["n_labels"]
            memory = KnnMemory.from_state(state["memory"], model.k, model.w_area, min_records=model.min_records)
        except (KeyError, TypeError) as err:
            raise ValueError(f"durum alanı eksik ya da bozuk: {err!r}") from err
        if lam.shape != (size, size) or eta.shape != (size,) or not (np.isfinite(lam).all() and np.isfinite(eta).all()):
            raise ValueError("lam/eta boyutu ya da değerleri geçersiz")
        if not np.allclose(lam, lam.T, atol=1e-9) or np.linalg.eigvalsh((lam + lam.T) / 2).min() <= 0:
            raise ValueError("lam simetrik pozitif tanımlı olmalı")
        if not (isinstance(raw_n, list) and len(raw_n) == len(priors)):
            raise ValueError("n_labels uzunluğu sınıf sayısına eşit olmalı")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in raw_n):
            raise ValueError("n_labels negatif olmayan tam sayılar olmalı")
        if any(c >= len(priors) for c in memory.items):
            raise ValueError("k-NN belleğinde bilinmeyen sınıf var")
        model.bayes.user.Lam, model.bayes.user.eta = lam, eta
        model.bayes.n_labels = np.array(raw_n, dtype=int)
        model.memory = memory
        return model
