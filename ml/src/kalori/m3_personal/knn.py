"""k-NN hafızası: kullanıcının aynı sınıftaki geçmiş öğünleri, embedding + alan oranıyla eşleşir."""

from __future__ import annotations

import numpy as np

# Tabak bulunamayan öğünde alan oranı yoktur. Sorguda alan varken komşuda yoksa komşu, alanı bu kadar (log) farklıymış
# gibi uzak sayılır: bilinmeyen alan, tutan alandan iyi görünmesin.
MISSING_AREA_GAP = 0.25


class KnnMemory:
    def __init__(self, k: int = 3, w_area: float = 2.0):
        self.k, self.w_area = k, w_area
        self.items: dict[int, list[tuple[np.ndarray, float | None, float]]] = {}

    def add(self, c: int, emb: np.ndarray, log_area_ratio: float | None, grams: float) -> None:
        self.items.setdefault(c, []).append((emb / np.linalg.norm(emb), log_area_ratio, np.log(grams)))

    def query(self, c: int, emb: np.ndarray, log_area_ratio: float | None) -> tuple[float, int] | None:
        """(log-gram tahmini, kullanılan komşu sayısı). Alan farkı log uzayında doğrudan eklenir.

        Alan iki tarafta da biliniyorsa düzeltme uygulanır; değilse komşunun gramı olduğu gibi kullanılır.
        """
        mem = self.items.get(c)
        if not mem:
            return None
        e = emb / np.linalg.norm(emb)
        known = log_area_ratio is not None
        shift = [log_area_ratio - m[1] if known and m[1] is not None else 0.0 for m in mem]
        gap = [abs(x) if m[1] is not None else MISSING_AREA_GAP for x, m in zip(shift, mem, strict=True)]
        d = np.array([1 - e @ m[0] + (self.w_area * g if known else 0.0) for g, m in zip(gap, mem, strict=True)])
        idx = np.argsort(d)[: self.k]
        w = 1.0 / (d[idx] + 1e-3)
        est = np.array([mem[i][2] + shift[i] for i in idx])
        return float(w @ est / w.sum()), len(idx)


def combine(post_log_mean: float, post_log_std: float, knn_log: float, n: int, knn_var_per: float = 0.06):
    """Posterior ile k-NN'i ters-varyans ağırlıklı birleştirir."""
    v_knn = knn_var_per / max(n, 1) + 0.02
    w = (1 / post_log_std**2) / (1 / post_log_std**2 + 1 / v_knn)
    return w * post_log_mean + (1 - w) * knn_log
