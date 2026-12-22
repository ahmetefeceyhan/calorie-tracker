"""k-NN hafızası: kullanıcının aynı sınıftaki geçmiş öğünleri, embedding + alan oranıyla eşleşir."""

from __future__ import annotations

import numpy as np

# Tabak bulunamayan öğünde alan oranı yoktur. Sorguda alan varken komşuda yoksa komşu, alanı bu kadar (log) farklıymış
# gibi uzak sayılır: bilinmeyen alan, tutan alandan iyi görünmesin.
MISSING_AREA_GAP = 0.25
# Alan düzeltmesi bu kadar (log) ile sınırlı: sahte tabak tespitinde log_area_ratio −11'e kadar iniyor ve düzeltmesiz
# komşu tahmini onlarca kat patlıyor (simülasyonda 48 kg). exp(0.7) ≈ 2 kat.
MAX_AREA_SHIFT = 0.7
MAX_PER_CLASS = 20  # sınıf başına bellek üst sınırı: 768 boyutlu satırlar durum JSON'unu şişirir (≈6 KB/satır)
MIN_RECORDS = 3  # sınıfta bellekte (sorgu için kullanılabilir) en az bu kadar kayıt yoksa k-NN devreye girmez (G-011)
EMB_DECIMALS = 5  # normalize embedding bu kadar ondalığa yuvarlanır (durum küçülsün); Dart aynı kuralı uygular


def _round(v: np.ndarray) -> np.ndarray:
    """Deterministik yuvarlama (Dart ile aynı): floor(v·10^d + 0.5) / 10^d. np.round çiftlere yuvarlar, kullanılmaz."""
    scale = 10.0**EMB_DECIMALS
    return np.floor(v * scale + 0.5) / scale


def _unit(emb: np.ndarray) -> np.ndarray | None:
    """Birim vektör; boş, sonlu olmayan ya da sıfır normlu embedding için None."""
    v = np.asarray(emb, dtype=float)
    norm = float(np.linalg.norm(v)) if v.ndim == 1 and v.size else float("nan")
    return v / norm if np.isfinite(norm) and norm > 0 else None


class KnnMemory:
    """Sınıf başına en son `max_per_class` etiketli öğün. `key` (isteğe bağlı) görüntü kimliğidir: simülatörde aynı
    görüntünün tekrarını sorgudan dışlamak içindir, uygulamada kullanılmaz."""

    def __init__(
        self, k: int = 3, w_area: float = 2.0, max_per_class: int = MAX_PER_CLASS, min_records: int = MIN_RECORDS
    ):
        if k < 1 or not 1 <= min_records <= max_per_class:
            raise ValueError(f"k >= 1 ve 1 <= min_records <= max_per_class olmalı: {k}, {min_records}, {max_per_class}")
        self.k, self.w_area, self.max_per_class, self.min_records = k, w_area, max_per_class, min_records
        # (normalize embedding, log alan oranı | None, log gram, anahtar | None)
        self.items: dict[int, list[tuple[np.ndarray, float | None, float, int | None]]] = {}

    def add(self, c: int, emb: np.ndarray, log_area_ratio: float | None, grams: float, key: int | None = None) -> None:
        unit = _unit(emb)
        dim = next((m[0].size for mem in self.items.values() for m in mem), None)
        if unit is None or (dim is not None and unit.size != dim):
            raise ValueError("k-NN: embedding sonlu, sıfırdan farklı ve bellekle aynı boyutta olmalı")
        if not (grams > 0 and np.isfinite(grams)) or (log_area_ratio is not None and not np.isfinite(log_area_ratio)):
            raise ValueError("k-NN: gram pozitif, log alan oranı sonlu olmalı")
        mem = self.items.setdefault(c, [])
        mem.append((_round(unit), log_area_ratio, float(np.log(grams)), key))
        del mem[: max(0, len(mem) - self.max_per_class)]

    def query(
        self, c: int, emb: np.ndarray, log_area_ratio: float | None, exclude_key: int | None = None
    ) -> tuple[float, int] | None:
        """(log-gram tahmini, kullanılan komşu sayısı). Alan farkı log uzayında doğrudan eklenir.

        Alan iki tarafta da biliniyorsa düzeltme uygulanır; değilse komşunun gramı olduğu gibi kullanılır.
        `exclude_key` ile aynı görüntünün eski kayıtları yok sayılır.
        """
        mem = [m for m in self.items.get(c, []) if exclude_key is None or m[3] != exclude_key]
        e = _unit(emb)
        if len(mem) < self.min_records or e is None or mem[0][0].size != e.size:
            return None  # yeterli komşu yok ya da sorgu embedding'i geçersiz/uyuşmuyor
        if log_area_ratio is not None and not np.isfinite(log_area_ratio):
            log_area_ratio = None
        known = log_area_ratio is not None
        raw = [log_area_ratio - m[1] if known and m[1] is not None else 0.0 for m in mem]
        shift = [
            float(np.clip(x, -MAX_AREA_SHIFT, MAX_AREA_SHIFT)) for x in raw
        ]  # düzeltme sınırlı, mesafe ham farktan
        gap = [abs(x) if m[1] is not None else MISSING_AREA_GAP for x, m in zip(raw, mem, strict=True)]
        d = np.array([1 - e @ m[0] + (self.w_area * g if known else 0.0) for g, m in zip(gap, mem, strict=True)])
        idx = np.argsort(d, kind="stable")[: self.k]  # eşitlikte ekleme sırası (Dart ile aynı)
        w = 1.0 / (d[idx] + 1e-3)
        est = np.array([mem[i][2] + shift[i] for i in idx])
        return float(w @ est / w.sum()), len(idx)

    def to_state(self) -> dict:
        """JSON'a uygun: [sınıf, embedding, log_alan | null, log_gram] satırları (anahtar yazılmaz)."""
        return {"items": [[c, m[0].tolist(), m[1], m[2]] for c, mem in sorted(self.items.items()) for m in mem]}

    @classmethod
    def from_state(
        cls,
        state: dict,
        k: int = 3,
        w_area: float = 2.0,
        max_per_class: int = MAX_PER_CLASS,
        min_records: int = MIN_RECORDS,
    ) -> KnnMemory:
        rows = state.get("items") if isinstance(state, dict) else None
        if not isinstance(rows, list):
            raise ValueError("k-NN durumu: 'items' listesi yok")
        memory = cls(k, w_area, max_per_class, min_records)
        dim = None
        for row in rows:
            if not (isinstance(row, list) and len(row) == 4):
                raise ValueError(f"k-NN durumu: bozuk satır {row!r}")
            c, emb, area, log_g = row
            vec = np.asarray(emb, dtype=float) if isinstance(emb, list) else None
            valid = (
                vec is not None
                and vec.ndim == 1
                and vec.size > 0
                and np.isfinite(vec).all()
                and np.linalg.norm(vec) > 0
            )
            dim = dim or (vec.size if valid else None)
            if not valid or vec.size != dim:
                raise ValueError("k-NN durumu: embedding geçersiz")
            numbers_ok = isinstance(log_g, (int, float)) and not isinstance(log_g, bool) and np.isfinite(log_g)
            area_ok = area is None or (
                isinstance(area, (int, float)) and not isinstance(area, bool) and np.isfinite(area)
            )
            if not isinstance(c, int) or isinstance(c, bool) or c < 0 or not numbers_ok or not area_ok:
                raise ValueError("k-NN durumu: sayılar geçersiz")
            memory.items.setdefault(c, []).append(
                (vec, area, float(log_g), None)
            )  # kayıtlı vektör olduğu gibi (yeniden yuvarlama yok)
        for mem in memory.items.values():
            del mem[: max(0, len(mem) - max_per_class)]
        return memory


def combine(post_log_mean: float, post_log_std: float, knn_log: float, n: int, knn_var_per: float = 0.06):
    """Posterior ile k-NN'i ters-varyans ağırlıklı birleştirir."""
    if not post_log_std > 0:
        return post_log_mean  # sıfır belirsizlik: posterior'a tam güven (bölme hatası olmasın)
    v_knn = knn_var_per / max(n, 1) + 0.02
    w = (1 / post_log_std**2) / (1 / post_log_std**2 + 1 / v_knn)
    return w * post_log_mean + (1 - w) * knn_log
