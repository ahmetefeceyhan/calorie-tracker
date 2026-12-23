"""Sanal kullanıcı simülatörü (#17).

Her öğün havuzdaki GERÇEK bir porsiyondur (FPB'de tartılmış, bkz. sim/pool.py). Kullanıcıyı ayıran şey:
  - hangi sınıfları yediği (favourites),
  - porsiyon alışkanlığı: log uzayında genel sapma δ_u ve sınıfa özel sapma δ_uc → o sınıfın büyük ya da küçük
    porsiyonlarını daha sık seçer (kişisel modelin öğrenebileceği yapı budur),
  - etiketleme davranışı: anchoring α, slider gürültüsü, tartma ve slider'a dokunmama olasılıkları,
  - tabak çapı hatası (plate_bias): tabağı varsayılandan büyükse aynı yemek karede daha küçük bir oran kaplar.

Bir porsiyonun görüntüleri tükenmeden aynı görüntü yeniden gelmez (yoksa k-NN cevabı kendi geçmişinde bulur).
Aynı GRAM değeri yine de tekrar eder (sınıf başına 3-6 tartılmış porsiyon var): bu havuzun sınırıdır.

Anchoring: girilen = α · gösterilen + (1-α) · gerçek + gürültü   (log-gram uzayında)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

USER_BIAS_STD = 0.30  # δ_u: m3.yaml prior_var_user = 0.09 ile aynı ölçek
CLASS_BIAS_STD = 0.20  # δ_uc: prior_var_user_class = 0.04
FAVOURITES = 5
CHOICE_WIDTH = 0.25  # hedef porsiyona log uzayında ne kadar yakın olan seçilir
_MEALS, _LABELS = 1, 2  # bağımsız rastgele akışlar


class Portion(NamedTuple):
    class_id: int
    grams: float
    geometry: Mapping
    embedding: np.ndarray
    image_id: int | None = None  # havuzdaki satır (aynı görüntünün tekrarını k-NN belleğinden dışlamak için)


@dataclass(frozen=True)
class VirtualUser:
    anchoring: float = 0.3  # α ∈ [0,1], taranacak
    noise_std: float = 0.10  # log-gram
    plate_bias: float = 0.0  # log(gerçek tabak çapı / varsayılan çap)
    p_weigh: float = 0.05  # "tarttım" işaretleme olasılığı
    p_untouched: float = 0.2  # slider'a hiç dokunmama olasılığı
    portion_bias: float = 0.0  # δ_u
    class_bias: Mapping[int, float] = field(default_factory=dict)  # δ_uc
    favourites: tuple[int, ...] = ()
    seed: int = 0

    def __post_init__(self):
        for name in ("anchoring", "p_weigh", "p_untouched"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} 0-1 aralığında olmalı: {getattr(self, name)}")

    def label(self, shown_g: float, true_g: float, meal: int = 0) -> tuple[float, str]:
        """Sonuç yalnız (kullanıcı, `meal`) çiftine bağlıdır: farklı yöntemler aynı davranışla karşılaştırılır."""
        rng = np.random.default_rng([self.seed, _LABELS, meal])
        u = rng.random()
        if u < self.p_weigh:
            return true_g, "weighed"
        if u < self.p_weigh + self.p_untouched:
            return shown_g, "slider_untouched"
        lg = self.anchoring * np.log(shown_g) + (1 - self.anchoring) * np.log(true_g)
        return float(np.exp(lg + rng.normal(0, self.noise_std))), "slider_moved"


def make_users(
    n: int, class_ids: Sequence[int], seed: int = 0, habit_scale: float = 1.0, **behaviour
) -> list[VirtualUser]:
    """`behaviour`: her kullanıcıya aynı verilen alanlar (ör. anchoring=0.6).

    `habit_scale`: porsiyon alışkanlığının büyüklüğü. 0 = kontrol grubu: kişiselleştirmenin değil, havuz ile
    öncül arasındaki farkın kazandırdığını ölçer.
    """
    rng = np.random.default_rng(seed)
    users = []
    for i in range(n):
        picked = rng.choice(class_ids, size=min(FAVOURITES, len(class_ids)), replace=False)
        favourites = tuple(sorted(int(c) for c in picked))
        users.append(
            VirtualUser(
                portion_bias=habit_scale * float(rng.normal(0, USER_BIAS_STD)),
                class_bias={c: habit_scale * float(rng.normal(0, CLASS_BIAS_STD)) for c in favourites},
                favourites=favourites,
                seed=seed * 100_003 + i,
                **behaviour,
            )
        )
    return users


def _on_plate(portion: Portion, plate_bias: float) -> Portion:
    ratio = portion.geometry.get("log_area_ratio")
    if not plate_bias or ratio is None:
        return portion
    return portion._replace(geometry={**portion.geometry, "log_area_ratio": ratio - 2 * plate_bias})


def meal_stream(user: VirtualUser, pool: Sequence[Portion], n: int) -> list[Portion]:
    """Kullanıcının `n` öğünü. Aynı kullanıcı ve havuz aynı diziyi verir (label() çağrılarından bağımsız)."""
    by_class = {c: [p for p in pool if p.class_id == c] for c in user.favourites}
    missing = [c for c, portions in by_class.items() if not portions]
    if not user.favourites or missing:
        raise ValueError(f"havuzda bu sınıflardan porsiyon yok: {missing or 'favori yok'}")
    rng = np.random.default_rng([user.seed, _MEALS])
    unused: dict[tuple[int, float], list[Portion]] = {}
    meals = []
    for _ in range(n):
        class_id = int(rng.choice(user.favourites))
        grams = np.array(sorted({p.grams for p in by_class[class_id]}))
        log_g = np.log(grams)
        # Önce porsiyon (gram) seçilir; kaç açıdan çekildiği olasılığı etkilemez ve alışkanlık zamanla solmaz.
        habit = log_g.mean() + user.portion_bias + user.class_bias.get(class_id, 0.0)
        weight = np.exp(-((log_g - habit) ** 2) / (2 * CHOICE_WIDTH**2)) + 1e-12
        chosen = float(rng.choice(grams, p=weight / weight.sum()))
        images = unused.get((class_id, chosen)) or [p for p in by_class[class_id] if p.grams == chosen]
        picked = int(rng.integers(len(images)))
        unused[class_id, chosen] = images[:picked] + images[picked + 1 :]
        meals.append(_on_plate(images[picked], user.plate_bias))
    return meals
