"""Sanal kullanıcı simülatörü (Rol C, Hafta 2).

FPB'deki aynı yemeğin farklı porsiyon/açı serileri ve Nutrition5k tabakları "kullanıcı" gruplarına bölünür.
Her kullanıcının sabit bir tabak çapı hatası (log uzayında sapma) ve anchoring ağırlığı α vardır:
    girilen = α · gösterilen + (1-α) · gerçek + gürültü     (log-gram uzayında)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class VirtualUser:
    anchoring: float = 0.3  # α ∈ [0,1], taranacak
    noise_std: float = 0.10  # log-gram
    plate_bias: float = 0.0  # gerçek tabak çapı / varsayılan çap → log ölçek hatası
    p_weigh: float = 0.05  # "tarttım" işaretleme olasılığı
    p_untouched: float = 0.2  # slider'a hiç dokunmama olasılığı
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def label(self, shown_g: float, true_g: float) -> tuple[float, str]:
        u = self.rng.random()
        if u < self.p_weigh:
            return true_g, "weighed"
        if u < self.p_weigh + self.p_untouched:
            return shown_g, "slider_untouched"
        lg = self.anchoring * np.log(shown_g) + (1 - self.anchoring) * np.log(true_g)
        return float(np.exp(lg + self.rng.normal(0, self.noise_std))), "slider_moved"
