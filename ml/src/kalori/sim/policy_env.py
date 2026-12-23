"""M4 simülasyon ortamı (#31): bir öğünde her politika eyleminin bedeli.

Eylem anlamları `app/lib/m5_agent/state_machine.dart` ile aynıdır:
  show_topk / auto_accept_top1 / ask_plate → SINIF adımı; ardından gramaj adımı kural politikasıyla (`gram_action`).
  quick_log / slider_narrow / slider_wide  → GRAMAJ adımı; top-1 sınıf sorulmadan kabul edilir.

Varsayımlar (hepsi `Costs` ve aşağıdaki sabitlerde; gerçek kullanıcı süreleriyle kalibre EDİLMEDİ):
  - Sınıflandırıcı kalibre: top-1 olasılığı p ise doğru olma olasılığı p; p ~ Beta(6, 1,6) (ortalama ≈ 0,79).
  - Yanlış top-1 sınıfını kullanıcı HER ZAMAN fark edip düzeltir (iyimser: gerçekte fark etmeyebilir; sabit ek
    maliyet, `class_corrected`); gramaj adımı doğru sınıfın posterior'uyla sürer. show_topk bunu ucuza çevirir;
    sınıf ilk 3'te yoksa serbest metin yolu (gözlenen hata 0, M3 öğrenmez).
  - ÖDÜL gözlenen hatayla verilir (|log(kaydedilen/tahmin)|, uygulamadaki `logError` gibi): gerçek gram cihazda
    bilinmez. Gerçek hata (`true_err`) yalnız değerlendirme metriğidir. Sonuç: tahmini kabul eden quick_log ödülde
    "hatasız" görünür.
  - ask_plate yalnız zaman harcar, tabağı "bulunmuş" yapar (β=0 olduğu için geometri doğruluğa katkı vermez).
  - quick_log: tahmin gerçeğe |log| ≤ `quick_tolerance` yakınsa kabul edilir (zayıf etiket), değilse geniş slider.
  - slider aralığı: dar = posterior %90 aralığı, geniş = tahmin/`wide_factor` … tahmin·`wide_factor`; aralık dışı
    cevap kenara kırpılır (tartılmış etiket kırpılmaz).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from kalori.sim.users import VirtualUser

_CLASSIFIER = 3  # users.py: _MEALS=1, _LABELS=2
TOP1_BETA = (6.0, 1.6)
P_IN_TOP3_WHEN_WRONG = 0.8
GRAM_ACTIONS = ("quick_log", "slider_narrow", "slider_wide")


@dataclass(frozen=True)
class Costs:
    topk_taps: int = 1
    topk_seconds: float = 3.0
    topk_wrong_taps: int = 1  # top-1 yanlış ama ilk 3'te: ikinci dokunuş
    topk_wrong_seconds: float = 2.0
    free_text_taps: int = 4  # sınıf ilk 3'te yok
    free_text_seconds: float = 12.0
    wrong_class_taps: int = 3  # sorulmadan kabul edilen yanlış sınıfı sonradan düzeltmek
    wrong_class_seconds: float = 8.0
    plate_taps: int = 2
    plate_seconds: float = 6.0
    quick_taps: int = 1
    quick_seconds: float = 2.0
    reject_taps: int = 3  # quick_log reddedilirse geniş slider
    reject_seconds: float = 6.0
    narrow_taps: int = 2
    narrow_seconds: float = 5.0
    wide_taps: int = 3
    wide_seconds: float = 8.0
    quick_tolerance: float = 0.2
    wide_factor: float = 3.0


class ClassifierDraw(NamedTuple):
    top1_prob: float
    margin12: float
    top1_class: int
    correct: bool
    in_top3: bool


class Outcome(NamedTuple):
    taps: int
    seconds: float
    log_err: float  # GÖZLENEN hata |log(kaydedilen / tahmin)|: cihazda gerçek gram bilinmez, ödül bununla verilir
    true_err: float  # |log(kaydedilen / gerçek)|: yalnız değerlendirme metriği, ödüle girmez
    class_corrected: bool
    served_g: float  # günlüğe yazılan gram
    label_g: float | None  # M3'e verilen etiket; None = M3 bu öğünden öğrenmez (serbest metin yolu)
    label_type: str | None

    def reward(self, weights: dict) -> float:
        return -(
            weights["w_taps"] * self.taps
            + weights["w_seconds"] * self.seconds
            + weights["w_log_err"] * self.log_err
            + weights["w_class_corr"] * self.class_corrected
        )

    def true_reward(self, weights: dict) -> float:
        """Ödülle aynı formül, GERÇEK hatayla: politikaları ödül tanımından bağımsız karşılaştırmak için ölçüt."""
        return self.reward(weights) + weights["w_log_err"] * (self.log_err - self.true_err)


def draw_classifier(user: VirtualUser, meal: int, true_class: int, class_ids: list[int]) -> ClassifierDraw:
    """Eylemden bağımsız: aynı (kullanıcı, öğün) her politikaya aynı sınıflandırıcı çıktısını verir."""
    rng = np.random.default_rng([user.seed, _CLASSIFIER, meal])
    p1 = float(rng.beta(*TOP1_BETA))
    correct = bool(rng.random() < p1)
    p2 = float(rng.uniform(0, min(p1, 1 - p1)))  # ikinci aday birinciden büyük olamaz: margin12 ≥ 0
    in_top3 = correct or bool(rng.random() < P_IN_TOP3_WHEN_WRONG)
    others = [c for c in class_ids if c != true_class]
    if not others:
        raise ValueError("yanlış top-1 üretmek için en az iki sınıf gerekir")
    wrong = int(rng.choice(others))
    return ClassifierDraw(p1, p1 - p2, true_class if correct else wrong, correct, in_top3)


def gram_action(plate_found: bool, log_std: float, rules: dict) -> str:
    """state_machine.dart `gramStep` ile aynı."""
    if not plate_found:
        return "slider_wide"
    if log_std < rules["quick_log_log_std"]:
        return "quick_log"
    return "slider_wide" if log_std > rules["wide_log_std"] else "slider_narrow"


def _gram_step(kind: str, post: dict, user: VirtualUser, true_g: float, meal: int, costs: Costs):
    """(taps, seconds, served_g, label_g, label_type)"""
    pred = post["mean_g"]
    if kind == "quick_log":
        if abs(np.log(pred / true_g)) <= costs.quick_tolerance:
            return costs.quick_taps, costs.quick_seconds, pred, pred, "slider_untouched"
        taps, seconds = costs.quick_taps + costs.reject_taps, costs.quick_seconds + costs.reject_seconds
        kind = "slider_wide"
    else:
        taps, seconds = (
            (costs.narrow_taps, costs.narrow_seconds)
            if kind == "slider_narrow"
            else (
                costs.wide_taps,
                costs.wide_seconds,
            )
        )
    grams, label_type = user.label(pred, true_g, meal=meal)
    if label_type != "weighed":
        low, high = (
            (post["lo90_g"], post["hi90_g"])
            if kind == "slider_narrow"
            else (pred / costs.wide_factor, pred * costs.wide_factor)
        )
        grams = float(np.clip(grams, low, high))
    return taps, seconds, grams, grams, label_type


def play(
    action: str,
    draw: ClassifierDraw,
    post: dict,
    user: VirtualUser,
    true_g: float,
    meal: int,
    plate_found: bool,
    costs: Costs,
    rules: dict,
) -> Outcome:
    """Bir eylemin sonucu. Saf: modeli güncellemez; `post` DOĞRU sınıfın posterior'udur."""
    taps, seconds, corrected = 0, 0.0, not draw.correct
    plate = plate_found
    if action == "show_topk":
        taps, seconds = costs.topk_taps, costs.topk_seconds
        if corrected and draw.in_top3:
            taps, seconds = taps + costs.topk_wrong_taps, seconds + costs.topk_wrong_seconds
        elif corrected:
            taps, seconds = taps + costs.free_text_taps, seconds + costs.free_text_seconds
    elif corrected:
        taps, seconds = costs.wrong_class_taps, costs.wrong_class_seconds
    if action == "ask_plate":
        taps, seconds, plate = taps + costs.plate_taps, seconds + costs.plate_seconds, True
    if action == "show_topk" and corrected and not draw.in_top3:
        # state_machine.dart serbest metin yolu: sınıf yok, M3 tahmini yok → gözlenen hata 0, M3 öğrenmez.
        served, _ = user.label(true_g, true_g, meal=meal)
        return Outcome(taps, seconds, 0.0, abs(float(np.log(served / true_g))), True, served, None, None)
    kind = action if action in GRAM_ACTIONS else gram_action(plate, post["log_std"], rules)
    g_taps, g_seconds, served, label, label_type = _gram_step(kind, post, user, true_g, meal, costs)
    observed = abs(float(np.log(served / post["mean_g"])))
    true_err = abs(float(np.log(served / true_g)))
    return Outcome(taps + g_taps, seconds + g_seconds, observed, true_err, corrected, served, label, label_type)
