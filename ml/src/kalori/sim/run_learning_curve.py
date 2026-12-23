"""Öğrenme eğrisi (#26): sınıf başına etiket sayısına göre hata — karşılaştırma yöntemleri aynı kullanıcılarda.

    python -m kalori.sim.run_learning_curve --users 200 --meals 50 --anchoring 0.3 --seed 0

Yöntemler (her biri kendi slider/anchoring zinciriyle, aynı kullanıcı ve öğün akışıyla):
  class_median    sınıf medyanı (öncülün sabiti; β=0 olduğu için "genel model" ile aynı), öğrenmez
  running_median  kullanıcının o sınıftaki önceki etiketlerinin medyanı (yoksa sınıf medyanı): saf kişisel taban
  running_median_clean  aynı, ama yalnız slider_moved/weighed etiketleri (slider_untouched kendi tahminimizin yankısı)
  personal        Bayesçi kişisel model (k-NN'siz; güncelleme gürültüsü tabak-içi artık varyans, K-081)
  personal_class  aynı model, eski güncelleme gürültüsü (sınıfın tüm varyansı): karşılaştırma tabanı
  personal_knn    Bayes + k-NN (m3_personal/model.py; sınıfta ≥3 kayıt olunca; aynı görüntü tekrarı dışlanır)
  personal_knn_all  aynı, ama ilk kayıttan itibaren k-NN (eşiksiz; G-011 öncesi davranış)
Çıktı: tablo + ml/runs/ altına CSV (repoya girmez).
Hata her zaman TARTILMIŞ gerçek grama göre; "etiketler" tahmin anında o sınıftaki önceki etiket sayısı.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from kalori.m3_personal.bayes import Z90, ClassPrior, PersonalGramModel
from kalori.m3_personal.model import PersonalModel, knn_area
from kalori.sim.personal import BUCKETS, Record, load_assets, run_user, summarize
from kalori.sim.pool import load_pool
from kalori.sim.users import Portion, make_users

RUNS = Path(__file__).resolve().parents[3] / "runs"
METHODS = (
    "class_median",
    "running_median",
    "running_median_clean",
    "personal",
    "personal_class",
    "personal_knn",
    "personal_knn_all",
)
# Kendi belirsizliğini üretmeyen yöntemlerde %90 kapsama anlamsız (aralık sınıf öncülünden gelir): nan yazılır.
NO_OWN_INTERVAL = ("running_median", "running_median_clean")
BASELINE = "class_median"


class ClassMedian:
    """Her zaman sınıfın öncül medyanı; öğrenmez."""

    def __init__(self, priors: Sequence[ClassPrior]):
        self.priors = list(priors)
        self.n_labels = np.zeros(len(self.priors), dtype=int)

    def posterior(self, c: int, x: np.ndarray) -> dict:
        p = self.priors[c]
        std = float(np.sqrt(p.var))
        return {
            "mean_g": float(np.exp(p.mu)),
            "lo90_g": float(np.exp(p.mu - Z90 * std)),
            "hi90_g": float(np.exp(p.mu + Z90 * std)),
            "n_user_labels": int(self.n_labels[c]),
        }

    def update(self, c: int, x: np.ndarray, grams: float, label_type: str = "slider_moved") -> None:
        self.n_labels[c] += 1


class RunningMedian(ClassMedian):
    """Kullanıcının o sınıfta verdiği önceki etiketlerin medyanı; etiket yoksa sınıf medyanı."""

    def __init__(self, priors: Sequence[ClassPrior]):
        super().__init__(priors)
        self.history: dict[int, list[float]] = defaultdict(list)

    def posterior(self, c: int, x: np.ndarray) -> dict:
        out = super().posterior(c, x)
        if self.history[c]:
            out["mean_g"] = float(np.median(self.history[c]))
        return out

    def update(self, c: int, x: np.ndarray, grams: float, label_type: str = "slider_moved") -> None:
        super().update(c, x, grams, label_type)
        self.history[c].append(float(grams))


class KnnPersonal(PersonalModel):
    """Bayes + k-NN birleşimi, simülatör için: sorguda aynı görüntünün eski etiketi dışlanır (havuzda ~%15 tekrar var;
    gerçek kullanıcı aynı fotoğrafı iki kez kaydetmez, dışlanmazsa k-NN kendi cevabını bulur)."""

    uses_portion = True  # sim.personal.run_user: porsiyonun kendisini (embedding, alan, görüntü kimliği) verir

    @staticmethod
    def _key(portion: Portion) -> int:
        if portion.image_id is None:
            raise ValueError("k-NN deneyi için porsiyonun image_id'si şart (yoksa tekrar dışlaması sessizce kapanır)")
        return portion.image_id

    def posterior_for(self, portion: Portion, x: np.ndarray) -> dict:
        area = knn_area(portion.geometry)
        return self.posterior(portion.class_id, x, portion.embedding, area, exclude_key=self._key(portion))

    def update_for(self, portion: Portion, x: np.ndarray, grams: float, label_type: str) -> None:
        self.update(
            portion.class_id, x, portion.embedding, knn_area(portion.geometry), grams, label_type, self._key(portion)
        )


class RunningMedianClean(RunningMedian):
    """RunningMedian, ama `slider_untouched` etiketlerini (gösterilen tahminin yankısı) geçmişe katmaz."""

    def update(self, c: int, x: np.ndarray, grams: float, label_type: str = "slider_moved") -> None:
        if label_type == "slider_untouched":
            ClassMedian.update(self, c, x, grams, label_type)  # yalnız sayaç (kova eşleştirmesi için)
        else:
            super().update(c, x, grams, label_type)


def _make(name: str, priors: Sequence[ClassPrior]):
    factories: dict[str, Callable[[], object]] = {
        "class_median": lambda: ClassMedian(priors),
        "running_median": lambda: RunningMedian(priors),
        "running_median_clean": lambda: RunningMedianClean(priors),
        "personal": lambda: PersonalGramModel(list(priors)),
        "personal_class": lambda: PersonalGramModel(list(priors), update_noise="class"),
        "personal_knn": lambda: KnnPersonal(list(priors)),
        "personal_knn_all": lambda: KnnPersonal(list(priors), min_records=1),
    }
    if name not in factories:
        raise ValueError(f"bilinmeyen yöntem: {name}")
    return factories[name]()


def run_method(name, priors, user, pool, meals, features) -> list[Record]:
    return run_user(_make(name, priors), user, pool, meals, features)


def _bucket_label(low: int, high: int | None) -> str:
    return f"{low}+" if high is None else str(low) if high == low + 1 else f"{low}-{high - 1}"


def curve_table(results: Mapping[str, Sequence[Sequence[Record]]], buckets: Sequence[int] = BUCKETS) -> list[dict]:
    """Yöntem x etiket aralığı: MAPE, log-MAE, %90 kapsama ve sınıf medyanına göre log-MAE kazancı (+ = daha iyi)."""
    base = {row["labels"]: row["log_mae"] for row in summarize([r for u in results[BASELINE] for r in u], buckets)}
    rows = []
    for name, users in results.items():
        for row in summarize([r for recs in users for r in recs], buckets):
            coverage = float("nan") if name in NO_OWN_INTERVAL else row["coverage90"]
            rows.append(
                {"method": name, **row, "coverage90": coverage, "log_mae_gain": base[row["labels"]] - row["log_mae"]}
            )
    return rows


def _user_log_mae(records: Sequence[Record], low: int, high: int | None) -> float:
    part = [r for r in records if r.n_labels >= low and (high is None or r.n_labels < high)]
    if not part:
        return float("nan")
    return float(np.mean([abs(np.log(r.predicted_g / r.true_g)) for r in part]))


def paired_gain(
    results: Mapping[str, Sequence[Sequence[Record]]], a: str, b: str, bucket: tuple[int, int | None]
) -> tuple[float, float, float]:
    """log-MAE(b) − log-MAE(a): kullanıcı başına farkın ortalaması, %95 GA (+ = a daha iyi); <2 kullanıcıda GA nan."""
    low, high = bucket
    diffs = np.array(
        [
            _user_log_mae(rb, low, high) - _user_log_mae(ra, low, high)
            for ra, rb in zip(results[a], results[b], strict=True)
        ]
    )
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(diffs.mean())
    if len(diffs) < 2:
        return mean, float("nan"), float("nan")
    half = 1.96 * float(diffs.std(ddof=1)) / np.sqrt(len(diffs))
    return mean, mean - half, mean + half


def users_in_bucket(results: Mapping[str, Sequence[Sequence[Record]]], bucket: tuple[int, int | None]) -> int:
    """Kovada en az bir öğünü olan kullanıcı sayısı (paired_gain yalnız bunları kullanır; boş kovadakiler atılır)."""
    low, high = bucket
    first = next(iter(results.values()))
    return sum(1 for recs in first if np.isfinite(_user_log_mae(recs, low, high)))


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        raise ValueError("yazılacak satır yok")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _print(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(f"{'yöntem':<15} {'etiket':>6} {'öğün':>6} {'MAPE':>6} {'log-MAE':>8} {'kazanç':>7} {'%90 kaps.':>9}")
    for r in rows:
        print(
            f"{r['method']:<15} {r['labels']:>6} {r['meals']:>6} {r['mape']:>6.3f} {r['log_mae']:>8.3f} "
            f"{r['log_mae_gain']:>+7.3f} {r['coverage90']:>9.2f}"
        )


def main(argv: list[str] | None = None) -> None:
    from kalori.m3_personal.features import build_x

    parser = argparse.ArgumentParser(description="Öğrenme eğrisi deneyi (#26)")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--meals", type=int, default=50)
    parser.add_argument("--anchoring", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=RUNS / "learning_curve.csv")
    args = parser.parse_args(argv)

    priors, pca, refs = load_assets()
    pool = load_pool()
    class_ids = sorted({p.class_id for p in pool})

    def features(portion: Portion) -> np.ndarray:
        return build_x(portion.geometry, portion.embedding, pca, refs.log_area, refs.volume)

    all_rows = []
    for group, habit_scale in (("habit", 1.0), ("control", 0.0)):
        users = make_users(args.users, class_ids, seed=args.seed, habit_scale=habit_scale, anchoring=args.anchoring)
        results = {m: [run_method(m, priors, u, pool, args.meals, features) for u in users] for m in METHODS}
        rows = curve_table(results)
        all_rows += [{"group": group, **r} for r in rows]
        title = "alışkanlığı olan" if group == "habit" else "kontrol (alışkanlık yok)"
        _print(f"{title} — {args.users} kullanıcı x {args.meals} öğün, α={args.anchoring}", rows)
        n10 = users_in_bucket(results, (10, None))
        print(f"  (10+ etiket kovasında verisi olan kullanıcı: {n10}/{args.users}; GA yalnız bunlarla)")
        for name in METHODS[1:]:
            mean, lo, hi = paired_gain(results, name, BASELINE, (10, None))
            print(f"  {name} − sınıf medyanı, 10+ etiket, log-MAE kazancı: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        for better, worse, bucket, text in (
            ("personal", "personal_class", (3, None), "resid (varsayılan) vs eski gürültü, 3+ etiket"),
            ("personal_knn", "personal_knn_all", (1, 2), "eşikli k-NN vs eşiksiz, 1-2 etiket"),
            ("personal_knn", "personal_knn_all", (10, None), "eşikli k-NN vs eşiksiz, 10+ etiket"),
            ("personal", "running_median_clean", (10, None), "Bayes vs etiket medyanı tabanı, 10+ etiket"),
            ("personal_knn", "running_median_clean", (10, None), "Bayes+k-NN vs etiket medyanı tabanı, 10+ etiket"),
            ("personal_knn", "running_median_clean", (3, None), "Bayes+k-NN vs etiket medyanı tabanı, 3+ etiket"),
        ):
            mean, lo, hi = paired_gain(results, better, worse, bucket)
            print(f"  {better} vs {worse} — {text}: {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] (+ = ilki daha iyi)")
    write_csv(args.out, all_rows)
    print(f"\nCSV: {args.out}")


if __name__ == "__main__":
    main()
