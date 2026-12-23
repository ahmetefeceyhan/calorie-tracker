"""Rapor figürleri (06 öğrenme eğrisi, 07 bandit karşılaştırması): ml/runs CSV'lerinden PNG.

    pip install -e ".[report]"        # matplotlib yalnız bu extra'da (CI kurmaz)
    python -m kalori.sim.run_learning_curve --users 200 --meals 50        # → ml/runs/learning_curve.csv
    python -m kalori.sim.policy_run --users 200 --meals 50 --seed 1 --out ml/runs/bandit_policies.csv
    python -m kalori.report.figures                                       # → docs/rapor/fig/*.png

Çizim yalnız CSV'yi okur; deney yeniden koşulmaz. Raporlar figürü `![](fig/06-ogrenme-egrisi.png)` ile bağlar.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RUNS = REPO / "ml" / "runs"
FIGURES = REPO / "docs" / "rapor" / "fig"
BUCKETS = ("0", "1-2", "3-4", "5-9", "10+")
TEXT_COLUMNS = {"group", "method", "labels", "policy", "meals"}

# Okabe–Ito (renk körlüğüne dayanıklı); k-NN'li yöntemler koyu/dolu çizgi, tabanlar kesik.
METHODS = {
    "class_median": ("sınıf medyanı (öğrenmez)", "#7f7f7f", "--"),
    "running_median": ("etiket medyanı", "#E69F00", "--"),
    "running_median_clean": ("etiket medyanı (yalnız gerçek etiket)", "#CC79A7", "--"),
    "personal_class": ("kişisel model (eski gürültü)", "#56B4E9", "-"),
    "personal": ("kişisel model", "#0072B2", "-"),
    "personal_knn_all": ("kişisel model + k-NN (eşiksiz)", "#D55E00", "-"),
    "personal_knn": ("kişisel model + k-NN (≥3 kayıt)", "#009E73", "-"),
}
GROUPS = {"habit": "alışkanlığı olan kullanıcılar", "control": "kontrol (alışkanlık yok)"}
POLICIES = {"always_topk": "hep top-k", "never_ask": "hiç sorma", "rules": "kural", "bandit": "bandit (LinTS)"}


def read_rows(path: Path) -> list[dict]:
    """CSV → satırlar; metin kolonları dize, diğerleri float (`nan` desteklenir)."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        return [{k: (v if k in TEXT_COLUMNS else float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def curve_series(rows: Sequence[dict], group: str, method: str, metric: str) -> tuple[list[str], list[float]]:
    """(etiket aralıkları, değerler) — aralık sırasıyla. Grup/yöntem/kolon yoksa KeyError (boş çizgi çizilmez)."""
    selected = [r for r in rows if r["group"] == group and r["method"] == method]
    if not selected:
        raise KeyError(f"CSV'de grup={group!r}, yöntem={method!r} yok")
    by_label = {r["labels"]: r[metric] for r in selected}  # kolon yoksa KeyError
    if set(by_label) != set(BUCKETS):  # eksik ya da bilinmeyen aralık: eksik noktalı çizgi çizilmez
        raise KeyError(f"{group}/{method}: etiket aralıkları {sorted(by_label)} beklenen {list(BUCKETS)} değil")
    labels = list(BUCKETS)
    return labels, [by_label[b] for b in labels]


@contextmanager
def _closing(plt, fig):
    """Çizim hata verse de figür kapanır (bellek sızmasın)."""
    try:
        yield fig
    finally:
        plt.close(fig)


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as err:  # sessizce atlama: figür üretilemedi demek
        raise ImportError('matplotlib yok: pip install -e ".[report]"') from err
    return plt


def plot_learning_curve(csv_path: Path, out: Path, methods: Sequence[str] = tuple(METHODS)) -> None:
    """2x2: satır = log-MAE / %90 kapsama, sütun = alışkanlıklı / kontrol grubu."""
    plt = _pyplot()
    rows = read_rows(csv_path)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    with _closing(plt, fig):
        for col, group in enumerate(GROUPS):
            for row_i, (metric, ylabel) in enumerate(
                (("log_mae", "log-MAE (düşük iyi)"), ("coverage90", "%90 aralık kapsaması"))
            ):
                ax = axes[row_i][col]
                for method in methods:
                    if metric == "coverage90" and method in ("running_median", "running_median_clean"):
                        continue  # kendi aralığı yok
                    label, color, style = METHODS[method]
                    xs, ys = curve_series(rows, group, method, metric)
                    if all(math.isnan(y) for y in ys):
                        continue
                    ax.plot(xs, ys, style, color=color, marker="o", ms=4, lw=1.8, label=label)
                if metric == "coverage90":
                    ax.axhline(0.90, color="black", lw=0.8, ls=":")
                ax.set_ylabel(ylabel)
                ax.grid(alpha=0.25)
                if row_i == 0:
                    ax.set_title(GROUPS[group])
                else:
                    ax.set_xlabel("sınıf başına önceki etiket sayısı")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)


def _cell(rows: Sequence[dict], policy: str, segment: str, metric: str) -> float:
    found = [r[metric] for r in rows if r["policy"] == policy and r["meals"] == segment]
    if len(found) != 1:
        raise KeyError(f"CSV'de politika={policy!r}, aralık={segment!r} için {len(found)} satır var (1 beklenir)")
    return found[0]


def plot_bandit(csv_path: Path, out: Path) -> None:
    """Politika başına çizgi, öğün aralığı üzerinde: ödül, süre ve GERÇEK gram hatası (ödül gözlenen hatayla verilir).
    Çizgi: sıfırdan başlamayan eksende küçük farklar görünsün."""
    plt = _pyplot()
    rows = read_rows(csv_path)
    segments = list(dict.fromkeys(r["meals"] for r in rows))
    policies = [p for p in POLICIES if any(r["policy"] == p for r in rows)]
    panels = (
        ("reward", "ödül (yüksek iyi)"),
        ("seconds", "öğün başına süre, sn (düşük iyi)"),
        ("true_err", "gerçek |log gram hatası| (düşük iyi)"),
    )
    colors = {"always_topk": "#7f7f7f", "never_ask": "#E69F00", "rules": "#0072B2", "bandit": "#D55E00"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    with _closing(plt, fig):
        for ax, (metric, title) in zip(axes, panels, strict=True):
            for policy in policies:
                values = [_cell(rows, policy, seg, metric) for seg in segments]
                ax.plot(segments, values, "-o", color=colors[policy], lw=1.8, ms=5, label=POLICIES[policy])
            ax.set_xlabel("öğün aralığı")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.25)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(policies), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rapor figürleri (CSV → PNG)")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    jobs = (
        ("learning_curve.csv", "06-ogrenme-egrisi.png", plot_learning_curve),
        ("bandit_policies.csv", "07-bandit-karsilastirma.png", plot_bandit),
    )
    for source, target, plot in jobs:
        plot(args.runs / source, args.out / target)  # eksik CSV FileNotFoundError: önce deneyi koştur
        print(f"→ {args.out / target}")


if __name__ == "__main__":
    main()
