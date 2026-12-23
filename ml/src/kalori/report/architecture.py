"""Rapor 03 bileşen diyagramı → docs/rapor/fig/03-mimari.png.

    pip install -e ".[report]"
    python -m kalori.report.architecture

Kaynak: `docs/rapor/03-mimari.md` akışı ve `docs/YAPI.md` bağımlılık kuralı (ekranlar ve ajan yalnız `core/ports.dart`'ı
görür; somut modüller yalnız `bootstrap.dart`'ta bağlanır).
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
OUT = REPO / "docs" / "rapor" / "fig" / "03-mimari.png"

# Okabe–Ito tonları (renk körlüğüne dayanıklı), açık dolgu
UI, CORE, MOD, DATA, OFF = "#cfe3f3", "#f2f2f2", "#d5ecdf", "#f8e4c8", "#ece2f0"


def draw(out: Path = OUT) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12, 7.2), dpi=200)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 72)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", color=MOD, bold=True):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=color, ec="#555", lw=0.9)
        )
        ax.text(
            x + w / 2, y + h / 2 + (1.4 if sub else 0), title, ha="center", va="center", fontsize=9.5,
            weight="bold" if bold else "normal",
        )  # fmt: skip
        if sub:
            ax.text(x + w / 2, y + h / 2 - 1.8, sub, ha="center", va="center", fontsize=7.5, color="#333")

    def arrow(x1, y1, x2, y2, text="", style="-|>", dashed=False, rad=0.0):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, lw=0.9, color="#444",
                linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}",
            )
        )  # fmt: skip
        if text:
            ax.text((x1 + x2) / 2 + 0.8, (y1 + y2) / 2, text, fontsize=7, color="#444", va="center")

    def frame(x, y, w, h, label):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc="none", ec="#999", lw=0.8, ls="--"))
        ax.text(x + 1, y + h - 1.6, label, fontsize=8.5, color="#666", style="italic")

    # --- Cihaz (Flutter) --------------------------------------------------------------------------------------------
    frame(2, 2, 86, 68, "Telefon (Flutter, iOS + Android) — internetsiz")
    box(6, 56, 34, 9, "M7 Ekranlar", "kamera · top-k · slider · günlük · ayarlar", UI)
    box(50, 56, 34, 9, "M5 Ajan", "durum makinesi + FunctionGemma (düşmeli)", UI)
    box(6, 42, 78, 8, "core/ports.dart  ·  core/contracts.dart", "arayüzler + veri tipleri (contracts/*.json)", CORE)
    arrow(23, 56, 23, 50.6)
    arrow(67, 56, 67, 50.6)
    arrow(40, 60.5, 50, 60.5)
    ax.text(45, 62.3, "MealFlow", fontsize=7, color="#444", ha="center")

    mods = [
        ("M1 Tanıma", "SigLIP2 · LiteRT"),
        ("M2 Geometri", "OpenCV · derinlik"),
        ("M3 Kişisel", "Bayes + k-NN"),
        ("M4 Politika", "LinTS bandit"),
        ("M6 Besin", "USDA FDC · CSV"),
    ]
    w, gap, x0 = 14.4, 1.5, 6
    for i, (t, s) in enumerate(mods):
        x = x0 + i * (w + gap)
        box(x, 26, w, 9, t, s)
        arrow(x + w / 2, 35, x + w / 2, 41.4, style="-|>", dashed=True)
    ax.text(
        5, 4.2, "kesik ok: arayüzü uygular · somut sınıflar yalnız bootstrap.dart'ta bağlanır", fontsize=7, color="#444"
    )

    # Model dosyalarını M1/M2 (ve M5) yükler; SQLite'a M3/M4 durumu ve günlük yazılır.
    box(6, 10, 30, 9, "Model dosyaları", "M1 · derinlik · dil modeli", DATA)
    box(40, 10, 44, 9, "SQLite", "öğün günlüğü · M3/M4 durumu · ayarlar", DATA)
    arrow(13.2, 25.4, 13.2, 19.6)
    arrow(29.1, 25.4, 29.1, 19.6)
    ax.text(21, 22.3, "yükler", fontsize=7, color="#444", ha="center")
    arrow(44.7, 25.4, 44.7, 19.6)
    arrow(60.6, 25.4, 60.6, 19.6)
    ax.text(52.6, 22.3, "durum", fontsize=7, color="#444", ha="center")

    # --- Geliştirme (Python) ----------------------------------------------------------------------------------------
    frame(92, 2, 26, 68, "Geliştirme (Python, bir kez)")
    box(94.5, 54, 21, 11, "Eğitim", "M1 fine-tune · M3 öncül\nM4 simülasyon · M5 LoRA", OFF)
    box(94.5, 36, 21, 11, "Dışa aktarma", "LiteRT int8 ·\n.litertlm · JSON asset", OFF)
    box(94.5, 10, 21, 11, "GitHub Releases", "model dosyaları +\nmanifest (SHA-256)", OFF)
    arrow(105, 54, 105, 47.6)
    arrow(105, 36, 105, 21.6)
    # İndirme yolu: Releases'in altından sola, Model dosyalarının altına (SQLite'ın içinden geçmeden)
    ax.plot([105, 105, 21], [9.4, 7.2, 7.2], color="#444", lw=0.9)
    arrow(21, 7.2, 21, 9.4)
    ax.text(62, 8.1, "ilk açılışta indirilir, SHA-256 ile doğrulanır", fontsize=7, color="#444", ha="center")

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(draw())
