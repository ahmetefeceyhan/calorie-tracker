"""Food Portion Benchmark (FPB) yükleyicisi (#8'in FPB kısmı; format: kalori/data/__init__.py).

FPB: 14 083 görüntü, 138 Orta Asya yemeği, laboratuvarda tartılmış bileşen ağırlıkları; üstten + 4 yandan görünüm.
Her görüntünün yanında YOLO etiketi: `class_id cx cy w h grams` (satır başına bir bileşen).
Bölümler: train 9521 / val 2365 / test 2197 — test etiketleri GİZLİ, değerlendirme val'de yapılır.

İndirme (Hugging Face, ~12 GB; yalnızca val: --split val):
    python -m kalori.data.fpb --download --split val           # → data/raw/fpb/ ve özet
    python -m kalori.data.fpb --split val                      # yalnızca özet

Klasör düzenine bağımlı değil: kök altında bölüm adını (train/val/valid/validation/test) içeren yollardaki
görüntüleri bulur, etiketi aynı adlı .txt'den alır (`images/` ↔ `labels/` ya da aynı klasör).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from kalori.data import COLUMNS

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "fpb.yaml"
DEFAULT_ROOT = Path(__file__).resolve().parents[4] / "data" / "raw" / "fpb"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": {"train"}, "val": {"val", "valid", "validation"}, "test": {"test"}}


def class_names() -> list[str]:
    return list(yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["names"])


def download_fpb(root: Path = DEFAULT_ROOT, split: str | None = "val") -> Path:
    """Hugging Face'ten indirir (yalnızca istenen bölüm); zip arşivleri varsa açar."""
    from huggingface_hub import snapshot_download

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    pats = None if split is None else [f"*{a}*" for a in SPLIT_ALIASES[split]] + ["*.yaml", "*.md"]
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(cfg["repo_id"], repo_type="dataset", local_dir=root, allow_patterns=pats)
    for z in root.rglob("*.zip"):
        done = z.with_suffix(".unzipped")
        if not done.exists():
            print(f"açılıyor: {z.name}")
            with zipfile.ZipFile(z) as f:
                f.extractall(z.parent)
            done.touch()
    return root


def _split_of(path: Path, root: Path) -> str | None:
    parts = {p.lower() for p in path.relative_to(root).parts[:-1]}
    for split, aliases in SPLIT_ALIASES.items():
        if parts & aliases:
            return split
    return None


def _label_for(img: Path) -> Path | None:
    same = img.with_suffix(".txt")
    if same.exists():
        return same
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
            return cand if cand.exists() else None
    return None


def load_fpb(root: Path | str = DEFAULT_ROOT, split: str = "val") -> pd.DataFrame:
    """Ortak formatta DataFrame (bileşen başına satır). Etiketsiz görüntüler (ör. test) atlanır."""
    root = Path(root)
    names = class_names()
    rows = []
    for img in sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXT):
        if _split_of(img, root) != split:
            continue
        lab = _label_for(img)
        if lab is None:
            continue
        for line in lab.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) < 6:  # ağırlıksız satır (düz YOLO) → porsiyon için kullanılamaz
                continue
            cid, (cx, cy, w, h, g) = int(v[0]), map(float, v[1:6])
            if g <= 0:
                continue
            rows.append([str(img), img.stem, split, cid, names[cid] if cid < len(names) else str(cid), g, cx, cy, w, h])
    return pd.DataFrame(rows, columns=COLUMNS)


def summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "boş: görüntü/etiket bulunamadı (kök ve bölüm adını kontrol edin)"
    per_img = df.groupby("image_id").size()
    g = df["grams"]
    return (
        f"{df['image_id'].nunique()} görüntü, {len(df)} bileşen ({per_img.mean():.2f}/görüntü, "
        f"tek bileşenli görüntü %{100 * (per_img == 1).mean():.0f}), {df['class_name'].nunique()} sınıf; "
        f"gram medyan {g.median():.0f} (%5–%95: {g.quantile(0.05):.0f}–{g.quantile(0.95):.0f})"
    )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="FPB indir / özetle")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="val", choices=list(SPLIT_ALIASES))
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args(argv)
    if a.download:
        download_fpb(a.root, a.split)
    print(summary(load_fpb(a.root, a.split)))


if __name__ == "__main__":
    main()
