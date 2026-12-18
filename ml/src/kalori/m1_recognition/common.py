"""M1 ortak parçalar: veri yükleme, ön işleme, model, checkpoint, metrikler.

Veri kaynağı (`--data` ya da configs/m1.yaml → data):
  hf:yunusserhat/TurkishFoods-25   Hugging Face, resmi train / validation / test bölümleri (önerilen)
  path/to/TurkishFoods-25          klasör: train/ val/ test/ ya da doğrudan 25 sınıf klasörü (sabit seed ile bölünür)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

from kalori.contracts import CONTRACTS_DIR

IMG_SIZE = 224
VAL_NAMES = ("validation", "valid", "val", "eval")
APP_CONTRACTS_DIR = CONTRACTS_DIR.parent / "app" / "assets" / "contracts"


# ----------------------------------------------------------------------------- veri
@dataclass
class Split:
    items: list  # dosya yolu ya da _HFItem
    labels: list[int]


class _HFItem:
    """HF veri setindeki bir örneğe tembel referans (görüntü ancak gerektiğinde çözülür)."""

    __slots__ = ("d", "i")

    def __init__(self, d, i):
        self.d, self.i = d, i

    def load(self) -> Image.Image:
        return self.d[self.i]["image"]


def load_image(x) -> Image.Image:
    img = x.load() if isinstance(x, _HFItem) else Image.open(x)
    return ImageOps.exif_transpose(img).convert("RGB")  # telefon fotoğrafları EXIF ile döndürülmüş olabilir


def load_splits(data: str, seed: int = 42, val_frac=0.1, test_frac=0.1) -> tuple[dict[str, Split], list[str], dict]:
    """→ ({'train','val','test'} → Split, sınıf adları, kaynak bilgisi). Sınıf sırası alfabetik ve sabittir."""
    if data.startswith("hf:"):
        from datasets import load_dataset

        repo = data[3:]
        ds = load_dataset(repo)
        names = list(ds["train"].features["label"].names)
        val_key = next(k for k in VAL_NAMES if k in ds)
        out = {}
        for ours, theirs in (("train", "train"), ("val", val_key), ("test", "test")):
            d = ds[theirs]
            out[ours] = Split([_HFItem(d, i) for i in range(len(d))], list(d["label"]))
        return out, names, {"source": data, "revision": _hf_revision(repo), "splits": "resmi (veri setinin kendi)"}

    root = Path(data)
    if all((root / s).is_dir() for s in ("train", "test")):
        names = sorted(p.name for p in (root / "train").iterdir() if p.is_dir())
        out = {}
        for ours in ("train", "val", "test"):
            cands = VAL_NAMES if ours == "val" else (ours,)
            sd = next((root / n for n in cands if (root / n).is_dir()), None)
            if sd is not None:
                out[ours] = Split(*_scan(sd, names))
        return out, names, {"source": str(root), "splits": "klasör"}

    names = sorted(p.name for p in root.iterdir() if p.is_dir())
    items, labels = _scan(root, names)
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    n_te, n_va = int(len(idx) * test_frac), int(len(idx) * val_frac)
    parts = {"test": idx[:n_te], "val": idx[n_te : n_te + n_va], "train": idx[n_te + n_va :]}
    out = {k: Split([items[i] for i in v], [labels[i] for i in v]) for k, v in parts.items()}
    return out, names, {"source": str(root), "splits": f"seed={seed}, val={val_frac}, test={test_frac}"}


def _hf_revision(repo: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo).sha
    except Exception:
        return None


def _scan(d: Path, names: list[str]):
    items, labels = [], []
    for c, n in enumerate(names):
        for p in sorted((d / n).rglob("*")):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                items.append(p)
                labels.append(c)
    return items, labels


def check_classes(names: list[str]) -> None:
    """contracts/classes.json boşsa doldurur (+ app/assets kopyası); doluysa sıranın aynı olduğunu doğrular."""
    p = CONTRACTS_DIR / "classes.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    if not d["classes"]:
        d["classes"] = names
        text = json.dumps(d, indent=2, ensure_ascii=False) + "\n"
        p.write_text(text, encoding="utf-8")
        if APP_CONTRACTS_DIR.is_dir():
            (APP_CONTRACTS_DIR / "classes.json").write_text(text, encoding="utf-8")
        print(f"contracts/classes.json yazıldı ({len(names)} sınıf) — app/assets kopyasıyla birlikte commit et.")
    elif d["classes"] != names:
        raise SystemExit(f"Sınıf sırası contracts/classes.json ile uyuşmuyor!\n  veri: {names}\n  json: {d['classes']}")


def write_split_manifest(path: Path, splits: dict[str, Split], names: list[str], info: dict) -> None:
    """configs/splits/: bölümlerin sınıf başına sayıları — aynı veriyi kullandığımızın kanıtı (commit'lenir)."""
    counts = {
        s: {names[c]: int(n) for c, n in enumerate(np.bincount(sp.labels, minlength=len(names)))}
        for s, sp in splits.items()
    }
    m = {**info, "n": {s: len(sp.labels) for s, sp in splits.items()}, "per_class": counts}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resize224(img: Image.Image) -> Image.Image:
    """Tek resize fonksiyonu (contracts/preprocessing.json v2): tüm görüntü → 224x224, BOX (kutu ortalaması).
    PIL BILINEAR küçültürken antialias yapar, Dart'ınki yapmaz; BOX ↔ Dart `Interpolation.average` tutarlı."""
    return img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BOX)


def preprocess(img: Image.Image) -> torch.Tensor:
    """resize224 → [0,1] → (x-0.5)/0.5 → CHW. (Dışa aktarılan modelde normalizasyon grafın içinde olacak.)"""
    x = torch.from_numpy(np.asarray(resize224(img), dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - 0.5) / 0.5


def train_augment():
    """Fine-tune augmentasyonu (yalnızca eğitimde). Sonrasında preprocess() yine resize224 uygular."""
    from torchvision.transforms import v2 as T

    return T.Compose(
        [
            T.RandomResizedCrop(IMG_SIZE * 2, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.15, 0.02),
        ]
    )


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, split: Split, transform=None):
        self.s, self.t = split, transform

    def __len__(self):
        return len(self.s.labels)

    def __getitem__(self, i):
        img = load_image(self.s.items[i])
        if self.t is not None:
            img = self.t(img)
        return preprocess(img), self.s.labels[i]


# ----------------------------------------------------------------------------- model
def load_backbone(model_name: str):
    """SigLIP2 sabit çözünürlüklü checkpoint'ler (…-patch16-224) Siglip sınıflarıyla yüklenir.
    "random" / "random-tiny": indirme olmadan rastgele ağırlık (test ve hat denemesi)."""
    from transformers import SiglipVisionConfig, SiglipVisionModel

    if model_name == "random":
        return SiglipVisionModel(SiglipVisionConfig())
    if model_name == "random-tiny":
        cfg = SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2)
        return SiglipVisionModel(cfg)
    return SiglipVisionModel.from_pretrained(model_name)


class FoodClassifier(nn.Module):
    """Görüntü kodlayıcı (MAP pooler → embedding, base'de 768-d) + lineer baş."""

    def __init__(self, backbone: nn.Module, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_size, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=x).pooler_output

    def forward(self, x):
        e = self.embed(x)
        return self.head(e), e


class ExportWrapper(nn.Module):
    """Telefona giden graf (contracts/preprocessing.json v2).
    Girdi: NHWC float32 [0,1]. Çıktı: (kalibre olasılıklar [1,C], L2-normalize embedding [1,D]).
    Normalizasyon, temperature ve softmax grafın içinde: Dart tarafında yalnızca resize + /255."""

    def __init__(self, model: FoodClassifier, temperature: float):
        super().__init__()
        self.model = model
        self.register_buffer("inv_t", torch.tensor(1.0 / temperature))

    def forward(self, x_nhwc):
        x = (x_nhwc.permute(0, 3, 1, 2) - 0.5) / 0.5
        logits, e = self.model(x)
        return torch.softmax(logits * self.inv_t, dim=-1), torch.nn.functional.normalize(e, dim=-1)


def nhwc01(item) -> np.ndarray:
    """Uygulamadaki ön işlemenin Python karşılığı: EXIF → resize224 → [0,1] NHWC, batch boyutlu."""
    return (np.asarray(resize224(load_image(item)), np.float32) / 255.0)[None]


def save_ckpt(
    path: Path,
    model: FoodClassifier,
    names: list[str],
    cfg: dict,
    temperature: float = 1.0,
    backbone_trained: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    st = {
        "head": model.head.state_dict(),
        "names": names,
        "cfg": cfg,
        "temperature": temperature,
        "backbone_trained": backbone_trained,
    }
    # Önceden eğitilmiş omurga yeniden indirilerek aynen elde edilir; rastgele (test) omurga edilemez → kaydet.
    if backbone_trained or str(cfg.get("model", "")).startswith("random"):
        st["backbone"] = model.backbone.state_dict()
    torch.save(st, path)


def load_ckpt(path: Path, device="cpu") -> tuple[FoodClassifier, dict]:
    """Omurga checkpoint'te varsa (fine-tune) yalnızca config indirilir, 1,5 GB'lık ağırlıklar indirilmez
    (WSL/Colab'da dönüşüm için önemli). Yoksa (probe) önceden eğitilmiş ağırlıklar yüklenir."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    name = st["cfg"]["model"]
    backbone = None
    if "backbone" in st and not name.startswith("random"):
        try:
            from transformers import SiglipVisionConfig, SiglipVisionModel

            backbone = SiglipVisionModel(SiglipVisionConfig.from_pretrained(name))
        except Exception as e:  # yalnızca config yolu çalışmazsa tam indirme
            print(f"config'ten kurulamadı ({e}); önceden eğitilmiş ağırlıklar indiriliyor")
    if backbone is None:
        backbone = load_backbone(name)
    model = FoodClassifier(backbone, len(st["names"]))
    model.head.load_state_dict(st["head"])
    if "backbone" in st:
        model.backbone.load_state_dict(st["backbone"])
    return model.to(device).eval(), st


# ----------------------------------------------------------------------------- metrikler
def topk_acc(probs: np.ndarray, y: np.ndarray, ks=(1, 3, 5)) -> dict:
    order = np.argsort(-probs, axis=1)
    return {f"top{k}": float(np.mean([y[i] in order[i, :k] for i in range(len(y))])) for k in ks}


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (eşit genişlikte 15 kutu)."""
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
