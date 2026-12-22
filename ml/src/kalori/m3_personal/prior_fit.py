"""Genel gramaj öncülü (#16): sınıf başına μ_c, β_c, σ²_c → app/assets/models/{m3_priors,m3_pca}.json.

    log g = μ_c + βᵀx + ε,   ε ~ N(0, σ²_c)

- β yalnızca FPB dışındaki fotoğraflarda da doğrulanmış özellikler için fit edilir (--features). Varsayılan hiçbiri:
  geometri FPB'de porsiyonu ayırt etmiyor, PCA ise FPB içinde hatayı az azaltırken Türk yemeği fotoğraflarında
  tahmini 2-3 kat kaydırıyor. β = 0 → öncül yalnızca sınıfa bağlı; kişiselleştirme kullanıcı etiketlerinden gelir.
- Eşleşen sınıflar (configs/class_map.yaml): μ_c veriden; σ²_c = artık varyansı + yaklaşık eşleme payı
  + az porsiyon payı (aynı porsiyonun farklı açıları bağımsız örnek sayılmaz).
- Eşleşmeyen sınıflar: μ_c configs/portions.yaml'deki porsiyondan; σ²_c = eşleşenlerin medyan varyansının 1,5 katı,
  en az en geniş eşleşen sınıf kadar.
- PCA: cihazdaki M1 modelinin embedding'leri (FPB train + TurkishFoods-25 train).

Çalıştırma (veri data/raw altında; ek paket: ai-edge-litert pyarrow):
    python -m kalori.m3_personal.prior_fit                       # şu anki asset'ler (β = 0)
    python -m kalori.m3_personal.prior_fit --features geometry   # M2 iyileşince: geometriyi aç
    python -m kalori.m3_personal.prior_fit --features volume     # yalnız #35 hacim özellikleri
    python -m kalori.m3_personal.prior_fit --features geometry_volume
    python -m kalori.m3_personal.prior_fit --features all        # geometri + hacim + PCA
M2 kodu, M1 modeli ya da eşleme tablosu değiştiyse ham özellikler kendiliğinden yeniden çıkarılır (~25 dk).
Komut, porsiyon bazlı çapraz doğrulama hatasını seçilen küme ile β = 0 için yan yana yazar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from kalori.m3_personal.class_map import ClassSource, load_class_map
from kalori.m3_personal.datasets import HOLDOUT_SHARE
from kalori.m3_personal.features import FEATURE_NAMES, PCA_DIM, VOLUME_NAMES, build_x, log_area_cm2

REPO = Path(__file__).resolve().parents[4]
ASSETS = REPO / "app" / "assets" / "models"
PORTIONS = REPO / "ml" / "configs" / "portions.yaml"

RIDGE = 1.0
GEOMETRY_NAMES = tuple(FEATURE_NAMES[:3])
FEATURE_SETS = {
    "none": (),
    "geometry": GEOMETRY_NAMES,
    "volume": tuple(VOLUME_NAMES),
    "geometry_volume": (*GEOMETRY_NAMES, *VOLUME_NAMES),
    "all": tuple(FEATURE_NAMES),
}
CV_FOLDS = 5
RESIDUAL_FLOOR = 0.06  # FPB laboratuvar porsiyonları gerçek hayattan daha az çeşitli
APPROX_VAR = 0.04  # eşleşme yaklaşık ise
BETWEEN_PORTION_VAR = 0.09  # az porsiyonla bilinen ortalamanın belirsizliği (n'e bölünür)
UNMATCHED_WIDENING = 1.5  # eşleşmeyen sınıfın varyansı / eşleşenlerin medyan varyansı

LICENSE_NOTE = (
    "Food Portion Benchmark (ISSAI, CC BY-NC 4.0) ve Nutrition5k (Google, CC BY 4.0) verisinden türetildi; "
    "ticari kullanıma kapalı."
)
PCA_LICENSE_NOTE = (
    "Food Portion Benchmark (ISSAI, CC BY-NC 4.0) ve TurkishFoods-25 (Apache-2.0) görüntülerinden türetildi; "
    "ticari kullanıma kapalı."
)


class Sample(NamedTuple):
    source_class: str  # FPB sınıfı ya da N5k malzeme adı
    grams: float
    x: np.ndarray


@dataclass(frozen=True)
class PortionGuess:
    grams: float
    basis: str
    note: str


def load_portions(path: Path = PORTIONS) -> dict[str, PortionGuess]:
    table = yaml.safe_load(path.read_text(encoding="utf-8"))
    portions = {name: PortionGuess(**entry) for name, entry in table.items()}
    for name, p in portions.items():
        if not (p.grams > 0 and p.basis in ("source", "assumption") and p.note):
            raise ValueError(f"{path}: {name} için geçersiz porsiyon: {p}")
    return portions


def fit_pca(embeddings: np.ndarray, dim: int = PCA_DIM) -> dict:
    mean = embeddings.mean(axis=0)
    _, _, vt = np.linalg.svd(embeddings - mean, full_matrices=False)
    # SVD işareti keyfi: en büyük mutlak bileşen pozitif olacak şekilde sabitle
    components = [row * np.sign(row[np.argmax(np.abs(row))]) for row in vt[:dim]]
    return {"mean": mean.tolist(), "components": np.array(components).tolist()}


def pooled_beta(x: np.ndarray, y: np.ndarray, classes: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Her sınıfın kendi ortalaması çıkarıldıktan sonra ridge: sınıflar arası fark β'ya karışmaz."""
    xc, yc = x.astype(float).copy(), y.astype(float).copy()
    for name in np.unique(classes):
        rows = classes == name
        xc[rows] -= xc[rows].mean(axis=0)
        yc[rows] -= yc[rows].mean()
    return np.linalg.solve(xc.T @ xc + ridge * np.eye(x.shape[1]), xc.T @ yc)


def fit_beta(x: np.ndarray, y: np.ndarray, classes: np.ndarray, active: tuple[str, ...] = ()) -> np.ndarray:
    """Yalnızca `active` özellikler için havuzlanmış eğim; kalanı 0."""
    beta = np.zeros(len(FEATURE_NAMES))
    columns = [FEATURE_NAMES.index(name) for name in active]
    if columns:
        beta[columns] = pooled_beta(x[:, columns], y, classes)
    return beta


def cv_rmse(x: np.ndarray, y: np.ndarray, classes: np.ndarray, groups: np.ndarray, active: tuple[str, ...]) -> float:
    """Porsiyon (`groups`) bazlı k kat: aynı porsiyonun açıları hem eğitimde hem testte olamaz. log-gram RMSE."""
    keys = np.random.default_rng(0).permutation(np.unique(groups))
    fold = {key: i % CV_FOLDS for i, key in enumerate(keys)}
    folds = np.array([fold[g] for g in groups])
    errors: list[float] = []
    for k in range(CV_FOLDS):
        train, test = folds != k, folds == k
        beta = fit_beta(x[train], y[train], classes[train], active)
        for name in np.unique(classes[test]):
            seen, held = train & (classes == name), test & (classes == name)
            if seen.any():
                mu = (y[seen] - x[seen] @ beta).mean()
                errors += list((y[held] - mu - x[held] @ beta) ** 2)
    return float(np.sqrt(np.mean(errors)))


def _matched_prior(name: str, source: ClassSource, samples: list[Sample], beta: np.ndarray) -> dict:
    """`log_g`: tipik fotoğraftaki log-gram (verinin geometrik ortalaması)."""
    wanted = {*source.fpb, *source.n5k}
    mine = [s for s in samples if s.source_class in wanted]
    if not mine:
        raise ValueError(f"{name}: eşlendiği sınıflardan hiç örnek yok: {sorted(wanted)}")
    residual = np.array([np.log(s.grams) - s.x @ beta for s in mine])
    portions = len({(s.source_class, s.grams) for s in mine})
    var = max(float(residual.var()), RESIDUAL_FLOOR) + BETWEEN_PORTION_VAR / portions
    var += APPROX_VAR if source.match == "approx" else 0.0
    log_g = float(np.mean([np.log(s.grams) for s in mine]))
    return {"log_g": log_g, "var": var, "origin": "fpb" if source.fpb else "n5k", "n_portions": portions}


def _matched_priors(table: dict[str, ClassSource], samples: list[Sample], beta: np.ndarray) -> dict[str, dict]:
    matched = {n: _matched_prior(n, s, samples, beta) for n, s in table.items() if s.match != "none"}
    fpb = [m["var"] for m in matched.values() if m["origin"] == "fpb"]
    if not fpb:
        return matched
    # N5k: Türk yemeği değil, az tabak ve görüntüsüz → tipik bir FPB sınıfından dar olamaz
    floor = float(np.median(fpb))
    return {n: m | {"var": max(m["var"], floor)} if m["origin"] == "n5k" else m for n, m in matched.items()}


def class_priors(
    table: dict[str, ClassSource],
    samples: list[Sample],
    portions: dict[str, PortionGuess],
    beta: np.ndarray,
    typical: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """`table` sırasıyla (class_id = sıra) öncüller.

    `typical`: Türk sınıfı → o sınıfın tipik fotoğrafının x'i (verilmezse [1, 0, ...]). μ buna göre merkezlenir ki
    PCA sınıftan sınıfa farklı olduğu için β ortalamayı kaydırmasın.
    """
    plain = np.zeros(len(FEATURE_NAMES))
    plain[0] = 1.0
    matched = _matched_priors(table, samples, beta)
    variances = [m["var"] for m in matched.values()]
    wide = max(UNMATCHED_WIDENING * float(np.median(variances)), max(variances))
    priors = []
    for class_id, name in enumerate(table):
        fitted = dict(
            matched.get(name)
            or {"log_g": float(np.log(portions[name].grams)), "var": wide, "origin": "portion", "n_portions": 0}
        )
        log_g = fitted.pop("log_g")
        priors.append(
            {
                "class_id": class_id,
                "name": name,
                "mu": float(log_g - beta @ (typical or {}).get(name, plain)),
                "beta": beta.tolist(),
                "typical_g": float(np.exp(log_g)),
                **fitted,
            }
        )
    return priors


def _version(content: dict) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:12]


def _write(path: Path, content: dict) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:  # LF (Windows'ta CRLF yazılmasın)
        f.write(json.dumps(content, ensure_ascii=False, separators=(",", ":")) + "\n")


def _rounded(values: list, digits: int = 6) -> list:
    return np.round(np.asarray(values, dtype=float), digits).tolist()


def _volume_refs(geometries: list[dict]) -> tuple[float, float]:
    """Hacmi olan (tabak bulunmuş, iki alan da sonlu) satırların ortalaması; hiç yoksa hata (yanlış ref yazılmasın)."""
    pairs = [
        (g["log_volume_ratio"], g["depth_log_area_ratio"])
        for g in geometries
        if g["plate_found"]
        and all(g.get(k) is not None and np.isfinite(g[k]) for k in ("log_volume_ratio", "depth_log_area_ratio"))
    ]
    if not pairs:
        raise ValueError("hacmi olan hiç satır yok: önbellek hacimsiz (volume_features çalışmadı)")
    return float(np.mean([p[0] for p in pairs])), float(np.mean([p[1] for p in pairs]))


def _typical_photos(data, table: dict[str, ClassSource], pca: dict, ref: float) -> dict[str, np.ndarray]:
    """Sınıfın TF-25 fotoğraflarının ortalama PCA'sı; geometri: tabak bulunmuş, ortalama alan."""
    photos = data.pca_embeddings[-len(data.tf25_labels) :]
    typical = {}
    for name in table:
        x = [build_x({"plate_found": False}, e, pca, ref)[3 : 3 + PCA_DIM] for e in photos[data.tf25_labels == name]]
        typical[name] = np.concatenate([[1.0, 0.0, 0.0], np.mean(x, axis=0), np.zeros(len(VOLUME_NAMES))])
    return typical


def build_assets(data, active: tuple[str, ...] = (), out: Path = ASSETS) -> None:
    """`data`: prior_data.TrainingData."""
    pca = fit_pca(data.pca_embeddings)
    pca_body = {"mean": _rounded(pca["mean"]), "components": _rounded(pca["components"])}
    pca_asset = {
        "schema_version": 1,
        "version": _version({"model": data.embedding_model, **pca_body}),
        "attribution": PCA_LICENSE_NOTE,
        "embedding_model": data.embedding_model,
        **pca_body,
    }
    areas = [
        log_area_cm2(r.geometry["log_area_ratio"], r.geometry["plate_diameter_cm"])
        for r in data.fpb
        if r.geometry["plate_found"]
    ]
    ref = float(np.mean(areas))
    volume_refs = _volume_refs([r.geometry for r in data.fpb])
    fpb = [
        Sample(r.source_class, r.grams, build_x(r.geometry, r.embedding, pca_body, ref, volume_refs)) for r in data.fpb
    ]
    has_volume = np.array([s.x[FEATURE_NAMES.index("volume_found")] for s in fpb]) > 0
    print(f"hacim özelliği olan satır: {int(has_volume.sum())} / {len(fpb)}")
    x = np.array([s.x for s in fpb])
    y = np.log([s.grams for s in fpb])
    classes = np.array([s.source_class for s in fpb])
    groups = np.array([f"{s.source_class}:{s.grams:g}" for s in fpb])
    errors = {name: cv_rmse(x, y, classes, groups, chosen) for name, chosen in (("beta=0", ()), ("seçilen", active))}
    print("porsiyon bazlı CV, log-gram RMSE:", ", ".join(f"{k} {v:.3f}" for k, v in errors.items()))
    beta = fit_beta(x, y, classes, active)
    # N5k görüntüsü yok: yalnızca gramaj dağılımı kullanılır (x = 0 → artık = log gram)
    n5k = [Sample(name, grams, np.zeros(len(FEATURE_NAMES))) for name, grams in data.n5k]
    table = load_class_map()
    body = {
        "feature_names": FEATURE_NAMES,
        "active_features": list(active),
        "dish_holdout_share": HOLDOUT_SHARE,
        "log_area_ref": round(ref, 6),
        "log_volume_ref": round(volume_refs[0], 6),
        "depth_log_area_ref": round(volume_refs[1], 6),
        "classes": [
            {
                **c,
                "mu": round(c["mu"], 6),
                "var": round(c["var"], 6),
                "beta": _rounded(c["beta"]),
                "typical_g": round(c["typical_g"], 1),
            }
            for c in class_priors(table, fpb + n5k, load_portions(), beta, _typical_photos(data, table, pca_body, ref))
        ],
    }
    priors_asset = {
        "schema_version": 1,
        "version": _version({"pca": pca_asset["version"], **body}),
        "pca_version": pca_asset["version"],
        "attribution": LICENSE_NOTE,
        **body,
    }
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "m3_pca.json", pca_asset)
    _write(out / "m3_priors.json", priors_asset)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genel gramaj öncülü ve PCA asset'leri")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="none", help="eğimi fit edilecek özellikler")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from kalori.m3_personal.prior_data import load_training_data

    args = parse_args(argv)
    build_assets(load_training_data(load_class_map()), FEATURE_SETS[args.features])
    print(f"→ {ASSETS / 'm3_priors.json'}, {ASSETS / 'm3_pca.json'}")


if __name__ == "__main__":
    main()
