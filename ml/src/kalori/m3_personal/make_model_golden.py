"""Dart portu için golden: app/test/m3_personal/m3_model_golden.json (kendi sentetik öncül + PCA'sıyla; k-NN dahil).

    python -m kalori.m3_personal.make_model_golden

Senaryo: 3 sınıf, sıfır olmayan β (14 boyut), 12 boyutlu embedding. Her adımda x ve posterior'un tüm alanları saklanır.
Dart testi (test/m3_personal/personal_model_golden_test.dart) aynı adımları oynatıp aynı sayıları üretmelidir.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kalori.m3_personal.bayes import ClassPrior
from kalori.m3_personal.features import FEATURE_NAMES, PCA_DIM, build_x
from kalori.m3_personal.model import PersonalModel, knn_area

GOLDEN = Path(__file__).resolve().parents[4] / "app" / "test" / "m3_personal" / "m3_model_golden.json"
EMB_DIM = 12
POSTERIOR_KEYS = ("log_mean", "log_std", "mean_g", "lo90_g", "hi90_g", "n_user_labels", "knn_mean_g")


def scenario() -> dict:
    rng = np.random.default_rng(7)
    beta = np.round(rng.normal(0, 0.15, size=(3, len(FEATURE_NAMES))), 4)
    priors = {
        "version": "golden-priors",
        "log_area_ref": 5.5,
        "log_volume_ref": -4.0,
        "depth_log_area_ref": -1.5,
        "classes": [
            {"class_id": i, "name": f"c{i}", "mu": float(mu), "beta": beta[i].tolist(), "var": float(var)}
            for i, (mu, var) in enumerate([(np.log(180), 0.25), (np.log(120), 0.45), (np.log(300), 0.12)])
        ],
    }
    pca = {
        "version": "golden-pca",
        "mean": np.round(rng.normal(0, 0.1, EMB_DIM), 4).tolist(),
        "components": np.round(rng.normal(0, 0.5, (PCA_DIM, EMB_DIM)), 4).tolist(),
    }
    embeddings = np.round(rng.normal(0, 1, (3, EMB_DIM)), 4).tolist()
    plain = {"plate_found": True, "container": "plate", "log_area_ratio": -1.2, "plate_diameter_cm": 26.0}
    bowl = {**plain, "container": "bowl", "log_area_ratio": -0.7, "plate_diameter_cm": 22.0}
    volume = {**plain, "log_volume_ratio": -3.2, "depth_log_area_ratio": -1.1}
    none = {"plate_found": False, "container": "none", "plate_diameter_cm": 26.0}

    def post(cls, geo, emb):
        return {"op": "posterior", "class_id": cls, "geometry": geo, "embedding": emb}

    def upd(cls, geo, emb, grams, kind):
        return {
            "op": "update",
            "class_id": cls,
            "geometry": geo,
            "embedding": emb,
            "grams": grams,
            "label_type": kind,
        }

    near = [round(v + 0.05, 4) for v in embeddings[0]]  # embeddings[0]'a yakın başka bir görüntü
    steps = [
        post(0, plain, embeddings[0]),
        post(1, none, embeddings[1]),
        upd(0, plain, embeddings[0], 240.0, "slider_moved"),
        upd(0, volume, embeddings[1], 260.0, "weighed"),
        upd(1, bowl, embeddings[2], 90.0, "slider_untouched"),  # belleğe girmez
        post(0, volume, embeddings[2]),
        post(2, bowl, embeddings[0]),
        post(1, none, embeddings[1]),  # sınıf 1: bellek boş (untouched girmedi)
        post(0, plain, near),  # komşu: embeddings[0] (240 g) ve embeddings[1] (260 g)
        post(0, none, near),  # tabaksız sorgu: alan düzeltmesi yok
        upd(0, none, embeddings[2], 180.0, "slider_moved"),  # tabaksız komşu (alan None)
        post(0, plain, embeddings[2]),  # tabaklı sorgu, tabaksız komşu: MISSING_AREA_GAP
        upd(0, {**plain, "log_area_ratio": -9.0}, near, 150.0, "weighed"),  # sahte tabak: düzeltme sınırlanır
        post(0, {**plain, "log_area_ratio": -0.2}, near),
        upd(1, plain, embeddings[1], 110.0, "slider_moved"),
        post(1, bowl, embeddings[0]),
    ]
    # Bellek tahliyesi: sınıf 2'ye 22 etiket (sınır 20) → ilk ikisi düşer; sonra düşenin embedding'iyle sorgu.
    many = np.round(rng.normal(0, 1, (22, EMB_DIM)), 4).tolist()
    for i, emb in enumerate(many):
        steps.append(upd(2, {**plain, "log_area_ratio": -1.5 + 0.1 * i}, emb, 100.0 + 10.0 * i, "slider_moved"))
    steps.append(post(2, plain, many[0]))
    steps.append(post(2, plain, many[21]))
    # Eşit mesafe: aynı embedding ve alanla 4 kayıt (k=3 → ekleme sırasına göre ilk üçü: 100, 110, 120).
    tie = np.round(rng.normal(0, 1, EMB_DIM), 4).tolist()
    for g in (100.0, 110.0, 120.0, 130.0):
        steps.append(upd(1, plain, tie, g, "weighed"))
    steps.append(post(1, plain, tie))
    return {"priors": priors, "pca": pca, "steps": steps}


def model_from(priors: dict) -> PersonalModel:
    return PersonalModel([ClassPrior(c["mu"], np.array(c["beta"]), c["var"]) for c in priors["classes"]])


def replay(golden: dict) -> list[dict]:
    """Adımları Python modeliyle oynatır; her adımın x'ini ve (posterior adımında) posterior alanlarını döndürür."""
    priors, pca = golden["priors"], golden["pca"]
    refs = (priors["log_volume_ref"], priors["depth_log_area_ref"])
    model = model_from(priors)
    out = []
    for step in golden["steps"]:
        emb = np.array(step["embedding"])
        x = build_x(step["geometry"], emb, pca, priors["log_area_ref"], refs)
        area = knn_area(step["geometry"])
        result = {"x": x.tolist()}
        if step["op"] == "update":
            model.update(step["class_id"], x, emb, area, step["grams"], step["label_type"])
        else:
            post = model.posterior(step["class_id"], x, emb, area)
            result["posterior"] = {k: post[k] for k in POSTERIOR_KEYS}
        out.append(result)
    return out


def main() -> None:
    golden = scenario()
    golden["expected"] = replay(golden)
    with GOLDEN.open("w", encoding="utf-8", newline="\n") as f:  # LF
        f.write(json.dumps(golden, indent=1) + "\n")
    print(f"→ {GOLDEN}")


if __name__ == "__main__":
    main()
