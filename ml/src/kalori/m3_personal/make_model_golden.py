"""Dart portu için golden: app/test/m3_personal/m3_model_golden.json (kendi sentetik öncül + PCA'sıyla).

    python -m kalori.m3_personal.make_model_golden

Senaryo: 3 sınıf, sıfır olmayan β (14 boyut), 12 boyutlu embedding. Her adımda x ve posterior'un tüm alanları saklanır.
Dart testi (test/m3_personal/personal_model_golden_test.dart) aynı adımları oynatıp aynı sayıları üretmelidir.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kalori.m3_personal.bayes import ClassPrior, PersonalGramModel
from kalori.m3_personal.features import FEATURE_NAMES, PCA_DIM, build_x

GOLDEN = Path(__file__).resolve().parents[4] / "app" / "test" / "m3_personal" / "m3_model_golden.json"
EMB_DIM = 12
POSTERIOR_KEYS = ("log_mean", "log_std", "mean_g", "lo90_g", "hi90_g", "n_user_labels")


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
    steps = [
        {"op": "posterior", "class_id": 0, "geometry": plain, "embedding": embeddings[0]},
        {"op": "posterior", "class_id": 1, "geometry": none, "embedding": embeddings[1]},
        {
            "op": "update",
            "class_id": 0,
            "geometry": plain,
            "embedding": embeddings[0],
            "grams": 240.0,
            "label_type": "slider_moved",
        },
        {
            "op": "update",
            "class_id": 0,
            "geometry": volume,
            "embedding": embeddings[1],
            "grams": 260.0,
            "label_type": "weighed",
        },
        {
            "op": "update",
            "class_id": 1,
            "geometry": bowl,
            "embedding": embeddings[2],
            "grams": 90.0,
            "label_type": "slider_untouched",
        },
        {"op": "posterior", "class_id": 0, "geometry": volume, "embedding": embeddings[2]},
        {"op": "posterior", "class_id": 2, "geometry": bowl, "embedding": embeddings[0]},
        {"op": "posterior", "class_id": 1, "geometry": none, "embedding": embeddings[1]},
    ]
    return {"priors": priors, "pca": pca, "steps": steps}


def model_from(priors: dict) -> PersonalGramModel:
    return PersonalGramModel([ClassPrior(c["mu"], np.array(c["beta"]), c["var"]) for c in priors["classes"]])


def replay(golden: dict) -> list[dict]:
    """Adımları Python modeliyle oynatır; her adımın x'ini ve (posterior adımında) posterior alanlarını döndürür."""
    priors, pca = golden["priors"], golden["pca"]
    refs = (priors["log_volume_ref"], priors["depth_log_area_ref"])
    model = model_from(priors)
    out = []
    for step in golden["steps"]:
        x = build_x(step["geometry"], np.array(step["embedding"]), pca, priors["log_area_ref"], refs)
        result = {"x": x.tolist()}
        if step["op"] == "update":
            model.update(step["class_id"], x, step["grams"], step["label_type"])
        else:
            post = model.posterior(step["class_id"], x)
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
