"""contracts/examples/m3_update_golden.json içindeki 'expected' alanını doldurur."""

import json

import numpy as np

from kalori.contracts import CONTRACTS_DIR
from kalori.m3_personal.bayes import BayesLinear


def main() -> None:
    p = CONTRACTS_DIR / "examples" / "m3_update_golden.json"
    g = json.loads(p.read_text(encoding="utf-8"))
    m = BayesLinear(np.array(g["prior"]["mean"]), np.diag(g["prior"]["cov_diag"]))
    for o in g["observations"]:
        m.update(np.array(o["x"]), o["log_g"], g["noise_var"])
    g["expected"] = {"mean": m.mean.tolist(), "cov": m.cov.tolist()}
    with p.open("w", encoding="utf-8", newline="\n") as f:  # LF
        f.write(json.dumps(g, indent=2, ensure_ascii=False) + "\n")
    print(g["expected"])


if __name__ == "__main__":
    main()
