"""TurkishFoods-25 klasör adlarından contracts/classes.json üretir (alfabetik, sabit)."""

import json
import sys
from pathlib import Path

from kalori.contracts import CONTRACTS_DIR


def main(dataset_dir: str) -> None:
    names = sorted(p.name for p in Path(dataset_dir).iterdir() if p.is_dir())
    assert len(names) == 25, f"25 sınıf bekleniyordu, {len(names)} bulundu"
    p = CONTRACTS_DIR / "classes.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    if d["classes"] and d["classes"] != names:
        sys.exit("classes.json zaten dolu ve farklı! Sıra değiştirilemez.")
    d["classes"] = names
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
