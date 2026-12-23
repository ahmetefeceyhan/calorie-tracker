"""contracts/ altındaki JSON şemalarını yükler ve doğrular. Her modül çıktısını buradan geçirin."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import jsonschema

CONTRACTS_DIR = Path(__file__).resolve().parents[3] / "contracts"


@lru_cache
def schema(name: str) -> dict:
    return json.loads((CONTRACTS_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def validate(name: str, obj: dict) -> dict:
    """name: classifier_output | geometry_features | gram_posterior | policy_decision | meal_log | agent_context"""
    jsonschema.validate(obj, schema(name))
    return obj


def tools() -> list[dict]:
    return json.loads((CONTRACTS_DIR / "tools.json").read_text(encoding="utf-8"))["tools"]


def classes() -> list[str]:
    return json.loads((CONTRACTS_DIR / "classes.json").read_text(encoding="utf-8"))["classes"]


def display_names() -> list[str]:
    """`classes()` sırasıyla Türkçe görünen adlar (`class_names_tr.json`); eksikse klasör adı."""
    tr = json.loads((CONTRACTS_DIR / "class_names_tr.json").read_text(encoding="utf-8"))["names"]
    return [tr.get(c, c.replace("_", " ")) for c in classes()]
