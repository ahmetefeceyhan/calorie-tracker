"""TurkishFoods-25 → FPB / Nutrition5k sınıf eşlemesi (configs/class_map.yaml, #15)."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import yaml

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "class_map.yaml"
MATCHES = ("exact", "approx", "none")
_SOURCES = ("fpb", "n5k")


class ClassSource(NamedTuple):
    fpb: tuple[str, ...]
    n5k: tuple[str, ...]
    match: str


class _UniqueKeyLoader(yaml.SafeLoader):
    """PyYAML yinelenen anahtarda sessizce sonuncuyu tutar; burada hata."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = [self.construct_object(key, deep=True) for key, _ in node.value]
        repeated = sorted({str(key) for key in keys if keys.count(key) > 1})
        if repeated:
            raise ValueError(f"yinelenen anahtar: {', '.join(repeated)} ({node.start_mark})")
        return super().construct_mapping(node, deep=deep)


def _parse(name: str, entry: dict) -> ClassSource:
    if not isinstance(entry, dict):
        raise ValueError(f"{name}: girdi bir eşleme olmalı: {entry!r}")
    unknown = set(entry) - {*_SOURCES, "match"}
    if unknown or any(not isinstance(entry.get(key, []), list) for key in _SOURCES):
        raise ValueError(f"{name}: beklenen alanlar fpb/n5k (liste) ve match: {entry}")
    source = ClassSource(tuple(entry.get("fpb", ())), tuple(entry.get("n5k", ())), entry.get("match"))
    if source.match not in MATCHES or (source.match == "none") != (not source.fpb and not source.n5k):
        raise ValueError(f"{name}: match değeri kaynaklarla uyuşmuyor: {entry}")
    return source


def load_class_map(path: Path = CONFIG) -> dict[str, ClassSource]:
    """TF-25 sınıf adı → kaynak sınıflar; dosyadaki sırayla."""
    table = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if not isinstance(table, dict):
        raise ValueError(f"{path}: sınıf → kaynak eşlemesi bekleniyor")
    return {name: _parse(name, entry) for name, entry in table.items()}
