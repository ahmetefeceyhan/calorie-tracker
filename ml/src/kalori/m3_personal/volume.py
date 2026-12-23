"""#35 hacim özellikleri: FPB görüntüleri için `log_volume_ratio` ve `depth_log_area_ratio`.

Hesap B'nin M2 koduyla yapılır (`m2_geometry.eval_volume.process`: M2 + derinlik + `food_volume_features`); burada
yeniden yazılmış bir şey yok. Alan adları telefonun (geometry.dart) ürettikleriyle aynı:
    log_volume_ratio      = dm_log_vol_rel  (eval_volume'da `dm_vol`)
    depth_log_area_ratio  = dm_log_area_rel (eval_volume'da `dm_area3d`)
Aynı formül, ama iki fark var: burada yemek maskesi etiket kutusuyla kısıtlanır ve odak uzaklığı EXIF'ten gelir;
telefon tüm görüntünün maskesini ve varsayılan 26 mm'yi kullanır. Python tarafı HF modelini (torch), telefon .tflite
(dyn8) kullanır; fark ölçülmeli (docs/rapor/05-m2-geometri.md: derinlik haritasında ~%5 medyan fark).
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path

import pandas as pd

from kalori.m2_geometry import depth_scale, eval_volume
from kalori.m2_geometry.eval_volume import _LazyModel, process

log = logging.getLogger(__name__)
CACHE_ROOT = Path(__file__).resolve().parents[4] / "data" / "raw" / "cache" / "m3_depth"
FIELDS = {"dm_vol": "log_volume_ratio", "dm_area3d": "depth_log_area_ratio"}
_INPUTS = (Path(eval_volume.__file__), Path(depth_scale.__file__), Path(__file__))


def cache_dir(root: Path = CACHE_ROOT, inputs: tuple[Path, ...] = _INPUTS) -> Path:
    """Görüntü başına ara sonuçlar. Dizin adı M2/derinlik kodunun (ve model kimliğinin) hash'idir: biri değişince yeni
    dizin açılır, eski `.npz` yeniden kullanılmaz."""
    digest = hashlib.sha256(depth_scale.MODEL_ID.encode())
    for path in inputs:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return root / digest.hexdigest()[:12]


def volume_features(
    df: pd.DataFrame, found: set[int], model=None, cache: Path | None = None
) -> dict[int, dict[str, float]]:
    """`df`: image, cx, cy, w, h sütunlu satırlar (indeks = satır no); `found`: tabağı bulunan satırlar.

    Yalnız tabağı bulunan satırlar için sonuç döner; derinlik hesaplanamayan ya da değeri sonlu olmayan satır sözlükte
    yoktur (alanlar eksik sayılır). Görüntü başına M2 + derinlik `cache` altına yazılır, yarıda kalan çalıştırma kaldığı
    yerden sürer. Bir görüntüde hata olursa o görüntü atlanır ve sayısı uyarıyla bildirilir. Önbellek istenen satırları
    içermiyorsa (eski kayıt) sessizce eksik bırakmak yerine hata verilir.
    """
    model = model or _LazyModel()
    cache = cache or cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[int, dict[str, float]] = {}
    failed: list[str] = []
    for image, group in df[df.index.isin(found)].groupby("image"):
        comps = [(i, (r.cx, r.cy, r.w, r.h)) for i, r in zip(group.index, group.itertuples(), strict=True)]
        try:
            rows = process(image, comps, model, cache=cache)
        except Exception as error:  # tek bozuk görüntü tüm hesabı kesmesin; sayısı aşağıda bildirilir
            log.warning("hacim hesaplanamadı: %s (%s)", image, error)
            failed.append(image)
            continue
        missing = {i for i, _ in comps} - {row["row"] for row in rows}
        if missing:
            raise ValueError(f"{cache}: {image} için önbellek {sorted(missing)} satırlarını içermiyor; dizini silin")
        for row in rows:
            values = {FIELDS[k]: row.get(k) for k in FIELDS}
            if all(v is not None and math.isfinite(v) for v in values.values()):
                out[row["row"]] = {k: float(v) for k, v in values.items()}
    if failed:
        log.warning("hacim: %d görüntü atlandı", len(failed))
    return out
