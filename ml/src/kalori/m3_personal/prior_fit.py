"""Genel gramaj öncülü: FPB + Nutrition5k'dan μ_c, β_c, σ²_c fit'i (Rol C, Hafta 2).

TODO:
  1. FPB/N5k sınıflarını TurkishFoods-25'e eşleyen tabloyu yaz: configs/class_map.yaml
     (ör. "pilav" → FPB'deki pilav/rice sınıfları). Eşleşmeyenlere kap türüne göre genel öncül.
  2. Her görüntü için M2 özelliklerini çıkar (kalori.m2_geometry.features).
  3. Sınıf başına ridge regresyon (log-gram ~ özellikler), az örnekli sınıflar için havuzlanmış β.
  4. Sonucu app/assets/models/m3_priors.json olarak yaz (Dart bunu okur).
"""


def main() -> None:
    raise NotImplementedError("Hafta 2 — Rol C")


if __name__ == "__main__":
    main()
