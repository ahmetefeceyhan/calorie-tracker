import 'dart:math' as math;

import '../core/contracts.dart';

/// Python: ml/src/kalori/m3_personal/features.py — `build_x`'in birebir portu. Tanım: docs/ARAYUZLER.md.
///
/// x = [plate_found, plate_found ? log(A) − ref : 0, container == bowl, embedding_pca[0..7],
///      volume_found, volume_found ? log_volume_ratio − ref_v : 0, volume_found ? depth_log_area_ratio − ref_d : 0]
const pcaDim = 8;
const featureCount = 3 + pcaDim + 3;

/// x'in merkezleme değerleri (`m3_priors.json`).
class M3Refs {
  final double logArea, logVolume, depthLogArea;
  const M3Refs({required this.logArea, required this.logVolume, required this.depthLogArea});
}

/// `m3_pca.json`: pca[i] = components[i] · (embedding − mean).
class Pca {
  final List<double> mean;
  final List<List<double>> components;
  const Pca(this.mean, this.components);

  List<double> project(List<double> embedding) {
    if (embedding.length != mean.length) {
      throw ArgumentError('embedding ${embedding.length} boyutlu, PCA ${mean.length} bekliyor');
    }
    return [
      for (final row in components.take(pcaDim))
        () {
          var s = 0.0;
          for (var i = 0; i < mean.length; i++) {
            s += row[i] * (embedding[i] - mean[i]);
          }
          return s;
        }(),
    ];
  }
}

/// log(A) = log_area_ratio + 2·log(plate_diameter_cm) + log(π/4)  (A = yemek alanı, cm²)
double logAreaCm2(double logAreaRatio, double plateDiameterCm) =>
    logAreaRatio + 2 * math.log(plateDiameterCm) + math.log(math.pi / 4);

bool _usable(double? v) => v != null && v.isFinite;

List<double> buildX(GeometryFeatures geo, List<double> embedding, Pca pca, M3Refs refs) {
  // Tabak bulundu ama alan oranı ya da çap yoksa/sonlu değilse tabak bulunmamış sayılır (NaN x'e girmesin).
  final found = geo.plateFound && _usable(geo.logAreaRatio) && geo.plateDiameterCm.isFinite && geo.plateDiameterCm > 0;
  final area = found ? logAreaCm2(geo.logAreaRatio!, geo.plateDiameterCm) - refs.logArea : 0.0;
  final bowl = found && geo.container == ContainerType.bowl ? 1.0 : 0.0;
  final volume = found && _usable(geo.logVolumeRatio) && _usable(geo.depthLogAreaRatio);
  final x = [
    found ? 1.0 : 0.0,
    area,
    bowl,
    ...pca.project(embedding),
    volume ? 1.0 : 0.0,
    volume ? geo.logVolumeRatio! - refs.logVolume : 0.0,
    volume ? geo.depthLogAreaRatio! - refs.depthLogArea : 0.0,
  ];
  assert(x.length == featureCount);
  return x;
}
