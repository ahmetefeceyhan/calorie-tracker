import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m3_personal/features.dart';
import 'package:kalori_ajan/m3_personal/personal_model.dart';

List<double> _vec(Object? v) => (v! as List).cast<num>().map((e) => e.toDouble()).toList();

GeometryFeatures _geometry(Map<String, dynamic> g) => GeometryFeatures(
  plateFound: g['plate_found'] as bool,
  container: ContainerType.fromWire(g['container']),
  logAreaRatio: (g['log_area_ratio'] as num?)?.toDouble(),
  plateDiameterCm: (g['plate_diameter_cm'] as num).toDouble(),
  logVolumeRatio: (g['log_volume_ratio'] as num?)?.toDouble(),
  depthLogAreaRatio: (g['depth_log_area_ratio'] as num?)?.toDouble(),
);

ClassifierOutput _classifier(List<double> embedding) =>
    ClassifierOutput(topk: const [TopK(0, 1.0)], embedding: embedding, temperature: 1.0, modelId: 'golden');

void main() {
  // `flutter test` app/ içinden çalışır. Golden: ml/src/kalori/m3_personal/make_model_golden.py
  final golden = jsonDecode(File('test/m3_personal/m3_model_golden.json').readAsStringSync()) as Map<String, dynamic>;

  test('M3 Dart portu (x ve posterior) Python ile aynı sayıları üretir', () {
    final assets = M3Assets.fromJson(
      (golden['priors'] as Map).cast<String, Object?>(),
      (golden['pca'] as Map).cast<String, Object?>(),
    );
    final model = PersonalPortionModel(assets);
    final steps = (golden['steps'] as List).cast<Map<String, dynamic>>();
    final expected = (golden['expected'] as List).cast<Map<String, dynamic>>();
    for (var i = 0; i < steps.length; i++) {
      final s = steps[i];
      final geo = _geometry((s['geometry'] as Map).cast<String, dynamic>());
      final emb = _vec(s['embedding']);
      final x = buildX(geo, emb, assets.pca, assets.refs);
      final wantX = _vec(expected[i]['x']);
      expect(x.length, wantX.length, reason: 'adım $i');
      for (var j = 0; j < x.length; j++) {
        expect(x[j], closeTo(wantX[j], 1e-9), reason: 'adım $i x[$j]');
      }
      final cls = s['class_id'] as int;
      if (s['op'] == 'update') {
        model.update(cls, _classifier(emb), geo, (s['grams'] as num).toDouble(), LabelType.fromWire(s['label_type']));
      } else {
        final p = model.posterior(cls, _classifier(emb), geo);
        final want = (expected[i]['posterior'] as Map).cast<String, dynamic>();
        expect(p.logMean, closeTo((want['log_mean'] as num).toDouble(), 1e-9), reason: 'adım $i log_mean');
        expect(p.logStd, closeTo((want['log_std'] as num).toDouble(), 1e-9), reason: 'adım $i log_std');
        expect(p.meanG, closeTo((want['mean_g'] as num).toDouble(), 1e-6), reason: 'adım $i mean_g');
        expect(p.lo90G, closeTo((want['lo90_g'] as num).toDouble(), 1e-6), reason: 'adım $i lo90_g');
        expect(p.hi90G, closeTo((want['hi90_g'] as num).toDouble(), 1e-6), reason: 'adım $i hi90_g');
        expect(p.nUserLabels, want['n_user_labels'], reason: 'adım $i n_user_labels');
        expect(p.sliderStart, SliderStart.posterior);
        final wantKnn = want['knn_mean_g'] as num?;
        if (wantKnn == null) {
          expect(p.knnMeanG, isNull, reason: 'adım $i knn');
        } else {
          expect(p.knnMeanG, closeTo(wantKnn.toDouble(), 1e-6), reason: 'adım $i knn_mean_g');
        }
      }
    }
  });
}
