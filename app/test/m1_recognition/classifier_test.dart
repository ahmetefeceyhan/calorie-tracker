import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m1_recognition/classifier.dart';

/// Yerel LiteRT kütüphanesi `flutter test`'te yüklenmez; modelin kendisi cihazda (#5) denenir.
/// Burada: meta dosyası, sınıf sırası ve çıktı işleme mantığı.
void main() {
  final metaJson = File('assets/models/m1_meta.json').readAsStringSync();
  final meta = M1Meta.fromJson(jsonDecode(metaJson) as Map<String, dynamic>);

  test('m1_meta.json sınıf sırası contracts/classes.json ile aynı', () {
    final classes = (jsonDecode(File('../contracts/classes.json').readAsStringSync()) as Map)['classes'] as List;
    expect(meta.classes, classes);
    expect(meta.temperature, greaterThan(0));
  });

  test('buildClassifierOutput: top-k sıralı, sözleşmeye uygun', () {
    final probs = List<double>.filled(25, 0.01);
    probs[14] = 0.6; // kebap
    probs[6] = 0.15;
    final emb = List<double>.filled(ClassifierOutput.embeddingDim, 0.0)..[0] = 1.0;
    final out = buildClassifierOutput(probs, emb, meta, latencyMs: 42);
    expect(out.topk.map((t) => t.classId).take(2), [14, 6]);
    expect(out.topk, hasLength(5));
    expect(out.top1Prob, 0.6);
    expect(out.modelId, meta.modelId);
    // sözleşme gidiş-dönüşü
    final back = ClassifierOutput.fromJson(out.toJson());
    expect(back.topk.first.classId, 14);
    expect(back.latencyMs, 42);
  });

  test('yanlış boyutlar reddedilir', () {
    final emb = List<double>.filled(ClassifierOutput.embeddingDim, 0.0);
    expect(() => buildClassifierOutput(List.filled(24, 0.04), emb, meta), throwsArgumentError);
    expect(() => buildClassifierOutput(List.filled(25, 0.04), [0.0], meta), throwsArgumentError);
  });

  test('model dosyası yokken load() çalışır, classify() açık hata verir', () async {
    final c = LiteRtFoodClassifier(modelFile: File('/yok/m1_dyn8.tflite'), loadMeta: () async => metaJson);
    await c.load();
    expect(c.meta.classes, hasLength(25));
    await expectLater(c.classify('foto.jpg'), throwsStateError);
  });
}
