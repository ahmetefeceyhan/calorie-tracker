import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart';

import '../core/contracts.dart';
import '../core/ports.dart';
import 'preprocess.dart';

/// M1 — LiteRT yemek sınıflandırıcı (`FoodClassifier`'ı uygular).
///
/// Model (`m1_dyn8.tflite`) ilk açılışta indirilir (M7, `assets/models/manifest.json`); sınıflar ve temperature
/// `assets/models/m1_meta.json`'da. Uygulama `load()`'u indirmeden ÖNCE çağırır, bu yüzden:
///   `load()`     → yalnızca meta okunur (hızlı, model gerekmez)
///   `classify()` → model ilk kez burada açılır; dosya yoksa StateError.
/// Olasılıklar grafın içinde kalibre edilir (temperature + softmax); burada yalnızca sıralanır.
/// Çıktılar sıraya göre değil ŞEKLE göre ayrılır (contracts/preprocessing.json).
class LiteRtFoodClassifier implements FoodClassifier {
  LiteRtFoodClassifier({
    required this.modelFile,
    this.threads = 4,
    this.topK = 5,
    Future<String> Function()? loadMeta,
  }) : _loadMeta = loadMeta ?? (() => rootBundle.loadString(M1Meta.asset));

  final File modelFile;
  final int threads;
  final int topK;
  final Future<String> Function() _loadMeta;

  M1Meta? _meta;
  Interpreter? _interpreter;
  late int _probsIdx;
  late int _embIdx;

  M1Meta get meta => _meta ?? (throw StateError('Önce load() çağrılmalı'));

  @override
  Future<void> load() async {
    _meta ??= M1Meta.fromJson(jsonDecode(await _loadMeta()) as Map<String, dynamic>);
  }

  Interpreter _open() {
    final existing = _interpreter;
    if (existing != null) return existing;
    if (!modelFile.existsSync()) {
      throw StateError('M1 modeli yok: ${modelFile.path} (indirme ekranı tamamlanmalı)');
    }
    final options = InterpreterOptions()
      ..addDelegate(XNNPackDelegate(options: XNNPackDelegateOptions(numThreads: threads)));
    final it = Interpreter.fromFile(modelFile, options: options);
    it.allocateTensors();
    final inShape = it.getInputTensor(0).shape;
    if (inShape.length != 4 || inShape[1] != kM1InputSize || inShape[2] != kM1InputSize || inShape[3] != 3) {
      it.close();
      throw StateError('Beklenmeyen girdi şekli $inShape; [1,$kM1InputSize,$kM1InputSize,3] bekleniyordu');
    }
    final outs = it.getOutputTensors();
    _probsIdx = outs.indexWhere((t) => t.shape.last == meta.classes.length);
    _embIdx = outs.indexWhere((t) => t.shape.last == ClassifierOutput.embeddingDim);
    if (_probsIdx < 0 || _embIdx < 0) {
      it.close();
      throw StateError('Beklenmeyen çıktı şekilleri: ${outs.map((t) => t.shape).toList()}');
    }
    return _interpreter = it;
  }

  @override
  Future<ClassifierOutput> classify(String imagePath) async {
    await load();
    final it = _open();
    final input = await Isolate.run(() => preprocessFileForM1(imagePath));
    final sw = Stopwatch()..start();
    it.getInputTensor(0).data = input.buffer.asUint8List(input.offsetInBytes, input.lengthInBytes);
    it.invoke();
    final probs = _readFloats(it.getOutputTensor(_probsIdx).data);
    final emb = _readFloats(it.getOutputTensor(_embIdx).data);
    sw.stop();
    return buildClassifierOutput(probs, emb, meta, k: topK, latencyMs: sw.elapsedMicroseconds / 1000.0);
  }

  static List<double> _readFloats(Uint8List raw) =>
      Float32List.view(raw.buffer, raw.offsetInBytes, raw.lengthInBytes ~/ 4).toList(growable: false);

  void close() {
    _interpreter?.close();
    _interpreter = null;
  }
}

/// `assets/models/m1_meta.json` (ml/src/kalori/m1_recognition/export_litert.py üretir).
class M1Meta {
  static const asset = 'assets/models/m1_meta.json';

  final String modelId;
  final List<String> classes;
  final double temperature;
  final int preprocessingSchemaVersion;

  const M1Meta({
    required this.modelId,
    required this.classes,
    required this.temperature,
    required this.preprocessingSchemaVersion,
  });

  factory M1Meta.fromJson(Map<String, dynamic> j) {
    final pv = j['preprocessing_schema_version'] as int;
    if (pv != 2) throw FormatException('m1_meta: preprocessing v$pv; bu kod v2 bekliyor');
    return M1Meta(
      modelId: j['model_id'] as String,
      classes: [for (final c in j['classes'] as List) c as String],
      temperature: (j['temperature'] as num).toDouble(),
      preprocessingSchemaVersion: pv,
    );
  }
}

/// Saf fonksiyon (cihaz gerektirmez, test edilir): olasılık + embedding → sözleşme nesnesi.
ClassifierOutput buildClassifierOutput(
  List<double> probs,
  List<double> embedding,
  M1Meta meta, {
  int k = 5,
  double? latencyMs,
}) {
  if (probs.length != meta.classes.length) {
    throw ArgumentError('probs ${probs.length} boyutlu, ${meta.classes.length} sınıf bekleniyordu');
  }
  if (embedding.length != ClassifierOutput.embeddingDim) {
    throw ArgumentError('embedding ${embedding.length} boyutlu, ${ClassifierOutput.embeddingDim} bekleniyordu');
  }
  final order = List<int>.generate(probs.length, (i) => i)..sort((a, b) => probs[b].compareTo(probs[a]));
  return ClassifierOutput(
    topk: [for (final i in order.take(k)) TopK(i, probs[i])],
    embedding: embedding,
    temperature: meta.temperature,
    modelId: meta.modelId,
    latencyMs: latencyMs,
  );
}
