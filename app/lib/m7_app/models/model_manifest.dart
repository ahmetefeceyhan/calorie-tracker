import 'dart:convert';

import 'package:flutter/services.dart';

/// İndirilecek bir model dosyası. Liste `assets/models/manifest.json`'da (docs/YAPI.md: "Model ağırlıkları").
///
/// ```json
/// {"id": "m1_classifier", "file": "m1_effnet_v1.tflite", "url": "https://github.com/.../releases/download/...",
///  "sha256": "<64 hex>", "bytes": 12345678, "required": true, "title": "Yemek tanıma"}
/// ```
/// `required: false` olan model (dil modeli) inmeden de uygulama çalışır: "LLM'siz mod".
class ModelSpec {
  final String id, file, url, sha256, title;
  final int bytes;
  final bool required;

  const ModelSpec({
    required this.id,
    required this.file,
    required this.url,
    required this.sha256,
    required this.bytes,
    required this.title,
    this.required = true,
  });

  factory ModelSpec.fromJson(Map<String, dynamic> j) {
    final sha = (j['sha256'] as String).toLowerCase();
    if (!RegExp(r'^[0-9a-f]{64}$').hasMatch(sha)) throw FormatException('${j['id']}: sha256 64 hex olmalı');
    final url = j['url'] as String;
    if (!url.startsWith('https://')) throw FormatException('${j['id']}: url https olmalı');
    return ModelSpec(
      id: j['id'] as String,
      file: j['file'] as String,
      url: url,
      sha256: sha,
      bytes: j['bytes'] as int,
      title: j['title'] as String? ?? j['id'] as String,
      required: j['required'] as bool? ?? true,
    );
  }
}

/// `manifest.json`'daki bilinen model kimlikleri.
abstract final class ModelIds {
  static const classifier = 'm1_classifier';
  static const depth = 'm2_depth';
  static const llm = 'm5_functiongemma';
}

class ModelManifest {
  static const asset = 'assets/models/manifest.json';
  final List<ModelSpec> models;
  const ModelManifest(this.models);

  static Future<ModelManifest> load(AssetBundle bundle) async => parse(await bundle.loadString(asset));

  static ModelManifest parse(String text) {
    final j = jsonDecode(text) as Map<String, dynamic>;
    if (j['schema_version'] != 1) throw const FormatException('manifest schema_version 1 olmalı');
    return ModelManifest([for (final m in j['models'] as List) ModelSpec.fromJson(m as Map<String, dynamic>)]);
  }
}
