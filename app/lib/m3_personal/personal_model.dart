import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/services.dart';

import '../core/contracts.dart';
import '../core/ports.dart';
import 'bayes.dart';
import 'features.dart';

/// Sınıf başına genel öncül (`m3_priors.json: classes[]`): log g = mu + beta·x, artık varyansı var.
class ClassPrior {
  final double mu, var_;
  final List<double> beta;
  const ClassPrior(this.mu, this.beta, this.var_);
}

/// Python: ml/src/kalori/m3_personal/bayes.py — `PersonalGramModel`'in birebir portu.
///
/// log ĝ = μ_c + β_cᵀx + δ_u + δ_{u,c} + ε. Kullanıcı kısmı θ = [δ_u, δ_{u,0..C-1}] sıfır ortalamalı Gauss öncülle
/// başlar, her etiketle kapalı formda güncellenir. Tahmin aralığı: sqrt(resid_var + v_u) (soğuk başlangıçta toplam
/// belirsizlik sınıf varyansı); `_shrink` yalnız güncellemede (öğrenme hızı).
class PersonalGramModel {
  static const residFloor = 0.1; // bayes.py: RESID_FLOOR

  final List<ClassPrior> priors;
  final double noiseVar, noiseVarWeighed, weakLabelVar;
  final List<double> _residVar;
  final int c;
  late BayesLinear user;
  late List<int> nLabels;

  PersonalGramModel(
    this.priors, {
    double priorVarUser = 0.09,
    double priorVarUserClass = 0.04,
    this.noiseVar = 0.04,
    this.noiseVarWeighed = 0.005,
    this.weakLabelVar = 0.16,
    double classVarBase = 0.18,
  }) : c = priors.length,
       _residVar = [
         for (final p in priors)
           math.max(p.var_ - priorVarUser - math.max(priorVarUserClass, p.var_ - classVarBase), residFloor * p.var_),
       ] {
    final perClass = [for (final p in priors) math.max(priorVarUserClass, p.var_ - classVarBase)];
    _initialCov = [priorVarUser, ...perClass];
    reset();
  }

  late final List<double> _initialCov;

  void reset() {
    user = BayesLinear(List.filled(c + 1, 0.0), _initialCov);
    nLabels = List.filled(c, 0);
  }

  List<double> _e(int cls) => [for (var i = 0; i < c + 1; i++) i == 0 || i == 1 + cls ? 1.0 : 0.0];

  double _pop(int cls, List<double> x) {
    final p = priors[cls];
    var s = p.mu;
    for (var i = 0; i < x.length; i++) {
      s += p.beta[i] * x[i];
    }
    return s;
  }

  double _shrink(int cls) => 1.0 / (1.0 + nLabels[cls] / 3.0);

  ({double logMean, double logStd, double meanG, double lo90G, double hi90G, int n}) posterior(
    int cls,
    List<double> x,
  ) {
    final (mU, vU) = user.predict(_e(cls));
    final mean = _pop(cls, x) + mU;
    final std = math.sqrt(_residVar[cls] + vU);
    return (
      logMean: mean,
      logStd: std,
      meanG: math.exp(mean),
      lo90G: math.exp(mean - z90 * std),
      hi90G: math.exp(mean + z90 * std),
      n: nLabels[cls],
    );
  }

  void update(int cls, List<double> x, double grams, LabelType type) {
    final label = switch (type) {
      LabelType.sliderMoved => noiseVar,
      LabelType.weighed => noiseVarWeighed,
      LabelType.sliderUntouched => weakLabelVar,
    };
    final y = math.log(grams) - _pop(cls, x);
    user.update(_e(cls), y, label + priors[cls].var_ * _shrink(cls));
    nLabels[cls] += 1;
  }
}

/// Genel öncül + PCA + merkezleme değerleri (asset'ten; kullanıcı durumuna girmez).
class M3Assets {
  final String priorsVersion, pcaVersion;
  final List<ClassPrior> classes;
  final Pca pca;
  final M3Refs refs;
  const M3Assets({
    required this.priorsVersion,
    required this.pcaVersion,
    required this.classes,
    required this.pca,
    required this.refs,
  });

  static List<double> _ds(Object? v) => [for (final e in v! as List) (e as num).toDouble()];

  factory M3Assets.fromJson(Map<String, Object?> priors, Map<String, Object?> pca) {
    final classes = [
      for (final c in (priors['classes']! as List).cast<Map<String, Object?>>())
        ClassPrior((c['mu']! as num).toDouble(), _ds(c['beta']), (c['var']! as num).toDouble()),
    ];
    if (classes.isEmpty) throw const FormatException('m3_priors.json: sınıf yok');
    final rawClasses = (priors['classes']! as List).cast<Map<String, Object?>>();
    for (final (i, c) in classes.indexed) {
      if (c.beta.length != featureCount) throw FormatException('sınıf $i: beta ${c.beta.length} boyutlu');
      if (rawClasses[i]['class_id'] != i) throw FormatException('sınıf sırası class_id ile uyuşmuyor ($i)');
    }
    final mean = _ds(pca['mean']);
    final components = [for (final r in pca['components']! as List) _ds(r)];
    if (components.length != pcaDim || components.any((r) => r.length != mean.length)) {
      throw FormatException('PCA ${components.length} bileşen bekleniyor $pcaDim, boyut ${mean.length}');
    }
    return M3Assets(
      priorsVersion: priors['version']! as String,
      pcaVersion: pca['version']! as String,
      classes: classes,
      pca: Pca(mean, components),
      refs: M3Refs(
        logArea: (priors['log_area_ref']! as num).toDouble(),
        logVolume: (priors['log_volume_ref']! as num).toDouble(),
        depthLogArea: (priors['depth_log_area_ref']! as num).toDouble(),
      ),
    );
  }

  static const priorsAsset = 'assets/models/m3_priors.json';
  static const pcaAsset = 'assets/models/m3_pca.json';

  static Future<M3Assets> load({Future<String> Function(String)? read}) async {
    final reader = read ?? rootBundle.loadString;
    final priors = jsonDecode(await reader(priorsAsset)) as Map<String, Object?>;
    final pca = jsonDecode(await reader(pcaAsset)) as Map<String, Object?>;
    return M3Assets.fromJson(priors, pca);
  }
}

/// M3 — `PortionModel` uygulaması. `x`'i modelin kendisi kurar; durum yalnızca kullanıcı kısmıdır.
class PersonalPortionModel implements PortionModel {
  static const stateType = 'm3_personal';
  static const stateVersion = 1;

  final M3Assets assets;
  final PersonalGramModel _model;

  PersonalPortionModel(this.assets) : _model = PersonalGramModel(assets.classes);

  static Future<PersonalPortionModel> load({Future<String> Function(String)? read}) async =>
      PersonalPortionModel(await M3Assets.load(read: read));

  List<double> _x(ClassifierOutput cls, GeometryFeatures geo) => buildX(geo, cls.embedding, assets.pca, assets.refs);

  void _checkClass(int classId) {
    if (classId < 0 || classId >= assets.classes.length) throw RangeError.index(classId, assets.classes);
  }

  @override
  GramPosterior posterior(int classId, ClassifierOutput cls, GeometryFeatures geo) {
    _checkClass(classId);
    final p = _model.posterior(classId, _x(cls, geo));
    return GramPosterior(
      classId: classId,
      meanG: p.meanG,
      lo90G: p.lo90G,
      hi90G: p.hi90G,
      logMean: p.logMean,
      logStd: p.logStd,
      nUserLabels: p.n,
      sliderStart: SliderStart.posterior,
    );
  }

  @override
  void update(int classId, ClassifierOutput cls, GeometryFeatures geo, double grams, LabelType labelType) {
    _checkClass(classId);
    if (!(grams > 0 && grams.isFinite)) throw ArgumentError.value(grams, 'grams', 'pozitif ve sonlu olmalı');
    final x = _x(cls, geo);
    if (!x.every((v) => v.isFinite)) throw ArgumentError('özellik vektörü sonlu değil (embedding/geometri bozuk)');
    _model.update(classId, x, grams, labelType);
  }

  @override
  Map<String, Object?> toJson() => {
    'type': stateType,
    'version': stateVersion,
    'priors_version': assets.priorsVersion,
    'pca_version': assets.pcaVersion,
    'lam': [for (final r in _model.user.lam) List<double>.of(r)],
    'eta': List<double>.of(_model.user.eta),
    'n_labels': List<int>.of(_model.nLabels),
  };

  /// Tanımadığı `type`/`version` ya da farklı öncül/PCA sürümü gelirse hata fırlatmaz, durumu sıfırlar.
  @override
  void restore(Map<String, Object?> state) {
    try {
      final ok =
          state['type'] == stateType &&
          state['version'] == stateVersion &&
          state['priors_version'] == assets.priorsVersion &&
          state['pca_version'] == assets.pcaVersion;
      if (!ok) return _model.reset();
      final lam = [
        for (final r in state['lam']! as List) [for (final v in r as List) (v as num).toDouble()],
      ];
      final eta = [for (final v in state['eta']! as List) (v as num).toDouble()];
      final n = [for (final v in state['n_labels']! as List) v as int];
      final size = assets.classes.length + 1;
      final finite = lam.every((r) => r.every((v) => v.isFinite)) && eta.every((v) => v.isFinite);
      final shapeOk = eta.length == size && lam.length == size && lam.every((r) => r.length == size);
      if (!finite || !shapeOk || n.length != size - 1 || n.any((v) => v < 0)) return _model.reset();
      for (var i = 0; i < size; i++) {
        if (lam[i][i] <= 0) return _model.reset(); // bilgi matrisinin köşegeni pozitif olmalı
        for (var j = i + 1; j < size; j++) {
          if ((lam[i][j] - lam[j][i]).abs() > 1e-9 * (1 + lam[i][j].abs())) return _model.reset();
        }
      }
      final candidate = BayesLinear.fromState(lam, eta);
      // Sağlama: tekil ya da bozuk matris NaN/negatif varyans üretir; öyleyse kullanılmaz.
      for (var c = 0; c < size - 1; c++) {
        final e = [for (var i = 0; i < size; i++) i == 0 || i == 1 + c ? 1.0 : 0.0];
        final (m, v) = candidate.predict(e);
        if (!m.isFinite || !v.isFinite || v < 0) return _model.reset();
      }
      _model.user = candidate;
      _model.nLabels = n;
    } catch (_) {
      _model.reset(); // bozuk durum uygulamayı durdurmaz; kişisel model sıfırdan başlar
    }
  }
}
