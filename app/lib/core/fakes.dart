/// Sahte modüller — gerçeği hazır olana kadar uygulama bunlarla uçtan uca çalışır.
///
/// Sahibi: Rol A (entegrasyon). Bir modülün gerçek sürümü geldiğinde `lib/bootstrap.dart` içinde
/// değiştirilir; buradaki sahtesi testler için kalır. Sabit, deterministik değerler döner.
library;

import 'contracts.dart';
import 'ports.dart';

class FakeFoodClassifier implements FoodClassifier {
  const FakeFoodClassifier();

  @override
  Future<void> load() async {}

  @override
  Future<ClassifierOutput> classify(String imagePath) async => ClassifierOutput(
    topk: const [TopK(3, 0.62), TopK(7, 0.21), TopK(12, 0.09)],
    embedding: List.filled(768, 0.0),
    temperature: 1.0,
    modelId: 'fake',
  );
}

class FakeGeometryEstimator implements GeometryEstimator {
  const FakeGeometryEstimator();

  @override
  Future<GeometryFeatures> measure(String imagePath, {required double plateDiameterCm}) async => GeometryFeatures(
    plateFound: true,
    container: ContainerType.plate,
    logAreaRatio: -0.9,
    plateRelSize: 0.45,
    tiltDeg: 30,
    plateDiameterCm: plateDiameterCm,
  );
}

class FakePortionModel implements PortionModel {
  int _labels = 0;

  @override
  GramPosterior posterior(int classId, ClassifierOutput cls, GeometryFeatures geo) => GramPosterior(
    classId: classId,
    meanG: 250,
    lo90G: 180,
    hi90G: 340,
    logMean: 5.52,
    logStd: 0.2,
    nUserLabels: _labels,
  );

  @override
  void update(int classId, ClassifierOutput cls, GeometryFeatures geo, double grams, LabelType labelType) => _labels++;

  @override
  Map<String, Object?> toJson() => {'type': 'fake', 'version': 1, 'n_labels': _labels};

  @override
  void restore(Map<String, Object?> state) =>
      _labels = state['type'] == 'fake' && state['version'] == 1 ? state['n_labels']! as int : 0;
}

class FakeNutritionTable implements NutritionTable {
  const FakeNutritionTable();

  @override
  Future<void> load() async {}

  @override
  Nutrition? per100g(int classId) => const Nutrition(kcal: 150, proteinG: 6, carbG: 18, fatG: 5);

  /// Boş olmayan her ad için aynı değer.
  @override
  Nutrition? per100gByName(String name) =>
      name.trim().isEmpty ? null : const Nutrition(kcal: 120, proteinG: 4, carbG: 12, fatG: 6);
}
