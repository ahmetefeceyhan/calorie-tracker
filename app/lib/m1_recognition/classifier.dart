// TODO (H2-H3, Rol B): flutter_litert ile LiteRT modeli. lib/core/ports.dart → FoodClassifier'ı uygular.
// Ön işleme contracts/preprocessing.json (v2) ile BİREBİR aynı: EXIF → 224x224 box → [0,1] NHWC. Temperature ve softmax
// grafın içinde; çıktılar şekle göre ayrılır. Golden: contracts/examples/m1_preprocess_golden.json
// Çıkış: ClassifierOutput (lib/core/contracts.dart). Gecikmeyi ölç (latency_ms).
