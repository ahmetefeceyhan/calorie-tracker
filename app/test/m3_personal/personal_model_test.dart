import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m3_personal/features.dart';
import 'package:kalori_ajan/m3_personal/personal_model.dart';

Future<String> _read(String path) => File(path).readAsString(); // `flutter test` app/ içinden çalışır

const _plain = GeometryFeatures(plateFound: true, container: ContainerType.plate, logAreaRatio: -1.0);
const _noPlate = GeometryFeatures(plateFound: false, container: ContainerType.none);

ClassifierOutput _cls() => ClassifierOutput(
  topk: const [TopK(0, 1.0)],
  embedding: List<double>.generate(ClassifierOutput.embeddingDim, (i) => (i % 7) / 7.0 - 0.4),
  temperature: 1.0,
  modelId: 'test',
);

void main() {
  late PersonalPortionModel model;
  setUp(() async => model = await PersonalPortionModel.load(read: _read));

  test('uygulamayla gelen asset\'ler yüklenir; soğuk başlangıç aralığı sınıf varyansına eşittir', () async {
    final priors = jsonDecode(await _read('assets/models/m3_priors.json')) as Map<String, dynamic>;
    final classes = (priors['classes'] as List).cast<Map<String, dynamic>>();
    expect(model.assets.classes.length, classes.length);
    for (final i in [0, 5, 12]) {
      final p = model.posterior(i, _cls(), _noPlate);
      expect(p.nUserLabels, 0);
      expect(p.logStd * p.logStd, closeTo((classes[i]['var'] as num).toDouble(), 1e-9));
      expect(p.lo90G, lessThan(p.meanG));
      expect(p.hi90G, greaterThan(p.meanG));
    }
  });

  test('etiket tahmini kullanıcıya doğru çeker ve toJson/restore durumu aynen taşır', () {
    final before = model.posterior(4, _cls(), _plain).meanG;
    for (var i = 0; i < 6; i++) {
      model.update(4, _cls(), _plain, before * 1.5, LabelType.sliderMoved);
    }
    final after = model.posterior(4, _cls(), _plain);
    expect(after.meanG, greaterThan(before * 1.25));
    expect(after.nUserLabels, 6);

    final state = jsonDecode(jsonEncode(model.toJson())) as Map<String, Object?>; // SQLite'tan geçmiş gibi
    expect(state['type'], 'm3_personal');
    expect(state['version'], 2);
    expect(((state['memory']! as Map)['items']! as List).length, 6); // 6 slider_moved etiketi belleğe girdi
    final fresh = PersonalPortionModel(model.assets)..restore(state);
    final again = fresh.posterior(4, _cls(), _plain);
    expect(again.meanG, closeTo(after.meanG, 1e-9));
    expect(again.logStd, closeTo(after.logStd, 1e-12));
    expect(again.nUserLabels, 6);
    expect(again.knnMeanG, closeTo(after.knnMeanG!, 1e-9)); // bellek de gidip geldi
  });

  test('tanınmayan ya da bozuk durum hata fırlatmaz, modeli sıfırlar', () {
    final cold = model.posterior(4, _cls(), _plain).meanG;
    model.update(4, _cls(), _plain, cold * 2, LabelType.weighed);
    final good = Map<String, Object?>.of(model.toJson());
    final bad = <Map<String, Object?>>[
      {...good, 'type': 'baska'},
      {...good, 'version': 99},
      {...good, 'pca_version': 'eski'},
      {...good, 'priors_version': 'eski'},
      {
        ...good,
        'eta': [1.0, 2.0],
      },
      {...good, 'n_labels': 'bozuk'},
      {...good}..remove('lam'),
      {
        ...good,
        'lam': [
          [1.0, 2.0],
          [3.0, 4.0],
        ],
      }, // boyut uyuşmuyor
      {
        ...good,
        'n_labels': [for (final _ in good['n_labels']! as List) -1],
      },
      {
        ...good,
        'n_labels': [null, ...(good['n_labels']! as List).skip(1)],
      },
      {
        ...good,
        'n_labels': [0.5, ...(good['n_labels']! as List).skip(1)],
      },
      {
        ...good,
        'lam': [
          for (final r in good['lam']! as List) [for (final _ in r as List) 0.0], // sonlu ama tekil
        ],
      },
      {
        ...good,
        'lam': [
          for (final (i, r) in (good['lam']! as List).indexed)
            [for (final (j, v) in (r as List).indexed) i == 0 && j == 1 ? (v as num) + 5.0 : v], // simetrik değil
        ],
      },
      <String, Object?>{},
    ];
    for (final state in bad) {
      model.update(4, _cls(), _plain, cold * 2, LabelType.weighed);
      expect(() => model.restore(state), returnsNormally);
      final p = model.posterior(4, _cls(), _plain);
      expect(p.nUserLabels, 0, reason: '$state');
      expect(p.meanG, closeTo(cold, 1e-9));
    }
  });

  test('toJson çıktısını değiştirmek modeli etkilemez', () {
    model.update(2, _cls(), _plain, 200, LabelType.sliderMoved);
    final p0 = model.posterior(2, _cls(), _plain).meanG;
    final state = model.toJson();
    ((state['lam']! as List).first as List<double>)[0] = 1e9;
    (state['eta']! as List<double>)[0] = 1e9;
    (state['n_labels']! as List<int>)[2] = 99;
    expect(model.posterior(2, _cls(), _plain).meanG, p0);
    expect(model.posterior(2, _cls(), _plain).nUserLabels, 1);
  });

  test('sonlu olmayan geometri tabak bulunmamış sayılır; update kullanıcı durumunu bozmaz', () {
    const nan = GeometryFeatures(plateFound: true, container: ContainerType.plate, logAreaRatio: double.nan);
    const zero = GeometryFeatures(
      plateFound: true,
      container: ContainerType.plate,
      logAreaRatio: -1.0,
      plateDiameterCm: 0,
    );
    for (final g in [nan, zero]) {
      expect(buildX(g, _cls().embedding, model.assets.pca, model.assets.refs).take(3), [0.0, 0.0, 0.0]);
      model.update(3, _cls(), g, 150, LabelType.sliderMoved);
    }
    final p = model.posterior(3, _cls(), _plain);
    expect(p.meanG.isFinite && p.logStd.isFinite, isTrue);
    expect(() => jsonEncode(model.toJson()), returnsNormally);
    final nanEmbedding = ClassifierOutput(
      topk: const [TopK(0, 1.0)],
      embedding: List<double>.filled(ClassifierOutput.embeddingDim, double.nan),
      temperature: 1.0,
      modelId: 't',
    );
    expect(() => model.update(3, nanEmbedding, _plain, 150, LabelType.sliderMoved), throwsArgumentError);
    expect(model.posterior(3, _cls(), _plain).nUserLabels, 2);
  });

  test('hacim alanlarından yalnız biri null ise bayrak kapanır', () {
    final a = model.assets;
    const g = GeometryFeatures(
      plateFound: true,
      container: ContainerType.plate,
      logAreaRatio: -1.0,
      logVolumeRatio: -3.0,
    );
    expect(buildX(g, _cls().embedding, a.pca, a.refs).sublist(11), [0.0, 0.0, 0.0]);
  });

  test('bozuk asset reddedilir', () async {
    final priors = jsonDecode(await _read('assets/models/m3_priors.json')) as Map<String, Object?>;
    final pca = jsonDecode(await _read('assets/models/m3_pca.json')) as Map<String, Object?>;
    expect(() => M3Assets.fromJson({...priors, 'classes': <Object?>[]}, pca), throwsFormatException);
    final shortPca = {...pca, 'components': (pca['components']! as List).take(3).toList()};
    expect(() => M3Assets.fromJson(priors, shortPca), throwsFormatException);
    final swapped = (priors['classes']! as List).reversed.toList();
    expect(() => M3Assets.fromJson({...priors, 'classes': swapped}, pca), throwsFormatException);
  });

  test('geçersiz sınıf ve gramaj reddedilir', () {
    expect(() => model.posterior(999, _cls(), _plain), throwsRangeError);
    expect(() => model.update(0, _cls(), _plain, 0, LabelType.weighed), throwsArgumentError);
    expect(() => model.update(0, _cls(), _plain, double.nan, LabelType.weighed), throwsArgumentError);
  });

  test('x: eksik/sonlu olmayan hacim bayrağı kapatır, ilk 11 indeks aynı kalır', () {
    final a = model.assets;
    final withVolume = GeometryFeatures(
      plateFound: true,
      container: ContainerType.bowl,
      logAreaRatio: -1.0,
      logVolumeRatio: -3.0,
      depthLogAreaRatio: -1.0,
    );
    final x = buildX(withVolume, _cls().embedding, a.pca, a.refs);
    expect(x.length, featureCount);
    expect(x.sublist(11), [1.0, -3.0 - a.refs.logVolume, -1.0 - a.refs.depthLogArea]);
    expect(x[2], 1.0); // kâse
    for (final bad in [double.nan, double.infinity]) {
      final g = GeometryFeatures(
        plateFound: true,
        container: ContainerType.plate,
        logAreaRatio: -1.0,
        logVolumeRatio: bad,
        depthLogAreaRatio: -1.0,
      );
      expect(buildX(g, _cls().embedding, a.pca, a.refs).sublist(11), [0.0, 0.0, 0.0]);
    }
    final none = buildX(_noPlate, _cls().embedding, a.pca, a.refs);
    expect(none.sublist(0, 3), [0.0, 0.0, 0.0]);
    expect(none.sublist(11), [0.0, 0.0, 0.0]);
  });

  group('k-NN belleği', () {
    test('sınıfta 3 etiketten önce komşu yok (yalnız Bayes); 3. etiketten sonra aynı görüntü komşu olur', () {
      final before = model.posterior(4, _cls(), _plain);
      expect(before.knnMeanG, isNull);
      for (var i = 0; i < 2; i++) {
        model.update(4, _cls(), _plain, before.meanG * 2, LabelType.weighed);
        expect(model.posterior(4, _cls(), _plain).knnMeanG, isNull, reason: '${i + 1} kayıt: eşik altı');
      }
      model.update(4, _cls(), _plain, before.meanG * 2, LabelType.weighed);
      final after = model.posterior(4, _cls(), _plain);
      expect(after.knnMeanG, closeTo(before.meanG * 2, 1e-6));
      expect(after.meanG, greaterThan(before.meanG));
      expect(after.meanG, lessThan(before.meanG * 2 * 1.0001));
      expect(model.posterior(5, _cls(), _plain).knnMeanG, isNull); // başka sınıfa sızmaz
    });

    test('restore sonrası da eşik geçerli: 2 kayıtta k-NN yok, 3. etiketten sonra var', () {
      for (var i = 0; i < 2; i++) {
        model.update(4, _cls(), _plain, 300.0, LabelType.weighed);
      }
      final state = (jsonDecode(jsonEncode(model.toJson())) as Map).cast<String, Object?>();
      final fresh = PersonalPortionModel(model.assets)..restore(state);
      expect(fresh.posterior(4, _cls(), _plain).knnMeanG, isNull);
      fresh.update(4, _cls(), _plain, 300.0, LabelType.weighed);
      expect(fresh.posterior(4, _cls(), _plain).knnMeanG, isNotNull);
    });

    test('slider_untouched etiketi belleğe girmez (kendi tahminimizin yankısı) ama Bayes öğrenir', () {
      model.update(4, _cls(), _plain, 400.0, LabelType.sliderUntouched);
      final p = model.posterior(4, _cls(), _plain);
      expect(p.knnMeanG, isNull);
      expect(p.nUserLabels, 1);
    });

    test('bozuk embedding update\'i durumu hiç değiştirmeden reddeder', () {
      final zero = ClassifierOutput(
        topk: const [TopK(0, 1.0)],
        embedding: List<double>.filled(ClassifierOutput.embeddingDim, 0.0),
        temperature: 1.0,
        modelId: 'test',
      );
      final before = jsonEncode(model.toJson());
      expect(() => model.update(4, zero, _plain, 200.0, LabelType.sliderMoved), throwsArgumentError);
      expect(jsonEncode(model.toJson()), before);
    });

    test('sıfır embedding ile sorgu k-NN\'siz posterior verir (atmaz)', () {
      model.update(4, _cls(), _plain, 300.0, LabelType.weighed);
      final zero = ClassifierOutput(
        topk: const [TopK(0, 1.0)],
        embedding: List<double>.filled(ClassifierOutput.embeddingDim, 0.0),
        temperature: 1.0,
        modelId: 'test',
      );
      expect(model.posterior(4, zero, _plain).knnMeanG, isNull);
    });

    test('v1 durumu ve geçersiz/yabancı sınıflı bellek restore\'da her şeyi sıfırlar', () {
      model.update(4, _cls(), _plain, 300.0, LabelType.weighed);
      Map<String, Object?> copy() => (jsonDecode(jsonEncode(model.toJson())) as Map).cast<String, Object?>();
      final v1 = copy()..['version'] = 1;
      final noMemory = copy()..remove('memory');
      final foreignClass = copy();
      ((((foreignClass['memory']! as Map)['items']! as List)[0]) as List)[0] = 9999;
      final nanMemory = copy();
      ((((nanMemory['memory']! as Map)['items']! as List)[0]) as List)[3] = double.nan;
      for (final bad in [v1, noMemory, foreignClass, nanMemory]) {
        final m = PersonalPortionModel(model.assets);
        m.update(2, _cls(), _plain, 150.0, LabelType.weighed);
        expect(() => m.restore(bad), returnsNormally);
        final p = m.posterior(4, _cls(), _plain);
        expect(p.nUserLabels, 0, reason: '$bad');
        expect(p.knnMeanG, isNull);
        expect(m.posterior(2, _cls(), _plain).knnMeanG, isNull); // önceki bellek de gitti
      }
    });

    test('bellek sınıf başına sınırlıdır (20); durum JSON\'u sınırsız büyümez', () {
      for (var i = 0; i < 60; i++) {
        model.update(4, _cls(), _plain, 200.0 + i, LabelType.sliderMoved);
      }
      final items = ((model.toJson()['memory']! as Map)['items']! as List);
      expect(items.length, 20);
    });

    test('taban altı embedding update\'i hiçbir şeyi yazmadan reddeder (Bayes + bellek atomik)', () {
      final tiny = ClassifierOutput(
        topk: const [TopK(0, 1.0)],
        embedding: List<double>.filled(ClassifierOutput.embeddingDim, 1e-200),
        temperature: 1.0,
        modelId: 'test',
      );
      final before = jsonEncode(model.toJson());
      expect(() => model.update(4, tiny, _plain, 200.0, LabelType.sliderMoved), throwsArgumentError);
      expect(jsonEncode(model.toJson()), before);
    });

    test('bellek boyutu embedding boyutuna uymuyorsa restore her şeyi sıfırlar', () {
      model.update(4, _cls(), _plain, 300.0, LabelType.weighed);
      final state = (jsonDecode(jsonEncode(model.toJson())) as Map).cast<String, Object?>();
      final row = (((state['memory']! as Map)['items']! as List)[0]) as List;
      row[1] = [1.0, 0.0, 0.0]; // 3 boyutlu: 768 değil
      final m = PersonalPortionModel(model.assets);
      expect(() => m.restore(state), returnsNormally);
      final p = m.posterior(4, _cls(), _plain);
      expect(p.nUserLabels, 0);
      expect(p.knnMeanG, isNull);
    });

    test('NaN embedding ile posterior atmaz ve k-NN\'siz döner', () {
      model.update(4, _cls(), _plain, 300.0, LabelType.weighed);
      final nan = ClassifierOutput(
        topk: const [TopK(0, 1.0)],
        embedding: List<double>.filled(ClassifierOutput.embeddingDim, double.nan),
        temperature: 1.0,
        modelId: 'test',
      );
      expect(() => model.posterior(4, nan, _plain), returnsNormally);
      expect(model.posterior(4, nan, _plain).knnMeanG, isNull);
    });
  });
}
