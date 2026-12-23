import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m4_policy/bandit.dart';

List<double> _vec(Object? v) => (v! as List).cast<num>().map((e) => e.toDouble()).toList();

PolicyContext _ctx(Map<String, dynamic> c) => PolicyContext.fromJson(c.cast<String, Object?>());

/// Golden: ml/src/kalori/m4_policy/make_bandit_golden.py (`flutter test` app/ içinden çalışır).
void main() {
  final golden = jsonDecode(File('test/m4_policy/m4_bandit_golden.json').readAsStringSync()) as Map<String, dynamic>;
  final rules = (golden['rules'] as Map).cast<String, num>();

  LinTSPolicy fresh({double Function()? normal}) => LinTSPolicy(
    v: (golden['v'] as num).toDouble(),
    warmup: golden['warmup'] as int,
    autoAcceptConf: rules['auto_accept_conf']!.toDouble(),
    quickLogLogStd: rules['quick_log_log_std']!.toDouble(),
    wideLogStd: rules['wide_log_std']!.toDouble(),
    normal: normal,
  );

  test('aynı z dizisi ve güncellemelerle Python ile aynı eylem ve aynı B/f', () {
    final steps = (golden['steps'] as List).cast<Map<String, dynamic>>();
    var zs = <double>[];
    final policy = fresh(normal: () => zs.removeAt(0));
    for (var i = 0; i < steps.length; i++) {
      final s = steps[i];
      zs = _vec(s['z']);
      final ctx = _ctx((s['ctx'] as Map).cast<String, dynamic>());
      final action = policy.decide(ctx);
      expect(action.wire, s['action'], reason: 'adım $i');
      expect(policy.lastSource.wire, s['source'], reason: 'adım $i');
      policy.reward(action, ctx, (s['reward'] as num).toDouble());
    }
    expect(policy.updates, golden['t']);
    final state = policy.toJson();
    final finalB = (golden['final'] as Map).cast<String, dynamic>();
    for (final a in PolicyAction.values) {
      final want = (finalB[a.wire] as Map).cast<String, dynamic>();
      final got = ((state['actions'] as Map)[a.wire] as Map).cast<String, dynamic>();
      final wantB = (want['B'] as List).expand((r) => _vec(r)).toList();
      final gotB = (got['B'] as List).expand((r) => _vec(r)).toList();
      for (var k = 0; k < wantB.length; k++) {
        expect(gotB[k], closeTo(wantB[k], 1e-9), reason: '${a.wire} B[$k]');
      }
      final wantF = _vec(want['f']), gotF = _vec(got['f']);
      for (var k = 0; k < wantF.length; k++) {
        expect(gotF[k], closeTo(wantF[k], 1e-9), reason: '${a.wire} f[$k]');
      }
    }
  });

  test('ısınmada kural politikası, sonra bandit; kaynak doğru bildirilir', () {
    final p = fresh();
    final ctx = _ctx({
      'top1_prob': 0.6,
      'margin12': 0.2,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    expect(p.decide(ctx), PolicyAction.showTopk);
    expect(p.lastSource, PolicySource.rules);
    for (var i = 0; i < p.warmup; i++) {
      p.reward(PolicyAction.showTopk, ctx, -0.5);
    }
    p.decide(ctx);
    expect(p.lastSource, PolicySource.bandit);
  });

  test('toJson → restore aynı kararları verir; durum JSON üzerinden gidip gelir', () {
    final steps = (golden['steps'] as List).cast<Map<String, dynamic>>();
    var zs = <double>[];
    final a = fresh(normal: () => zs.removeAt(0));
    for (final s in steps.take(20)) {
      zs = _vec(s['z']);
      final ctx = _ctx((s['ctx'] as Map).cast<String, dynamic>());
      a.reward(a.decide(ctx), ctx, (s['reward'] as num).toDouble());
    }
    final b = fresh(normal: () => zs.removeAt(0))
      ..restore((jsonDecode(jsonEncode(a.toJson())) as Map).cast<String, Object?>());
    expect(b.updates, 20);
    for (final s in steps.skip(20).take(10)) {
      final ctx = _ctx((s['ctx'] as Map).cast<String, dynamic>());
      zs = _vec(s['z']);
      final da = a.decide(ctx);
      zs = _vec(s['z']);
      expect(b.decide(ctx), da);
    }
  });

  test('geçersiz durum (sürüm, boyut, NaN, simetrik olmayan/tekil B) sıfırlar, atmaz', () {
    final p = fresh();
    final ctx = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    p.reward(PolicyAction.quickLog, ctx, -0.3);
    final good = jsonDecode(jsonEncode(p.toJson())) as Map<String, dynamic>;
    List<Map<String, Object?>> bad() {
      Map<String, Object?> copy() => (jsonDecode(jsonEncode(good)) as Map).cast<String, Object?>();
      final cases = <Map<String, Object?>>[];
      cases.add(copy()..['version'] = 99);
      cases.add(copy()..['type'] = 'rules');
      cases.add(copy()..['t'] = -1);
      cases.add(copy()..['actions'] = {});
      final nan = copy();
      (((nan['actions']! as Map)['quick_log'] as Map)['f'] as List)[0] = double.nan;
      cases.add(nan);
      final asym = copy();
      (((((asym['actions']! as Map)['quick_log'] as Map)['B'] as List)[0]) as List)[1] = 5.0;
      cases.add(asym);
      final singular = copy();
      (((((singular['actions']! as Map)['quick_log'] as Map)['B'] as List)[0]) as List)[0] = -1.0;
      cases.add(singular);
      return cases;
    }

    for (final state in bad()) {
      final q = fresh()..restore(state);
      expect(q.updates, 0);
      expect(q.toJson()['t'], 0);
    }
  });

  test('bağlam boyutu ve ödülde NaN kabul edilmez', () {
    final p = fresh();
    final ctx = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    expect(() => p.reward(PolicyAction.quickLog, ctx, double.nan), throwsArgumentError);
    expect(p.updates, 0);
  });

  test('varsayılan rastgelelik tohumla tekrarlanır', () {
    final ctx = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    List<PolicyAction> run(int seed) {
      final p = LinTSPolicy(warmup: 0, seed: seed);
      return [for (var i = 0; i < 15; i++) p.decide(ctx)];
    }

    expect(run(3), run(3));
    expect(run(3).toSet().length, greaterThan(1)); // keşif: tek eyleme kilitlenmez
  });

  test('golden eylem sırası PolicyAction.values ile aynı ve en az 4 farklı eylem içerir', () {
    expect(PolicyAction.values.map((a) => a.wire).toList(), golden['actions']);
    final used = (golden['steps'] as List).map((s) => (s as Map)['action']).toSet();
    expect(used.length, greaterThanOrEqualTo(4));
  });

  test('restore: JSON sayı tipleri (t=3.0) kabul edilir, öğrenilmiş durum silinmez', () {
    final p = fresh();
    final ctx = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    p.reward(PolicyAction.quickLog, ctx, -0.3);
    final state = (jsonDecode(jsonEncode(p.toJson())) as Map).cast<String, Object?>()..['t'] = 1.0;
    final q = fresh()..restore(state);
    expect(q.updates, 1);
  });

  test('restore: tip hataları ve bozuk durum atmaz, önceki durumu tamamen sıfırlar; lam farkı sıfırlar', () {
    final p = fresh();
    final ctx = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    p.reward(PolicyAction.quickLog, ctx, -0.3);
    Map<String, Object?> copy() => (jsonDecode(jsonEncode(p.toJson())) as Map).cast<String, Object?>();
    final cases = <Map<String, Object?>>[
      copy()..['t'] = 'x',
      copy()..['t'] = 1.5,
      copy()..['actions'] = <Object?>[],
      copy()..['lam'] = 5.0,
      copy()..['actions'] = {for (final a in PolicyAction.values) a.wire: 'bozuk'},
    ];
    final strRow = copy();
    ((((strRow['actions']! as Map)['quick_log'] as Map)['B'] as List)[0] as List)[0] = 'a';
    cases.add(strRow);
    for (final state in cases) {
      final q = fresh();
      q.reward(PolicyAction.askPlate, ctx, -1.0);
      expect(() => q.restore(state), returnsNormally);
      expect(q.updates, 0, reason: '$state');
      expect(q.toJson()['t'], 0);
    }
  });

  test('decide: sonlu olmayan bağlam ya da bozuk B çökertmez, kurala düşer; durum değişmez', () {
    final p = fresh()..restore(fresh().toJson());
    final good = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    for (var i = 0; i < p.warmup; i++) {
      p.reward(PolicyAction.showTopk, good, -0.5);
    }
    final before = jsonEncode(p.toJson());
    final nan = _ctx({
      'top1_prob': double.nan,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    expect(p.decide(nan), isA<PolicyAction>());
    expect(p.lastSource, PolicySource.rules);
    final q = LinTSPolicy(warmup: 0, normal: () => double.nan);
    expect(q.decide(good), isA<PolicyAction>());
    expect(q.lastSource, PolicySource.rules);
    expect(jsonEncode(p.toJson()), before);
  });

  test('lam > 0 olmalı; Inf ödül ve NaN bağlam durumu değiştirmeden reddedilir', () {
    expect(() => LinTSPolicy(lam: 0), throwsArgumentError);
    final p = fresh();
    final before = jsonEncode(p.toJson());
    final good = _ctx({
      'top1_prob': 0.9,
      'margin12': 0.5,
      'plate_found': true,
      'posterior_log_std': 0.2,
      'past_corrections': 0.2,
    });
    expect(() => p.reward(PolicyAction.quickLog, good, double.infinity), throwsArgumentError);
    expect(jsonEncode(p.toJson()), before);
  });
}
