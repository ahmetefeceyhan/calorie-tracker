import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/core/contracts.dart';
import 'package:kalori_ajan/m4_policy/bandit.dart';
import 'package:kalori_ajan/m5_agent/llm_agent.dart';
import 'package:kalori_ajan/m5_agent/state_machine.dart';
import 'package:kalori_ajan/m5_agent/tools.dart';

import 'state_machine_test.dart' show FakeTools;

/// Cevabı önceden verilen sahte model. [delay] süresi zaman aşımını, [error] hata yollarını sınar.
class FakeBackend implements LlmBackend {
  @override
  bool isReady;
  final List<RawToolCall> reply;
  final Duration delay;
  final Object? error;
  final seen = <(String, String)>[];

  FakeBackend(this.reply, {this.isReady = true, this.delay = Duration.zero, this.error});

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) async {
    seen.add((contextLine, userText));
    if (delay > Duration.zero) await Future<void>.delayed(delay);
    if (error != null) throw error!;
    return reply;
  }

  int closed = 0;
  @override
  Future<void> close() async => closed++;
}

/// Kayıttaki kesir ve zamanı da tutan sahte araçlar.
class LoggingTools extends FakeTools {
  LoggingTools(super.top1, {super.pick, super.knownNames});
  final full = <({int? classId, double grams, double fraction, DateTime? at})>[];

  @override
  Future<String> logMeal({int? classId, required double grams, double eatenFraction = 1, DateTime? timestamp}) {
    full.add((classId: classId, grams: grams, fraction: eatenFraction, at: timestamp));
    return super.logMeal(classId: classId, grams: grams, eatenFraction: eatenFraction, timestamp: timestamp);
  }
}

RawToolCall call(String name, Map<String, Object?> args) => (name: name, arguments: args);

final schemas = ToolSchemas.parse(File('../contracts/tools.json').readAsStringSync());

final ctx = AgentContext(
  now: DateTime(2026, 12, 20, 13, 5),
  photoId: 'photo-1',
  candidates: const [
    AgentCandidate(classId: 2, name: 'Kuru fasulye', prob: 0.62),
    AgentCandidate(classId: 3, name: 'Pilav', prob: 0.21),
  ],
  selected: const AgentSelection(classId: 2, name: 'Kuru fasulye', grams: 250, lo90G: 180, hi90G: 340),
  plateDiameterCm: 26,
);

void main() {
  group('ToolSchemas (Python dialogs.validate_call ile aynı kurallar)', () {
    test('geçerli çağrılar', () {
      expect(schemas.validate('log_meal', {'class_id': 2, 'grams': 250.0, 'eaten_fraction': 0.5}), isNull);
      expect(schemas.validate('log_meal', {'grams': 250}), isNull); // tamsayı da sayıdır
      expect(schemas.validate('estimate_grams', {'photo_id': 'p', 'class_id': 3.0}), isNull); // 3.0 tamsayıdır
      expect(schemas.validate('ask_user', {'kind': 'slider', 'slider_width': 'wide'}), isNull);
      expect(schemas.validate('lookup_nutrition', {}), isNull);
    });

    test('geçersiz çağrılar nedeniyle reddedilir', () {
      expect(schemas.validate('delete_all', {}), contains('bilinmeyen araç'));
      expect(schemas.validate('log_meal', {'class_id': 2}), contains('eksik argüman grams'));
      expect(schemas.validate('log_meal', {'grams': 1, 'kalori': 5}), contains('bilinmeyen argüman'));
      expect(schemas.validate('log_meal', {'grams': '250'}), contains('sayı olmalı'));
      expect(schemas.validate('log_meal', {'grams': 1, 'eaten_fraction': 1.5}), contains('> 1'));
      expect(schemas.validate('estimate_grams', {'photo_id': 'p', 'class_id': 2.5}), contains('tamsayı'));
      expect(schemas.validate('show_topk', {'k': 9}), contains('> 5'));
      expect(schemas.validate('ask_user', {'kind': 'dance'}), contains('izinli değil'));
    });

    test('elle yazılmış test setindeki her beklenen çağrı geçerli (Python ile aynı sonuç)', () {
      final lines = File('../data/m5_agent/dialogs_test.jsonl').readAsLinesSync().where((l) => l.trim().isNotEmpty);
      var n = 0;
      for (final line in lines) {
        final rec = jsonDecode(line) as Map<String, Object?>;
        for (final c in (rec['calls']! as List).cast<Map<String, Object?>>()) {
          expect(
            schemas.validate(c['name']! as String, (c['arguments']! as Map).cast()),
            isNull,
            reason: '${rec['id']}: $c',
          );
          n++;
        }
      }
      expect(n, greaterThan(50));
    });

    test('zaman biçimi', () {
      expect(parseLocalMinute('2026-12-19T19:00'), DateTime(2026, 12, 19, 19));
      expect(parseLocalMinute(localMinute(DateTime(2026, 1, 2, 3, 4))), DateTime(2026, 1, 2, 3, 4));
      expect(parseLocalMinute('2026-02-30T10:00'), isNull);
      expect(parseLocalMinute('dün akşam'), isNull);
      expect(parseLocalMinute('2026-12-19T19:00:00Z'), isNull);
    });
  });

  group('LlmAgent düşme senaryoları (#34)', () {
    Future<LlmOutcome> interpret(FakeBackend b, {Duration timeout = const Duration(seconds: 3)}) =>
        LlmAgent(b, schemas, timeout: timeout).interpret(ctx, 'bunun yarısı bana yetti');

    test('geçerli çağrı → LlmCalls; model bağlamı eğitimdeki tek satır JSON olarak görür', () async {
      final b = FakeBackend([
        call('log_meal', {'class_id': 2, 'grams': 250.0, 'eaten_fraction': 0.5}),
      ]);
      final o = await interpret(b);
      expect(o, isA<LlmCalls>());
      expect((o as LlmCalls).calls.single.tool, AgentTool.logMeal);
      expect(b.seen.single.$1, jsonEncode(ctx.toJson()));
      expect(b.seen.single.$1, isNot(contains('\n')));
    });

    test('model yüklenmemiş → modeli çağırmadan düşer', () async {
      final b = FakeBackend(const [], isReady: false);
      expect((await interpret(b) as LlmFallback).reason, FallbackReason.notLoaded);
      expect(b.seen, isEmpty);
    });

    test('zaman aşımı → düşer', () async {
      final b = FakeBackend(const [], delay: const Duration(milliseconds: 200));
      final o = await interpret(b, timeout: const Duration(milliseconds: 20));
      expect((o as LlmFallback).reason, FallbackReason.timeout);
    });

    test('yükleme hatası ve diğer hatalar ayrı sayılır', () async {
      final load = await interpret(FakeBackend(const [], error: const LlmLoadException('bozuk dosya')));
      expect((load as LlmFallback).reason, FallbackReason.loadError);
      final other = await interpret(FakeBackend(const [], error: StateError('bellek yetmedi')));
      expect((other as LlmFallback).reason, FallbackReason.error);
    });

    test('şemaya uymayan, bağlamda olmayan sınıf ya da okunamayan zaman → düşer', () async {
      for (final bad in [
        call('log_meal', {'class_id': 2}),
        call('log_meal', {'class_id': 99, 'grams': 100.0}),
        call('estimate_grams', {'photo_id': 'photo-9', 'class_id': 3}),
        call('log_meal', {'class_id': 2, 'grams': 100.0, 'timestamp': 'dün akşam'}),
        call('format_disk', {}),
      ]) {
        final o = await interpret(FakeBackend([bad]));
        expect((o as LlmFallback).reason, FallbackReason.invalidCall, reason: '$bad');
      }
    });

    test('hiç çağrı yok → düşer', () async {
      expect((await interpret(FakeBackend(const [])) as LlmFallback).reason, FallbackReason.noCall);
    });

    test(
      'zaman aşımına uğrayan üretim sürerken ikinci üretim başlatılmaz (busy); bitince model yine çağrılır',
      () async {
        final b = FakeBackend([
          call('show_topk', {'k': 3}),
        ], delay: const Duration(milliseconds: 150));
        final agent = LlmAgent(b, schemas, timeout: const Duration(milliseconds: 20));
        expect((await agent.interpret(ctx, 'a') as LlmFallback).reason, FallbackReason.timeout);
        expect((await agent.interpret(ctx, 'b') as LlmFallback).reason, FallbackReason.busy);
        expect(b.seen, hasLength(1), reason: 'meşgulken model çağrılmaz');
        await Future<void>.delayed(const Duration(milliseconds: 200));
        final fast = LlmAgent(b, schemas);
        expect(await fast.interpret(ctx, 'c'), isA<LlmCalls>());
        expect((await agent.interpret(ctx, 'd') as LlmFallback).reason, FallbackReason.timeout, reason: 'busy bitti');
      },
    );

    test('art arda 3 hata → oturumun geri kalanında model çağrılmaz (disabled)', () async {
      final b = FakeBackend(const [], error: StateError('bellek yetmedi'));
      final agent = LlmAgent(b, schemas);
      for (var i = 0; i < 3; i++) {
        expect((await agent.interpret(ctx, '$i') as LlmFallback).reason, FallbackReason.error);
      }
      expect(agent.disabled, isTrue);
      expect((await agent.interpret(ctx, 'x') as LlmFallback).reason, FallbackReason.disabled);
      expect(b.seen, hasLength(3));
    });

    test('arada bir cevap (geçersiz bile olsa) hata sayacını sıfırlar', () async {
      final b = FakeBackend(const [], error: StateError('geçici'));
      final agent = LlmAgent(b, schemas);
      await agent.interpret(ctx, '1');
      await agent.interpret(ctx, '2');
      final ok = FakeBackend([call('format_disk', {})]);
      final mixed = _Switch([b, ok, b, b]);
      final agent2 = LlmAgent(mixed, schemas);
      for (var i = 0; i < 4; i++) {
        await agent2.interpret(ctx, '$i');
      }
      expect(agent2.disabled, isFalse, reason: 'hata, hata değil, hata, hata: art arda en çok 2');
      expect(agent.disabled, isFalse);
    });

    test('bellek baskısı → model bırakılır ve kapatılır', () async {
      final b = FakeBackend([
        call('show_topk', {'k': 3}),
      ]);
      final agent = LlmAgent(b, schemas);
      expect(await agent.interpret(ctx, 'a'), isA<LlmCalls>());
      await agent.release();
      expect(b.closed, 1);
      expect((await agent.interpret(ctx, 'b') as LlmFallback).reason, FallbackReason.disabled);
      expect(agent.stats.fallbacks, {FallbackReason.disabled: 1});
    });

    test('sessiz yanlış yemek: seçiliden başka sınıfın adı metinde geçmiyorsa düşer', () async {
      expect(mentionsName('Pirinç pilavı', 'pilav olması lazım'), isTrue);
      expect(mentionsName('Kebap', 'kebaptı bu'), isTrue);
      expect(mentionsName('Yaprak sarma', 'sarma yedim mantı değil'), isTrue);
      expect(mentionsName('Hünkar beğendi', 'HÜNKAR BEĞENDİYDİ o'), isTrue);
      expect(mentionsName('Taze fasulye', 'pilav olması lazım'), isFalse);
      expect(mentionsName('Ispanak', 'börek yedim, mücver değil'), isFalse);
    });

    /// Test setinin altın çağrıları ve fine-tune edilmiş modelin Colab çıktısı (`pred_lora.jsonl`) ajandan geçirilir.
    Future<Map<String, LlmOutcome>> replay(String predPath) async {
      final gold = [
        for (final l in File('../data/m5_agent/dialogs_test.jsonl').readAsLinesSync())
          if (l.trim().isNotEmpty) jsonDecode(l) as Map<String, Object?>,
      ];
      final preds = {
        for (final l in File(predPath).readAsLinesSync())
          if (l.trim().isNotEmpty) (jsonDecode(l) as Map)['id'] as String: (jsonDecode(l) as Map)['calls'] as List,
      };
      final out = <String, LlmOutcome>{};
      for (final g in gold) {
        final id = g['id']! as String;
        final calls = predPath.endsWith('dialogs_test.jsonl') ? g['calls']! as List : preds[id]!;
        final b = FakeBackend([
          for (final c in calls.cast<Map<String, Object?>>())
            call(c['name']! as String, (c['arguments']! as Map).cast<String, Object?>()),
        ]);
        out[id] = await LlmAgent(
          b,
          schemas,
        ).interpret(AgentContext.fromJson((g['context']! as Map).cast()), g['user_text']! as String);
      }
      return out;
    }

    test('koruma test setinin 72 doğru çağrısından hiçbirini reddetmez', () async {
      final out = await replay('../data/m5_agent/dialogs_test.jsonl');
      final rejected = [
        for (final MapEntry(:key, :value) in out.entries)
          if (value is LlmFallback && value.reason != FallbackReason.noCall) '$key: $value',
      ];
      expect(rejected, isEmpty);
    });

    test('fine-tune edilmiş modelin sessiz yanlış yemek hataları yakalanır (t028, t030, t031)', () async {
      final out = await replay('../data/m5_agent/pred_lora.jsonl');
      final caught = [
        for (final MapEntry(:key, :value) in out.entries)
          if (value is LlmFallback && value.reason == FallbackReason.unmentionedClass) key,
      ];
      expect(caught, ['t028', 't030', 't031']);
    });

    test('düşme oranı sayılır', () async {
      final b = FakeBackend([
        call('show_topk', {'k': 5}),
      ]);
      final agent = LlmAgent(b, schemas);
      await agent.interpret(ctx, 'başka seçenek');
      b.isReady = false;
      await agent.interpret(ctx, 'başka seçenek');
      expect(agent.stats.calls, 2);
      expect(agent.stats.fallbacks, {FallbackReason.notLoaded: 1});
      expect(agent.stats.fallbackRate, 0.5);
    });
  });

  group('durum makinesinde serbest metin → LLM', () {
    final at = DateTime(2026, 12, 20, 13, 5);
    Future<String?> run(LoggingTools t, FakeBackend b) => StateMachineAgent(
      t,
      const RulePolicy(),
      llm: LlmAgent(b, schemas),
      className: (id) => 'Yemek $id',
      clock: () => at,
    ).run('p');

    test('log_meal → kesir ve zamanla doğrudan kayıt; gramaj sorulmaz', () async {
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'dün akşam yarısını yedim'));
      final b = FakeBackend([
        call('log_meal', {'class_id': 3, 'grams': 250.0, 'eaten_fraction': 0.5, 'timestamp': '2026-12-19T19:00'}),
      ]);
      expect(await run(t, b), 'm1');
      expect(t.full.single, (classId: 3, grams: 250.0, fraction: 0.5, at: DateTime(2026, 12, 19, 19)));
      expect(t.calls, isNot(contains('ask_user:free_text')));
      expect(t.calls.last, 'update_personal_model');
      // Bağlam: adaylar + seçili yemek + saat
      final seen = jsonDecode(b.seen.single.$1) as Map<String, Object?>;
      expect(seen['now'], '2026-12-20T13:05');
      expect(seen['photo_id'], 'p');
      expect((seen['selected']! as Map)['name'], 'Yemek 3');
    });

    test('estimate_grams → o sınıfla yeniden tahmin → slider → sınıflı kayıt', () async {
      // Bu testte adlar "Yemek <id>"; metin seçilen sınıfın adını anmalı (sessiz yanlış yemek koruması).
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'aslında yemek 7 idi'));
      final b = FakeBackend([
        call('estimate_grams', {'photo_id': 'p', 'class_id': 7}),
      ]);
      expect(await run(t, b), 'm1');
      expect(t.calls, containsAllInOrder(['estimate_grams:7', 'ask_user:slider:narrow', 'log_meal']));
      expect(t.full.single.classId, 7);
    });

    test('lookup_nutrition(name) → deterministik yol LLM\'in sadeleştirdiği adla', () async {
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'gözlemeydi o'), knownNames: {'gözleme'});
      final b = FakeBackend([
        call('lookup_nutrition', {'name': 'gözleme'}),
      ]);
      expect(await run(t, b), 'm1');
      expect(t.calls, containsAllInOrder(['lookup_nutrition:gözleme', 'ask_user:free_text', 'log_meal']));
    });

    test('onThinking model çalışırken true, bitince false', () async {
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'dün akşam yarısını yedim'));
      final b = FakeBackend([
        call('log_meal', {'class_id': 3, 'grams': 250.0, 'eaten_fraction': 0.5, 'timestamp': '2026-12-19T19:00'}),
      ]);
      final seen = <bool>[];
      var askedWhileThinking = false;
      final agent = StateMachineAgent(
        t,
        const RulePolicy(),
        llm: LlmAgent(_Probe(b, () => askedWhileThinking = seen.lastOrNull ?? false), schemas),
        onThinking: seen.add,
        className: (id) => 'Yemek $id',
        clock: () => at,
      );
      expect(await agent.run('p'), 'm1');
      expect(seen, [true, false]);
      expect(askedWhileThinking, isTrue);
    });

    test('LLM hata verse de onThinking false ile kapanır', () async {
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'mantı'), knownNames: {'mantı'});
      final seen = <bool>[];
      final agent = StateMachineAgent(
        t,
        const RulePolicy(),
        llm: LlmAgent(FakeBackend(const [], error: StateError('çöktü')), schemas),
        onThinking: seen.add,
      );
      expect(await agent.run('p'), 'm1');
      expect(seen, [true, false]);
    });

    test('LLM düşerse metin olduğu gibi deterministik yola gider', () async {
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'mantı'), knownNames: {'mantı'});
      final b = FakeBackend(const [], isReady: false);
      expect(await run(t, b), 'm1');
      expect(t.calls, containsAllInOrder(['lookup_nutrition:mantı', 'ask_user:free_text', 'log_meal']));
    });

    test('bu adımda anlamsız çağrı (show_topk) → deterministik yol, düşme sayılır', () async {
      final t = LoggingTools(0.5, pick: (classId: null, freeText: 'mantı'), knownNames: {'mantı'});
      final agent = LlmAgent(
        FakeBackend([
          call('show_topk', {'k': 5}),
        ]),
        schemas,
      );
      final r = await StateMachineAgent(t, const RulePolicy(), llm: agent).run('p');
      expect(r, 'm1');
      expect(t.calls.where((c) => c == 'show_topk'), hasLength(1));
      expect(t.calls, contains('lookup_nutrition:mantı'));
      expect(agent.stats.unusable, 1);
      expect(agent.stats.fallbackRate, 1);
    });
  });
}

/// generate çağrıldığında [onGenerate]'i çalıştırıp [inner]'a devreder.
class _Probe implements LlmBackend {
  final LlmBackend inner;
  final void Function() onGenerate;
  _Probe(this.inner, this.onGenerate);

  @override
  bool get isReady => inner.isReady;

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) {
    onGenerate();
    return inner.generate(contextLine, userText);
  }

  @override
  Future<void> close() => inner.close();
}

/// Sırayla bir sonraki backend'e devreden sahte (karışık başarı/hata dizisi için).
class _Switch implements LlmBackend {
  final List<FakeBackend> seq;
  var _i = 0;
  _Switch(this.seq);

  @override
  bool get isReady => true;

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) => seq[_i++].generate(contextLine, userText);

  @override
  Future<void> close() async {}
}
