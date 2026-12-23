import '../core/contracts.dart';
import '../core/services.dart';
import '../m5_agent/app_agent_tools.dart';
import '../m5_agent/llm_agent.dart';
import '../m5_agent/policy_context.dart';
import '../m5_agent/state_machine.dart';
import 'screen_interaction.dart';

/// Bir fotoğraftan günlüğe yazılmış öğüne giden akış: fotoğrafı kaydeder, ajanı çalıştırır, öğünü döner.
///
/// Ajan [StateMachineAgent]; [llm] verilirse (#28, FunctionGemma inmişse) serbest metin önce ona gider, her başarısızlıkta
/// durum makinesi devam eder. [className] LLM bağlamındaki yemek adlarıdır (`ClassNames.of`).
class MealFlow {
  final AppServices services;
  final ScreenInteraction ui;
  final AppAgentTools tools;
  final StateMachineAgent agent;

  MealFlow._(this.services, this.ui, this.tools, this.agent);

  factory MealFlow(
    AppServices services,
    ScreenInteraction ui, {
    LlmAgent? llm,
    String Function(int classId)? className,
  }) {
    final tools = AppAgentTools(services: services, ui: ui, meals: services.meals);
    final agent = StateMachineAgent(
      tools,
      services.policy,
      corrections: (c) => pastCorrections(services.meals, c),
      onDecision: tools.recordDecision,
      llm: llm,
      className: className,
    );
    return MealFlow._(services, ui, tools, agent);
  }

  /// #36: fotoğrafta birden çok kap varsa ([AppServices.splitter]) kullanıcıya sorar; evet derse her kap ayrı
  /// fotoğraf gibi ajandan geçer ve ayrı öğün olarak kaydedilir. Kaydedilen öğünler (vazgeçilenler hariç).
  Future<List<MealLog>> runPhoto(String photoPath) async {
    final crops = await services.splitter?.split(photoPath) ?? const <String>[];
    if (crops.length >= 2) {
      final each = await ui.confirm('${crops.length} ayrı kap buldum. Her birini ayrı öğün olarak kaydedeyim mi?');
      if (each == null) return const [];
      if (each) {
        final out = <MealLog>[];
        for (final c in crops) {
          final m = await run(c);
          if (m != null) out.add(m);
        }
        return out;
      }
    }
    final m = await run(photoPath);
    return m == null ? const [] : [m];
  }

  /// Tek fotoğraf → tek öğün; kullanıcı bir adımda vazgeçerse null.
  Future<MealLog?> run(String photoPath) async {
    ui.photoPath = photoPath;
    final mealId = await agent.run(tools.registerPhoto(photoPath));
    return mealId == null ? null : services.meals.byId(mealId);
  }
}
