import '../core/contracts.dart';
import '../core/services.dart';
import '../m5_agent/app_agent_tools.dart';
import '../m5_agent/policy_context.dart';
import '../m5_agent/state_machine.dart';
import 'screen_interaction.dart';

/// Bir fotoğraftan günlüğe yazılmış öğüne giden akış: fotoğrafı kaydeder, ajanı çalıştırır, öğünü döner.
///
/// Ajan şimdilik yalnızca [StateMachineAgent]; FunctionGemma (#28) gelince serbest metin girişi buradan ona gider.
class MealFlow {
  final AppServices services;
  final ScreenInteraction ui;
  final AppAgentTools tools;
  final StateMachineAgent agent;

  MealFlow._(this.services, this.ui, this.tools, this.agent);

  factory MealFlow(AppServices services, ScreenInteraction ui) {
    final tools = AppAgentTools(services: services, ui: ui, meals: services.meals);
    final agent = StateMachineAgent(
      tools,
      services.policy,
      corrections: (c) => pastCorrections(services.meals, c),
      onDecision: tools.recordDecision,
    );
    return MealFlow._(services, ui, tools, agent);
  }

  /// Kaydedilen öğün; kullanıcı bir adımda vazgeçerse null.
  Future<MealLog?> run(String photoPath) async {
    ui.photoPath = photoPath;
    final mealId = await agent.run(tools.registerPhoto(photoPath));
    return mealId == null ? null : services.meals.byId(mealId);
  }
}
