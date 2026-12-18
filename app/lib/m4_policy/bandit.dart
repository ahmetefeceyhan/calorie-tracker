// TODO (H4, Rol C): ml/src/kalori/m4_policy/bandit.py — LinTS portu (QuestionPolicy'yi uygular).
import '../core/contracts.dart';
import '../core/ports.dart';

PolicyAction rulePolicy({
  required double top1Prob,
  required bool plateFound,
  required double posteriorLogStd,
  double autoAcceptConf = 0.85,
  double quickLogLogStd = 0.10,
  double wideLogStd = 0.35,
}) {
  if (top1Prob < autoAcceptConf) return PolicyAction.showTopk;
  if (!plateFound) return PolicyAction.sliderWide;
  if (posteriorLogStd < quickLogLogStd) return PolicyAction.quickLog;
  return posteriorLogStd > wideLogStd ? PolicyAction.sliderWide : PolicyAction.sliderNarrow;
}

/// Bandit hazır olana kadar kullanılan politika. Öğrenmez: [reward] boştur.
class RulePolicy implements QuestionPolicy {
  const RulePolicy();

  @override
  PolicyAction decide(PolicyContext ctx) =>
      rulePolicy(top1Prob: ctx.top1Prob, plateFound: ctx.plateFound, posteriorLogStd: ctx.posteriorLogStd);

  @override
  void reward(PolicyAction action, PolicyContext ctx, double r) {}

  @override
  Map<String, Object?> toJson() => const {'type': 'rules', 'version': 1};

  @override
  void restore(Map<String, Object?> state) {} // öğrenmez, durumu yok
}
