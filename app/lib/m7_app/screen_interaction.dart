import 'package:material_ui/material_ui.dart';

import '../core/contracts.dart';
import '../m5_agent/tools.dart';
import '../m5_agent/user_interaction.dart';
import 'class_names.dart';
import 'screens/dialogs.dart';
import 'screens/result_screen.dart';
import 'screens/slider_screen.dart';

/// [UserInteraction]'ın ekranlı sürümü: ajan bir soru sorduğunda ilgili ekranı ya da diyaloğu açar.
///
/// Ajan widget ağacının dışında çalıştığı için ekranlar [navigatorKey] üzerinden açılır.
class ScreenInteraction implements UserInteraction {
  final GlobalKey<NavigatorState> navigatorKey;
  final ClassNames names;

  /// Sonuç ekranında gösterilecek fotoğraf; [MealFlow] her öğünde ayarlar.
  String? photoPath;

  ScreenInteraction(this.navigatorKey, {this.names = ClassNames.empty});

  NavigatorState get _nav => navigatorKey.currentState ?? (throw StateError('Navigator henüz kurulmadı'));
  BuildContext get _context => navigatorKey.currentContext!;

  @override
  Future<TopkChoice?> pickClass(List<TopK> options) => _nav.push<TopkChoice>(
    MaterialPageRoute(
      builder: (_) => ResultScreen(photoPath: photoPath, options: options, names: names),
    ),
  );

  @override
  Future<SliderResult?> askGrams(GramPosterior post, SliderWidth width) => _nav.push<SliderResult>(
    MaterialPageRoute(
      builder: (_) => SliderScreen(posterior: post, width: width, names: names),
    ),
  );

  @override
  Future<bool?> confirm(String text) => askConfirm(_context, text);

  @override
  Future<double?> askPlateDiameterCm(double current) => askPlateDiameter(_context, current);

  @override
  Future<String?> askFreeText(String prompt) => askText(_context, title: prompt);
}
