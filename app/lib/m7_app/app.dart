import 'package:material_ui/material_ui.dart';

import '../bootstrap.dart';
import 'class_names.dart';
import 'meal_flow.dart';
import 'photo_capture.dart';
import 'screen_interaction.dart';
import 'screens/camera_screen.dart';

class KaloriApp extends StatefulWidget {
  final AppServices services;
  final ClassNames names;

  /// Testlerde sahte kamera verilir; varsayılan `image_picker`.
  final PhotoCapture? capture;

  const KaloriApp({super.key, required this.services, this.names = ClassNames.empty, this.capture});

  @override
  State<KaloriApp> createState() => _KaloriAppState();
}

class _KaloriAppState extends State<KaloriApp> {
  final _navigatorKey = GlobalKey<NavigatorState>();
  late final _flow = MealFlow(widget.services, ScreenInteraction(_navigatorKey, names: widget.names));
  late final PhotoCapture _capture = widget.capture ?? ImagePickerCapture();

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Kalori Ajanı',
    navigatorKey: _navigatorKey,
    theme: ThemeData(colorSchemeSeed: Colors.teal),
    home: CameraScreen(capture: _capture, flow: _flow, names: widget.names),
  );
}
