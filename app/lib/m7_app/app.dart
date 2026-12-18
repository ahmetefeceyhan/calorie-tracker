import 'package:material_ui/material_ui.dart';

import '../bootstrap.dart';
import 'class_names.dart';
import 'meal_flow.dart';
import 'models/model_downloader.dart';
import 'models/model_manifest.dart';
import 'photo_capture.dart';
import 'screen_interaction.dart';
import 'screens/camera_screen.dart';
import 'screens/model_download_screen.dart';

class KaloriApp extends StatefulWidget {
  final AppServices services;
  final ClassNames names;

  /// Testlerde sahte kamera verilir; varsayılan `image_picker`.
  final PhotoCapture? capture;

  /// Eksik modeller ([missingModels]) varsa önce indirme ekranı açılır.
  final List<ModelSpec> missingModels;
  final ModelDownloader? downloader;

  const KaloriApp({
    super.key,
    required this.services,
    this.names = ClassNames.empty,
    this.capture,
    this.missingModels = const [],
    this.downloader,
  }) : assert(missingModels.length == 0 || downloader != null, 'eksik model varsa downloader gerekli');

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
    home: widget.missingModels.isEmpty
        ? _camera()
        : ModelDownloadScreen(
            models: widget.missingModels,
            downloader: widget.downloader!,
            onDone: () =>
                _navigatorKey.currentState!.pushReplacement(MaterialPageRoute<void>(builder: (_) => _camera())),
          ),
  );

  Widget _camera() => CameraScreen(capture: _capture, flow: _flow, names: widget.names);
}
