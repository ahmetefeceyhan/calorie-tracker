import 'package:material_ui/material_ui.dart';

import '../../core/contracts.dart';
import '../class_names.dart';
import '../meal_flow.dart';
import '../photo_capture.dart';
import 'log_screen.dart';
import 'settings_screen.dart';

/// Ana ekran: fotoğraf çek ya da galeriden seç → ajan çalışır → öğün kaydedilince özet gösterilir.
class CameraScreen extends StatefulWidget {
  final PhotoCapture capture;
  final MealFlow flow;
  final ClassNames names;

  const CameraScreen({super.key, required this.capture, required this.flow, this.names = ClassNames.empty});

  static const cameraKey = Key('camera-take');
  static const thinkingKey = Key('camera-thinking');
  static const galleryKey = Key('camera-gallery');
  static const settingsKey = Key('camera-settings');
  static const logKey = Key('camera-log');

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  bool _busy = false;

  Future<void> _start(PhotoOrigin origin) async {
    setState(() => _busy = true);
    final messenger = ScaffoldMessenger.of(context);
    try {
      final path = await widget.capture.capture(origin);
      if (path == null) return; // kullanıcı kameradan/galeriden vazgeçti
      final meals = await widget.flow.runPhoto(path);
      final text = meals.isEmpty ? 'Kaydedilmedi.' : meals.map(_summary).join('\n');
      messenger.showSnackBar(SnackBar(content: Text(text)));
    } on Exception catch (e) {
      messenger.showSnackBar(SnackBar(content: Text('Bir sorun oldu: $e')));
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  String _summary(MealLog m) {
    final name = m.classId != null ? widget.names.of(m.classId!) : m.freeTextName ?? 'Öğün';
    return '$name · ${m.grams.round()} g · ${m.nutrition.kcal.round()} kcal kaydedildi';
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      title: const Text('Kalori Ajanı'),
      actions: [
        IconButton(
          key: CameraScreen.logKey,
          tooltip: 'Günlük',
          icon: const Icon(Icons.calendar_today_outlined),
          onPressed: () => Navigator.of(context).push(
            MaterialPageRoute<void>(
              builder: (_) => LogScreen(meals: widget.flow.services.meals, names: widget.names),
            ),
          ),
        ),
        IconButton(
          key: CameraScreen.settingsKey,
          tooltip: 'Ayarlar',
          icon: const Icon(Icons.settings_outlined),
          onPressed: () =>
              Navigator.of(context)
                  .push(MaterialPageRoute<void>(builder: (_) => SettingsScreen(services: widget.flow.services))),
        ),
      ],
    ),
    body: Center(
      child: _busy
          ? Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const CircularProgressIndicator(),
                ValueListenableBuilder(
                  valueListenable: widget.flow.thinking,
                  builder: (_, thinking, _) => thinking
                      ? const Padding(
                          padding: EdgeInsets.only(top: 16),
                          child: Text('Düşünüyorum…', key: CameraScreen.thinkingKey),
                        )
                      : const SizedBox.shrink(),
                ),
              ],
            )
          : Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const Icon(Icons.restaurant, size: 72),
                const SizedBox(height: 16),
                const Text('Tabağın fotoğrafını çek; gerisini ajan sorar.'),
                const SizedBox(height: 32),
                FilledButton.icon(
                  key: CameraScreen.cameraKey,
                  icon: const Icon(Icons.photo_camera),
                  label: const Text('Fotoğraf çek'),
                  onPressed: () => _start(PhotoOrigin.camera),
                ),
                const SizedBox(height: 12),
                OutlinedButton.icon(
                  key: CameraScreen.galleryKey,
                  icon: const Icon(Icons.photo_library_outlined),
                  label: const Text('Galeriden seç'),
                  onPressed: () => _start(PhotoOrigin.gallery),
                ),
              ],
            ),
    ),
  );
}
