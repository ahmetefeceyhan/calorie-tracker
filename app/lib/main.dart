import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'bootstrap.dart';
import 'm2_geometry/plate_split.dart';
import 'm7_app/app.dart';
import 'm7_app/class_names.dart';
import 'm7_app/models/model_downloader.dart';
import 'm7_app/models/model_manifest.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final storage = await openStorage();
  final services = await bootstrap(meals: storage.meals, states: storage.states, splitter: const OpenCvPlateSplitter());
  final names = await ClassNames.load(rootBundle);
  final downloader = ModelDownloader(await modelsDirectory());
  // Dil modeli ayarlardan kapalıysa indirilmesi de istenmez.
  final wanted = (await ModelManifest.load(rootBundle)).models.where((m) => m.required || services.settings.llmEnabled);
  final missing = [
    for (final m in wanted)
      if (!await downloader.isReady(m)) m,
  ];
  runApp(KaloriApp(services: services, names: names, missingModels: missing, downloader: downloader));
}
