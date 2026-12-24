import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart' show PreferredBackend;

import 'bootstrap.dart';
import 'm2_geometry/plate_split.dart';
import 'm5_agent/edge_ai_backend.dart';
import 'm5_agent/llm_agent.dart';
import 'm7_app/app.dart';
import 'm7_app/class_names.dart';
import 'm7_app/models/model_downloader.dart';
import 'm7_app/models/model_manifest.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final storage = await openStorage();
  final downloader = ModelDownloader(await modelsDirectory());
  final manifest = await ModelManifest.load(rootBundle);
  ModelSpec? spec(String id) => manifest.models.where((m) => m.id == id).firstOrNull;
  final m1 = spec(ModelIds.classifier) ?? (throw StateError('manifest.json\'da ${ModelIds.classifier} yok'));
  final depth = spec(ModelIds.depth);
  final services = await bootstrap(
    meals: storage.meals,
    states: storage.states,
    models: ModelFiles(
      classifier: downloader.fileFor(m1),
      depth: depth == null ? null : downloader.fileFor(depth).path,
    ),
    splitter: const OpenCvPlateSplitter(),
  );
  final names = await ClassNames.load(rootBundle);
  // Dil modeli (#28): manifest'te varsa bağlanır; inmemişse ya da ayarlardan kapalıysa ajan onu hiç çağırmaz.
  final llmSpec = spec(ModelIds.llm);
  final toolsJson = await rootBundle.loadString('assets/contracts/tools.json');
  final llm = llmSpec == null
      ? null
      : LlmAgent(
          EdgeAiBackend(
            modelPath: downloader.fileFor(llmSpec).path,
            toolsJson: toolsJson,
            // Tablette yüklemeyi 13,8 → 8,5 sn'ye indirdi (#34); GPU açılamazsa motor CPU'ya düşer.
            preferredBackend: PreferredBackend.gpu,
            enabled: () => services.settings.llmEnabled,
          ),
          ToolSchemas.parse(toolsJson),
        );
  // Dil modeli ayarlardan kapalıysa indirilmesi de istenmez.
  final wanted = manifest.models.where((m) => m.required || m.id != ModelIds.llm || services.settings.llmEnabled);
  final missing = [
    for (final m in wanted)
      if (!await downloader.isReady(m)) m,
  ];
  runApp(KaloriApp(services: services, names: names, missingModels: missing, downloader: downloader, llm: llm));
}
