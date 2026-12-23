import 'package:material_ui/material_ui.dart';

import '../models/model_downloader.dart';
import '../models/model_manifest.dart';

/// İlk açılışta eksik modelleri indirir. Büyük dosyalar olduğu için kendiliğinden başlamaz: boyut gösterilir,
/// kullanıcı "İndir"e basar. Zorunlu modeller inince devam edilir; isteğe bağlı model (dil modeli) beklenmeden
/// "dil modeli olmadan devam" seçilebilir (LLM'siz mod: her şey durum makinesiyle çalışır).
class ModelDownloadScreen extends StatefulWidget {
  final List<ModelSpec> models;
  final ModelDownloader downloader;
  final VoidCallback onDone;

  const ModelDownloadScreen({super.key, required this.models, required this.downloader, required this.onDone});

  static const downloadKey = Key('models-download');
  static const continueKey = Key('models-continue');

  @override
  State<ModelDownloadScreen> createState() => _ModelDownloadScreenState();
}

enum _Phase { waiting, downloading, ready, failed }

class _ModelDownloadScreenState extends State<ModelDownloadScreen> {
  late final _phase = {for (final m in widget.models) m.id: _Phase.waiting};
  final _progress = <String, double>{};
  final _errors = <String, String>{};
  bool _running = false;

  bool get _requiredReady => widget.models.where((m) => m.required).every((m) => _phase[m.id] == _Phase.ready);
  bool get _allReady => _phase.values.every((p) => p == _Phase.ready);

  @override
  void initState() {
    super.initState();
    _checkExisting();
  }

  Future<void> _checkExisting() async {
    for (final m in widget.models) {
      if (await widget.downloader.isReady(m)) _phase[m.id] = _Phase.ready;
    }
    if (mounted) setState(() {});
  }

  Future<void> _downloadAll() async {
    setState(() => _running = true);
    // Zorunlular önce: dil modeli inerken uygulama kullanılabilir olsun.
    final order = [...widget.models.where((m) => m.required), ...widget.models.where((m) => !m.required)];
    for (final m in order) {
      if (_phase[m.id] == _Phase.ready) continue;
      setState(() {
        _phase[m.id] = _Phase.downloading;
        _progress[m.id] = 0;
        _errors.remove(m.id);
      });
      try {
        await widget.downloader.download(m, onProgress: (v) => setState(() => _progress[m.id] = v));
        setState(() => _phase[m.id] = _Phase.ready);
      } on Exception catch (e) {
        setState(() {
          _phase[m.id] = _Phase.failed;
          _errors[m.id] = '$e';
        });
      }
    }
    if (!mounted) return;
    setState(() => _running = false);
    if (_allReady) widget.onDone();
  }

  static String _mb(int bytes) => '${(bytes / (1024 * 1024)).toStringAsFixed(bytes < 10 << 20 ? 1 : 0)} MB';

  Widget _tile(ModelSpec m) {
    final phase = _phase[m.id]!;
    return ListTile(
      leading: switch (phase) {
        _Phase.ready => const Icon(Icons.check_circle, color: Colors.green),
        _Phase.failed => const Icon(Icons.error_outline, color: Colors.red),
        _Phase.downloading => const Icon(Icons.downloading),
        _Phase.waiting => const Icon(Icons.cloud_download_outlined),
      },
      title: Text('${m.title}${m.required ? '' : ' (isteğe bağlı)'}'),
      subtitle: switch (phase) {
        _Phase.downloading => LinearProgressIndicator(value: _progress[m.id]),
        _Phase.failed => Text(_errors[m.id] ?? 'İndirilemedi'),
        _Phase.ready => const Text('Hazır'),
        _Phase.waiting => Text(_mb(m.bytes)),
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final missing = widget.models.where((m) => _phase[m.id] != _Phase.ready).fold(0, (s, m) => s + m.bytes);
    final failed = _phase.values.contains(_Phase.failed);
    return Scaffold(
      appBar: AppBar(title: const Text('Modeller')),
      body: ListView(
        padding: const EdgeInsets.symmetric(vertical: 16),
        children: [
          const Padding(
            padding: EdgeInsets.symmetric(horizontal: 16),
            child: Text('Tanıma cihazda çalışır; modeller bir kez indirilir. Fotoğraflarınız cihazdan çıkmaz.'),
          ),
          const SizedBox(height: 8),
          for (final m in widget.models) _tile(m),
          const SizedBox(height: 24),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (!_allReady)
                  FilledButton.icon(
                    key: ModelDownloadScreen.downloadKey,
                    icon: Icon(failed ? Icons.refresh : Icons.download),
                    label: Text(failed ? 'Yeniden dene' : 'İndir (${_mb(missing)})'),
                    onPressed: _running ? null : _downloadAll,
                  ),
                const SizedBox(height: 8),
                if (_requiredReady)
                  OutlinedButton(
                    key: ModelDownloadScreen.continueKey,
                    onPressed: widget.onDone,
                    child: Text(_allReady ? 'Devam' : 'İsteğe bağlı modeller olmadan devam et'),
                  ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
