import 'dart:convert';

import 'package:material_ui/material_ui.dart';

import '../../core/contracts.dart';
import '../../core/services.dart';
import '../../data/export.dart';
import '../backup_io.dart';
import 'dialogs.dart';

/// Ayarlar: tabak çapı, dil modeli aç/kapa, yedekle, yedekten geri yükle, verileri sil.
class SettingsScreen extends StatefulWidget {
  final AppServices services;
  final BackupIO io;
  final DateTime Function() now;

  const SettingsScreen({
    super.key,
    required this.services,
    this.io = const PlatformBackupIO(),
    this.now = DateTime.now,
  });

  static const exportKey = Key('settings-export');
  static const importKey = Key('settings-import');
  static const deleteKey = Key('settings-delete');
  static const plateKey = Key('settings-plate');
  static const llmKey = Key('settings-llm');
  static const licensesKey = Key('settings-licenses');

  /// Kodun değil, veri ve modellerin lisansları (`docs/LISANSLAR.md`); paket lisanslarının üstünde gösterilir.
  static const dataLicenses =
      'Kod: MIT. Yemek tanıma: SigLIP2 (Apache-2.0), TurkishFoods-25 ile eğitildi. '
      'Porsiyon öncülü: Food Portion Benchmark (ISSAI, CC BY-NC 4.0) ve Nutrition5k (Google, CC BY 4.0); '
      'ticari kullanıma kapalıdır. Derinlik: Depth Anything V2 Small (Apache-2.0). '
      'Besin değerleri: USDA FoodData Central (kamu malı). Dil modeli: Gemma Kullanım Şartları.';

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final _data = DataExport(widget.services.meals, widget.services.states, now: widget.now);
  bool _busy = false;

  Future<void> _run(Future<String?> Function() action) async {
    setState(() => _busy = true);
    final messenger = ScaffoldMessenger.of(context);
    try {
      final msg = await action();
      if (msg != null) _show(messenger, msg);
    } on FormatException catch (e) {
      _show(messenger, 'Yedek okunamadı: ${e.message}');
    } on Exception catch (e) {
      _show(messenger, 'Bir sorun oldu: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  // Yeni mesaj eskisinin bitmesini beklemesin.
  static void _show(ScaffoldMessengerState m, String text) => m
    ..hideCurrentSnackBar()
    ..showSnackBar(SnackBar(content: Text(text)));

  Future<String?> _export() async {
    final data = await _data.export();
    final d = widget.now();
    final name = 'kalori-yedek-${localMinute(d).substring(0, 10)}.json';
    await widget.io.share(name, const JsonEncoder.withIndent(' ').convert(data));
    return null;
  }

  Future<String?> _import() async {
    final text = await widget.io.pickJson();
    if (text == null) return null;
    final Object? json;
    try {
      json = jsonDecode(text);
    } on FormatException {
      throw const FormatException('JSON değil');
    }
    if (json is! Map<String, dynamic>) throw const FormatException('JSON nesnesi değil');
    final res = await _data.import(json);
    await widget.services.restoreModels();
    return '${res.meals} öğün geri yüklendi';
  }

  Future<void> _editPlate() async {
    final s = widget.services.settings;
    final cm = await askPlateDiameter(context, s.plateDiameterCm);
    if (cm == null || cm == s.plateDiameterCm) return;
    setState(() {
      s
        ..plateDiameterCm = cm
        ..diameterSource = DiameterSource.userSetting;
    });
    await widget.services.saveSettings();
  }

  Future<void> _setLlm(bool on) async {
    setState(() => widget.services.settings.llmEnabled = on);
    await widget.services.saveSettings();
  }

  static String _cm(double v) => v == v.roundToDouble() ? '${v.round()} cm' : '${v.toStringAsFixed(1)} cm';

  /// Onay diyaloğu, ilerleme çubuğu başlamadan sorulur.
  Future<void> _confirmDelete() async {
    final ok = await showDialog<bool>(
      context: context,
      builder: (c) => AlertDialog(
        title: const Text('Bütün veriler silinsin mi?'),
        content: const Text(
          'Öğün günlüğü, kişisel model ve ayarlar silinir. Geri alınamaz; önce yedek almanız önerilir.',
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Vazgeç')),
          FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Sil')),
        ],
      ),
    );
    if (ok == true) await _run(_delete);
  }

  Future<String?> _delete() async {
    await _data.deleteAll();
    // Canlı modeller de sıfırlansın: tanınmayan durum = sıfırdan başla (ports.dart → restore).
    widget.services.portion.restore(const {});
    widget.services.policy.restore(const {});
    setState(() => widget.services.settings.restore(null));
    return 'Veriler silindi';
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Ayarlar')),
    body: AbsorbPointer(
      absorbing: _busy,
      child: ListView(
        children: [
          if (_busy) const LinearProgressIndicator(),
          ListTile(
            key: SettingsScreen.plateKey,
            leading: const Icon(Icons.circle_outlined),
            title: const Text('Tabak çapı'),
            subtitle: Text('${_cm(widget.services.settings.plateDiameterCm)} · gramaj tahmini bu ölçüye göre yapılır'),
            onTap: _editPlate,
          ),
          SwitchListTile(
            key: SettingsScreen.llmKey,
            secondary: const Icon(Icons.chat_bubble_outline),
            title: const Text('Dil modeli'),
            subtitle: const Text('Yazarak öğün girmek için (ör. "yarısını yedim"). Kapalıyken uygulama tam çalışır.'),
            value: widget.services.settings.llmEnabled,
            onChanged: _setLlm,
          ),
          const Divider(),
          const ListTile(title: Text('Veriler'), subtitle: Text('Hiçbir veri cihazdan siz paylaşmadan çıkmaz.')),
          ListTile(
            key: SettingsScreen.exportKey,
            leading: const Icon(Icons.upload_file),
            title: const Text('Yedekle'),
            subtitle: const Text('Öğünler ve kişisel model tek bir JSON dosyasına'),
            onTap: () => _run(_export),
          ),
          ListTile(
            key: SettingsScreen.importKey,
            leading: const Icon(Icons.download),
            title: const Text('Yedekten geri yükle'),
            subtitle: const Text('Aynı kimlikli öğünlerin üzerine yazılır'),
            onTap: () => _run(_import),
          ),
          ListTile(
            key: SettingsScreen.deleteKey,
            leading: const Icon(Icons.delete_forever),
            title: const Text('Bütün verileri sil'),
            onTap: _confirmDelete,
          ),
          const Divider(),
          ListTile(
            key: SettingsScreen.licensesKey,
            leading: const Icon(Icons.gavel_outlined),
            title: const Text('Lisanslar'),
            subtitle: const Text('Veri, model ve paket lisansları'),
            onTap: () => showLicensePage(
              context: context,
              applicationName: 'Kalori Ajanı',
              applicationLegalese: SettingsScreen.dataLicenses,
            ),
          ),
        ],
      ),
    ),
  );
}
