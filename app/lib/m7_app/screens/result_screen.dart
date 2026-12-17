import 'dart:io';

import 'package:material_ui/material_ui.dart';

import '../../core/contracts.dart';
import '../../m5_agent/tools.dart';
import '../class_names.dart';
import 'dialogs.dart';

/// Sonuç ekranı: fotoğraf + top-k çipleri + "Hiçbiri" (serbest metin).
///
/// Ajanın `show_topk` aracı bunu açar. Seçim [TopkChoice] olarak geri döner; geri tuşu = iptal (null).
class ResultScreen extends StatelessWidget {
  final String? photoPath;
  final List<TopK> options;
  final ClassNames names;

  const ResultScreen({super.key, required this.photoPath, required this.options, required this.names});

  static const noneKey = Key('result-none');
  static Key chipKey(int classId) => Key('result-class-$classId');

  Future<void> _none(BuildContext context) async {
    final text = await askText(context, title: 'Bu yemek ne?', hint: 'ör. mercimek köftesi');
    if (text != null && context.mounted) Navigator.of(context).pop<TopkChoice>((classId: null, freeText: text));
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: const Text('Bu hangisi?')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          if (photoPath != null)
            ClipRRect(
              borderRadius: BorderRadius.circular(12),
              // Çipler küçük ekranlarda da kaydırmadan görünsün diye fotoğrafın yüksekliği sınırlı.
              child: SizedBox(
                height: 220,
                child: Image.file(
                  File(photoPath!),
                  fit: BoxFit.cover,
                  errorBuilder: (_, _, _) => const ColoredBox(
                    color: Colors.black12,
                    child: Center(child: Icon(Icons.image_not_supported_outlined, size: 48)),
                  ),
                ),
              ),
            ),
          const SizedBox(height: 16),
          Text('En olası tahminler', style: theme.textTheme.titleMedium),
          const SizedBox(height: 8),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              for (final o in options)
                ActionChip(
                  key: chipKey(o.classId),
                  avatar: CircleAvatar(child: Text('${(o.prob * 100).round()}', textScaler: TextScaler.noScaling)),
                  label: Text(names.of(o.classId)),
                  onPressed: () => Navigator.of(context).pop<TopkChoice>((classId: o.classId, freeText: null)),
                ),
              ActionChip(
                key: noneKey,
                avatar: const Icon(Icons.edit_outlined),
                label: const Text('Hiçbiri'),
                onPressed: () => _none(context),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Text('Çipteki sayı modelin güveni (%).', style: theme.textTheme.bodySmall),
        ],
      ),
    );
  }
}
