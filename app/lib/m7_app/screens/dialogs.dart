import 'package:material_ui/material_ui.dart';

/// Ajanın kısa soruları için diyaloglar. Hepsi iptalde null döner.

Future<bool?> askConfirm(BuildContext context, String text) => showDialog<bool>(
  context: context,
  builder: (c) => AlertDialog(
    content: Text(text),
    actions: [
      TextButton(onPressed: () => Navigator.pop(c, false), child: const Text('Hayır, düzelteyim')),
      FilledButton(onPressed: () => Navigator.pop(c, true), child: const Text('Evet')),
    ],
  ),
);

Future<String?> askText(
  BuildContext context, {
  required String title,
  String? hint,
  bool number = false,
  String? Function(String)? validate,
}) => showDialog<String>(
  context: context,
  builder: (_) => _TextDialog(title: title, hint: hint, number: number, validate: validate),
);

/// Tabak çapı (cm). Geçerli aralık 10–40 cm.
Future<double?> askPlateDiameter(BuildContext context, double current) async {
  final s = await showDialog<String>(
    context: context,
    builder: (_) => _TextDialog(
      title: 'Tabağın çapı kaç cm?',
      hint: 'ör. 26',
      initial: current.toStringAsFixed(0),
      number: true,
      validate: (v) {
        final d = parseCm(v);
        return d == null ? '10 ile 40 arasında bir sayı girin' : null;
      },
    ),
  );
  return s == null ? null : parseCm(s);
}

/// Tartı değeri: "245", "245,5" → g; 1–3000 dışıysa null.
double? parseGrams(String s) {
  final d = double.tryParse(s.trim().replaceAll(',', '.'));
  return d != null && d >= 1 && d <= 3000 ? d : null;
}

/// "26", "26,5", "26.5" → cm; aralık dışıysa null.
double? parseCm(String s) {
  final d = double.tryParse(s.trim().replaceAll(',', '.'));
  return d != null && d >= 10 && d <= 40 ? d : null;
}

class _TextDialog extends StatefulWidget {
  final String title;
  final String? hint, initial;
  final bool number;
  final String? Function(String)? validate;
  const _TextDialog({required this.title, this.hint, this.initial, this.number = false, this.validate});

  @override
  State<_TextDialog> createState() => _TextDialogState();
}

class _TextDialogState extends State<_TextDialog> {
  late final _c = TextEditingController(text: widget.initial);
  String? _error;

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  void _submit() {
    final v = _c.text.trim();
    final error = v.isEmpty ? 'Boş bırakılamaz' : widget.validate?.call(v);
    if (error != null) return setState(() => _error = error);
    Navigator.pop(context, v);
  }

  @override
  Widget build(BuildContext context) => AlertDialog(
    title: Text(widget.title),
    content: TextField(
      controller: _c,
      autofocus: true,
      keyboardType: widget.number ? const TextInputType.numberWithOptions(decimal: true) : TextInputType.text,
      decoration: InputDecoration(hintText: widget.hint, errorText: _error),
      onSubmitted: (_) => _submit(),
    ),
    actions: [
      TextButton(onPressed: () => Navigator.pop(context), child: const Text('Vazgeç')),
      FilledButton(onPressed: _submit, child: const Text('Tamam')),
    ],
  );
}
