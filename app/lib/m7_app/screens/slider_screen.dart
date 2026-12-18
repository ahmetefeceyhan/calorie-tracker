import 'package:material_ui/material_ui.dart';

import '../../core/contracts.dart';
import '../../m5_agent/tools.dart';
import '../../m5_agent/user_interaction.dart';
import '../class_names.dart';
import 'dialogs.dart';

/// Gramaj slider'ı. Sınırlar = `[lo90_g, hi90_g]`, [SliderWidth.wide] ise genişletilmiş.
///
/// Anchoring önlemleri (docs/rapor/06):
/// 1. `slider_start == class_prior`: model tahmini GÖSTERİLMEZ; slider aralığın ortasından, sayı gizli başlar ve
///    kullanıcı kaydırmadan kaydedemez. Böylece bazı etiketler modelin tahmininden etkilenmemiş olur.
///    (Aralığın ortası, `mean_g`'den farklıdır: `mean_g` log ölçekte orta noktadır.)
/// 2. Dokunmadan kaydedilen etiket `slider_untouched`, oynatılan `slider_moved`.
/// 3. "Tarttım" → kullanıcı gramı yazar → `weighed` (M3 en güçlü etiket olarak kullanır).
///
/// Yenilen oran (Hepsi / ¾ / ½ / ¼) ayrıca seçilir: M3 tabaktaki miktarı öğrenir, günlüğe yenilen miktar yazılır.
class SliderScreen extends StatefulWidget {
  final GramPosterior posterior;
  final SliderWidth width;
  final ClassNames names;

  const SliderScreen({super.key, required this.posterior, required this.width, required this.names});

  static const saveKey = Key('slider-save');
  static const weighedKey = Key('slider-weighed');
  static Key fractionKey(double f) => Key('slider-fraction-$f');

  /// [SliderWidth.wide] için aralık bu oranlarla genişletilir.
  static const wideLo = 0.5, wideHi = 1.5;
  static const fractions = [1.0, 0.75, 0.5, 0.25];

  static (double, double) range(GramPosterior p, SliderWidth w) {
    final (lo, hi) = w == SliderWidth.wide ? (p.lo90G * wideLo, p.hi90G * wideHi) : (p.lo90G, p.hi90G);
    // Ortalama her zaman aralığın içinde olsun (bozuk bir posterior slider'ı çökertmesin).
    return (lo.clamp(1, p.meanG).toDouble(), hi < p.meanG ? p.meanG : hi);
  }

  /// Slider'ın başlangıç noktası ve tahminin gösterilip gösterilmediği.
  static (double, bool) start(GramPosterior p, SliderWidth w) {
    final (lo, hi) = range(p, w);
    return p.sliderStart == SliderStart.classPrior ? ((lo + hi) / 2, false) : (p.meanG, true);
  }

  @override
  State<SliderScreen> createState() => _SliderScreenState();
}

class _SliderScreenState extends State<SliderScreen> {
  late final (double, double) _range = SliderScreen.range(widget.posterior, widget.width);
  late final (double, bool) _start = SliderScreen.start(widget.posterior, widget.width);
  late double _grams = _start.$1;
  bool _moved = false;
  double _fraction = 1;

  bool get _blind => !_start.$2 && !_moved;

  void _done(double grams, LabelType label) =>
      Navigator.of(context).pop(SliderResult(grams, label, eatenFraction: _fraction));

  Future<void> _weighed() async {
    final s = await askText(context, title: 'Tartıda kaç gram?', hint: 'ör. 245', number: true, validate: _gramError);
    if (s != null && mounted) _done(parseGrams(s)!, LabelType.weighed);
  }

  static String? _gramError(String v) => parseGrams(v) == null ? '1 ile 3000 arasında bir sayı girin' : null;

  @override
  Widget build(BuildContext context) {
    final (lo, hi) = _range;
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: Text(widget.names.of(widget.posterior.classId))),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          Text('Tabakta yaklaşık ne kadar var?', style: theme.textTheme.titleMedium, textAlign: TextAlign.center),
          const SizedBox(height: 24),
          Text(
            _blind ? 'Kaydırarak seçin' : '${_grams.round()} g',
            style: _blind ? theme.textTheme.headlineSmall : theme.textTheme.displayMedium,
            textAlign: TextAlign.center,
          ),
          Slider(
            value: _grams,
            min: lo,
            max: hi,
            onChanged: (v) => setState(() {
              _grams = v;
              _moved = true;
            }),
          ),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [Text('${lo.round()} g'), Text('${hi.round()} g')],
          ),
          const SizedBox(height: 24),
          Text('Ne kadarını yediniz?', style: theme.textTheme.titleSmall, textAlign: TextAlign.center),
          const SizedBox(height: 8),
          Wrap(
            alignment: WrapAlignment.center,
            spacing: 8,
            children: [
              for (final f in SliderScreen.fractions)
                ChoiceChip(
                  key: SliderScreen.fractionKey(f),
                  label: Text(_fractionLabel(f)),
                  selected: _fraction == f,
                  onSelected: (_) => setState(() => _fraction = f),
                ),
            ],
          ),
          const SizedBox(height: 32),
          FilledButton.icon(
            key: SliderScreen.saveKey,
            icon: const Icon(Icons.check),
            label: const Text('Kaydet'),
            onPressed: _blind ? null : () => _done(_grams, _moved ? LabelType.sliderMoved : LabelType.sliderUntouched),
          ),
          const SizedBox(height: 8),
          TextButton.icon(
            key: SliderScreen.weighedKey,
            icon: const Icon(Icons.scale_outlined),
            label: const Text('Tarttım, gramı yazacağım'),
            onPressed: _weighed,
          ),
        ],
      ),
    );
  }

  static String _fractionLabel(double f) => switch (f) {
    1.0 => 'Hepsi',
    0.75 => '¾',
    0.5 => '½',
    0.25 => '¼',
    _ => '%${(f * 100).round()}',
  };
}
