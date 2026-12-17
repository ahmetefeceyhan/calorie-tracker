import 'package:material_ui/material_ui.dart';

import '../../core/contracts.dart';
import '../../m5_agent/tools.dart';
import '../../m5_agent/user_interaction.dart';
import '../class_names.dart';

/// Gramaj slider'ı. Varsayılan = `mean_g`; sınırlar = `[lo90_g, hi90_g]`, [SliderWidth.wide] ise genişletilmiş.
/// Kullanıcı slider'a dokunmadan kaydederse etiket `slider_untouched`, oynattıysa `slider_moved` (anchoring önlemi 2).
///
/// TODO(#18): `slider_start` (anchoring önlemi 1), "tarttım" → `weighed`, yenilen oran.
class SliderScreen extends StatefulWidget {
  final GramPosterior posterior;
  final SliderWidth width;
  final ClassNames names;

  const SliderScreen({super.key, required this.posterior, required this.width, required this.names});

  static const saveKey = Key('slider-save');

  /// [SliderWidth.wide] için aralık bu oranlarla genişletilir.
  static const wideLo = 0.5, wideHi = 1.5;

  static (double, double) range(GramPosterior p, SliderWidth w) {
    final (lo, hi) = w == SliderWidth.wide ? (p.lo90G * wideLo, p.hi90G * wideHi) : (p.lo90G, p.hi90G);
    // Ortalama her zaman aralığın içinde olsun (bozuk bir posterior slider'ı çökertmesin).
    return (lo.clamp(1, p.meanG).toDouble(), hi < p.meanG ? p.meanG : hi);
  }

  @override
  State<SliderScreen> createState() => _SliderScreenState();
}

class _SliderScreenState extends State<SliderScreen> {
  late final (double, double) _range = SliderScreen.range(widget.posterior, widget.width);
  late double _grams = widget.posterior.meanG;
  bool _moved = false;

  @override
  Widget build(BuildContext context) {
    final (lo, hi) = _range;
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(title: Text(widget.names.of(widget.posterior.classId))),
      body: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Text('Tabakta yaklaşık ne kadar var?', style: theme.textTheme.titleMedium),
            const SizedBox(height: 24),
            Text('${_grams.round()} g', style: theme.textTheme.displayMedium),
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
            const SizedBox(height: 32),
            FilledButton.icon(
              key: SliderScreen.saveKey,
              icon: const Icon(Icons.check),
              label: const Text('Kaydet'),
              onPressed: () =>
                  Navigator.of(context)
                      .pop(SliderResult(_grams, _moved ? LabelType.sliderMoved : LabelType.sliderUntouched)),
            ),
          ],
        ),
      ),
    );
  }
}
