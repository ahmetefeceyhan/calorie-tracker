import 'package:material_ui/material_ui.dart';

import '../../core/contracts.dart';
import '../../data/meal_repository.dart';
import '../class_names.dart';
import 'dialogs.dart';

/// Bir günün toplamı. Sabit tanım (MVP ölçütü 3): o günün yerel saatine düşen öğünlerin besinlerinin düz toplamı.
class DayTotals {
  final double kcal, proteinG, carbG, fatG;
  const DayTotals({this.kcal = 0, this.proteinG = 0, this.carbG = 0, this.fatG = 0});

  static DayTotals of(Iterable<MealLog> meals) => meals.fold(
    const DayTotals(),
    (t, m) => DayTotals(
      kcal: t.kcal + m.nutrition.kcal,
      proteinG: t.proteinG + m.nutrition.proteinG,
      carbG: t.carbG + m.nutrition.carbG,
      fatG: t.fatG + m.nutrition.fatG,
    ),
  );
}

/// [day]'in yerel takvim gününe düşen öğünler, saat sırasıyla.
List<MealLog> mealsOn(Iterable<MealLog> meals, DateTime day) {
  final start = DateTime(day.year, day.month, day.day);
  final end = DateTime(day.year, day.month, day.day + 1);
  return meals.where((m) {
    final t = m.timestamp.toLocal();
    return !t.isBefore(start) && t.isBefore(end);
  }).toList()..sort((a, b) => a.timestamp.compareTo(b.timestamp));
}

/// Günlük: seçili günün öğünleri ve toplamları; öğün silinebilir, günler arasında gezilebilir.
class LogScreen extends StatefulWidget {
  final MealRepository meals;
  final ClassNames names;
  final DateTime Function() now;

  const LogScreen({super.key, required this.meals, this.names = ClassNames.empty, this.now = DateTime.now});

  static const prevKey = Key('log-prev');
  static const nextKey = Key('log-next');
  static const totalsKey = Key('log-totals');
  static Key deleteKey(String id) => Key('log-delete-$id');

  @override
  State<LogScreen> createState() => _LogScreenState();
}

class _LogScreenState extends State<LogScreen> {
  late DateTime _day = widget.now();
  List<MealLog>? _meals;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    final all = await widget.meals.all();
    if (mounted) setState(() => _meals = mealsOn(all, _day));
  }

  void _shift(int days) {
    _day = DateTime(_day.year, _day.month, _day.day + days);
    _load();
  }

  bool get _isToday {
    final n = widget.now();
    return _day.year == n.year && _day.month == n.month && _day.day == n.day;
  }

  String _name(MealLog m) => m.classId != null ? widget.names.of(m.classId!) : m.freeTextName ?? 'Öğün';

  Future<void> _delete(MealLog m) async {
    final ok = await askConfirm(context, '${_name(m)} silinsin mi?');
    if (ok != true) return;
    await widget.meals.delete(m.id);
    await _load();
  }

  static String _two(int v) => v.toString().padLeft(2, '0');
  static const _months = [
    'Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', //
    'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık',
  ];

  @override
  Widget build(BuildContext context) {
    final meals = _meals;
    return Scaffold(
      appBar: AppBar(title: const Text('Günlük')),
      body: Column(
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              IconButton(
                key: LogScreen.prevKey,
                tooltip: 'Önceki gün',
                icon: const Icon(Icons.chevron_left),
                onPressed: () => _shift(-1),
              ),
              Text(
                _isToday ? 'Bugün' : '${_day.day} ${_months[_day.month - 1]} ${_day.year}',
                style: Theme.of(context).textTheme.titleMedium,
              ),
              IconButton(
                key: LogScreen.nextKey,
                tooltip: 'Sonraki gün',
                icon: const Icon(Icons.chevron_right),
                onPressed: _isToday ? null : () => _shift(1),
              ),
            ],
          ),
          if (meals == null)
            const Expanded(child: Center(child: CircularProgressIndicator()))
          else ...[
            _Totals(DayTotals.of(meals)),
            const Divider(height: 1),
            Expanded(
              child: meals.isEmpty
                  ? const Center(child: Text('Bu gün için kayıt yok.'))
                  : ListView(
                      children: [
                        for (final m in meals)
                          ListTile(
                            leading: Text('${_two(m.timestamp.toLocal().hour)}:${_two(m.timestamp.toLocal().minute)}'),
                            title: Text(_name(m)),
                            subtitle: Text('${m.grams.round()} g · ${m.nutrition.kcal.round()} kcal'),
                            trailing: IconButton(
                              key: LogScreen.deleteKey(m.id),
                              tooltip: 'Sil',
                              icon: const Icon(Icons.delete_outline),
                              onPressed: () => _delete(m),
                            ),
                          ),
                      ],
                    ),
            ),
          ],
        ],
      ),
    );
  }
}

class _Totals extends StatelessWidget {
  final DayTotals t;
  const _Totals(this.t);

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    Widget cell(String label, double v, String unit) => Column(
      children: [
        Text('${v.round()} $unit', style: theme.textTheme.titleMedium),
        Text(label, style: theme.textTheme.bodySmall),
      ],
    );
    return Padding(
      key: LogScreen.totalsKey,
      padding: const EdgeInsets.symmetric(vertical: 12),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceEvenly,
        children: [
          cell('Enerji', t.kcal, 'kcal'),
          cell('Protein', t.proteinG, 'g'),
          cell('Karb.', t.carbG, 'g'),
          cell('Yağ', t.fatG, 'g'),
        ],
      ),
    );
  }
}
