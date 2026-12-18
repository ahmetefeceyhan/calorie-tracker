import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'bootstrap.dart';
import 'm7_app/app.dart';
import 'm7_app/class_names.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final storage = await openStorage();
  final services = await bootstrap(meals: storage.meals, states: storage.states);
  final names = await ClassNames.load(rootBundle);
  runApp(KaloriApp(services: services, names: names));
}
