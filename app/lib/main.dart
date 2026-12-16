import 'package:flutter/widgets.dart';

import 'bootstrap.dart';
import 'm7_app/app.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final services = await bootstrap();
  runApp(KaloriApp(services: services));
}
