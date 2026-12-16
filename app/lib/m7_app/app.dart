import 'package:material_ui/material_ui.dart';

import '../bootstrap.dart';
import 'screens/camera_screen.dart';

class KaloriApp extends StatelessWidget {
  final AppServices services;
  const KaloriApp({super.key, required this.services});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Kalori Ajanı',
    theme: ThemeData(colorSchemeSeed: Colors.teal),
    home: const CameraScreen(),
  );
}
