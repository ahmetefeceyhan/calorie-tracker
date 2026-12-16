import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/m7_app/app.dart';
import 'package:kalori_ajan/m7_app/screens/camera_screen.dart';

void main() {
  testWidgets('uygulama sahte modüllerle açılır ve kamera ekranını gösterir', (tester) async {
    final services = await bootstrap();
    await tester.pumpWidget(KaloriApp(services: services));
    expect(find.byType(CameraScreen), findsOneWidget);
  });
}
