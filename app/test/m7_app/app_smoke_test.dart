import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:kalori_ajan/bootstrap.dart';
import 'package:kalori_ajan/m5_agent/llm_agent.dart';
import 'package:kalori_ajan/m7_app/app.dart';
import 'package:kalori_ajan/m7_app/screens/camera_screen.dart';

void main() {
  testWidgets('uygulama sahte modüllerle açılır ve kamera ekranını gösterir', (tester) async {
    final services = await bootstrap();
    await tester.pumpWidget(KaloriApp(services: services));
    expect(find.byType(CameraScreen), findsOneWidget);
  });

  testWidgets('işletim sistemi bellek uyarısı → dil modeli bırakılır, ajan durum makinesiyle sürer (#34)', (
    tester,
  ) async {
    final services = await bootstrap();
    final backend = _Backend();
    final llm = LlmAgent(backend, ToolSchemas.parse(File('../contracts/tools.json').readAsStringSync()));
    await tester.pumpWidget(KaloriApp(services: services, llm: llm));
    await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
      SystemChannels.system.name,
      SystemChannels.system.codec.encodeMessage({'type': 'memoryPressure'}),
      (_) {},
    );
    await tester.pump();
    expect(llm.disabled, isTrue);
    expect(backend.closed, isTrue);
  });
}

class _Backend implements LlmBackend {
  bool closed = false;

  @override
  bool get isReady => true;

  @override
  Future<List<RawToolCall>> generate(String contextLine, String userText) async => const [];

  @override
  Future<void> close() async => closed = true;
}
