// This is a basic Flutter widget test.
// Since this app requires camera hardware, we'll create a simple test
// that verifies the app can be instantiated.

import 'package:flutter_test/flutter_test.dart';
import 'package:camera/camera.dart';
import 'package:currency_note_app/main.dart';

void main() {
  testWidgets('App instantiation test', (WidgetTester tester) async {
    // Create a mock camera description for testing
    const camera = CameraDescription(
      name: 'test_camera',
      lensDirection: CameraLensDirection.back,
      sensorOrientation: 0,
    );

    // Build our app and trigger a frame.
    // Note: Camera functionality won't work in tests without mocking
    await tester.pumpWidget(const CurrencyNoteApp(camera: camera));

    // Verify that the app builds without errors
    expect(find.byType(CurrencyNoteApp), findsOneWidget);
  });
}
