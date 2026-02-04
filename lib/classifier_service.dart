import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;

class ClassifierService {
  Interpreter? _interpreter;
  final List<String> _labels = ['100', '1000', '20', '50', '500', '5000'];
  final int _inputSize = 224;

  Future<void> loadModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/models/currency_denomination_cnn.tflite');
      debugPrint('Model loaded successfully');
    } catch (e) {
      debugPrint('Error loading model: $e');
    }
  }

  Future<Map<String, dynamic>> predict(String imagePath) async {
    if (_interpreter == null) {
      return {'label': 'Error', 'confidence': 0.0, 'message': 'Model not loaded'};
    }

    try {
      // Load and preprocess image
      final File imageFile = File(imagePath);
      final Uint8List bytes = await imageFile.readAsBytes();
      final img.Image? originalImage = img.decodeImage(bytes);

      if (originalImage == null) {
        return {'label': 'Error', 'confidence': 0.0, 'message': 'Could not decode image'};
      }

      // Resize image to 224x224
      final img.Image resizedImage = img.copyResize(originalImage, width: _inputSize, height: _inputSize);

      // Convert image to Float32List and normalize (0-1)
      final input = Float32List(_inputSize * _inputSize * 3);
      var index = 0;
      for (var y = 0; y < _inputSize; y++) {
        for (var x = 0; x < _inputSize; x++) {
          final pixel = resizedImage.getPixel(x, y);
          input[index++] = pixel.r / 255.0;
          input[index++] = pixel.g / 255.0;
          input[index++] = pixel.b / 255.0;
        }
      }

      // Prepare input shape: [1, 224, 224, 3]
      final inputBuffer = input.reshape([1, _inputSize, _inputSize, 3]);

      // Prepare output buffer: [1, 6]
      final outputBuffer = Float32List(6).reshape([1, 6]);

      // Run inference
      _interpreter!.run(inputBuffer, outputBuffer);

      // Process results
      final List<double> results = List<double>.from(outputBuffer[0]);
      int maxIndex = 0;
      double maxConfidence = -1.0;

      for (int i = 0; i < results.length; i++) {
        if (results[i] > maxConfidence) {
          maxConfidence = results[i];
          maxIndex = i;
        }
      }

      return {
        'label': _labels[maxIndex],
        'confidence': maxConfidence,
        'message': 'Success'
      };
    } catch (e) {
      debugPrint('Error during prediction: $e');
      return {'label': 'Error', 'confidence': 0.0, 'message': e.toString()};
    }
  }

  void dispose() {
    _interpreter?.close();
  }
}
