import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:camera/camera.dart';

class ClassifierService {
  Interpreter? _interpreter;
  Interpreter? _yoloInterpreter;
  final List<String> _labels = ['100', '1000', '20', '50', '500', '5000'];
  final int _inputSize = 224;
  final int _yoloInputSize = 1024;

  Future<void> loadModel() async {
    try {
      final options = InterpreterOptions()..threads = 4;
      _interpreter = await Interpreter.fromAsset('assets/models/Retest_currency_denomination_cnn.tflite', options: options);
      _yoloInterpreter = await Interpreter.fromAsset('assets/models/best_final.tflite', options: options);
      debugPrint('Models loaded successfully');
    } catch (e) {
      debugPrint('Error loading model: $e');
    }
  }

  Future<Map<String, dynamic>> predictCameraImage(CameraImage cameraImage) async {
    if (_interpreter == null) {
      return {'label': 'Error', 'confidence': 0.0, 'message': 'Model not loaded'};
    }

    try {
      // Convert and resize CameraImage to img.Image (224x224)
      final img.Image? resizedImage = _convertAndResizeCameraImage(cameraImage, _inputSize);

      if (resizedImage == null) {
        return {'label': 'Error', 'confidence': 0.0, 'message': 'Could not process camera image'};
      }

      return _runInference(resizedImage);
    } catch (e) {
      debugPrint('Error during prediction: $e');
      return {'label': 'Error', 'confidence': 0.0, 'message': e.toString()};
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

      return _runInference(resizedImage);
    } catch (e) {
      debugPrint('Error during prediction: $e');
      return {'label': 'Error', 'confidence': 0.0, 'message': e.toString()};
    }
  }

  Map<String, dynamic> _runInference(img.Image resizedImage) {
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

    if (maxConfidence >= 0.80) {
      if (_labels[maxIndex] == 'Other') {
        return {
          'label': 'Unknown',
          'confidence': maxConfidence,
          'message': 'Detected random object'
        };
      }
      return {
        'label': _labels[maxIndex],
        'confidence': maxConfidence,
        'message': 'Success'
      };
    } else {
      return {
        'label': 'Unknown',
        'confidence': maxConfidence,
        'message': 'Low confidence'
      };
    }
  }

  Future<Map<String, dynamic>> checkUsability(CameraImage cameraImage) async {
    if (_yoloInterpreter == null) {
      return {'isUsable': true, 'message': 'YOLO not loaded'};
    }

    try {
      final img.Image? resizedImage = _convertAndResizeCameraImage(cameraImage, _yoloInputSize);
      if (resizedImage == null) return {'isUsable': true, 'message': 'Resize failed'};

      // Check expected input shape
      final inputTensor = _yoloInterpreter!.getInputTensor(0);
      final inputShape = inputTensor.shape;
      final isNCHW = inputShape.length == 4 && inputShape[1] == 3;

      final input = Float32List(_yoloInputSize * _yoloInputSize * 3);
      
      if (isNCHW) {
        // Format: [1, 3, 640, 640]
        int rIndex = 0;
        int gIndex = _yoloInputSize * _yoloInputSize;
        int bIndex = _yoloInputSize * _yoloInputSize * 2;
        
        for (var y = 0; y < _yoloInputSize; y++) {
          for (var x = 0; x < _yoloInputSize; x++) {
            final pixel = resizedImage.getPixel(x, y);
            input[rIndex++] = pixel.r / 255.0;
            input[gIndex++] = pixel.g / 255.0;
            input[bIndex++] = pixel.b / 255.0;
          }
        }
      } else {
        // Format: [1, 640, 640, 3]
        var index = 0;
        for (var y = 0; y < _yoloInputSize; y++) {
          for (var x = 0; x < _yoloInputSize; x++) {
            final pixel = resizedImage.getPixel(x, y);
            input[index++] = pixel.r / 255.0;
            input[index++] = pixel.g / 255.0;
            input[index++] = pixel.b / 255.0;
          }
        }
      }

      final inputBuffer = input.reshape(inputShape);

      // Dynamic output buffer based on model shape
      final outputTensor = _yoloInterpreter!.getOutputTensor(0);
      final shape = outputTensor.shape; // e.g. [1, 5, 8400] or [1, 8400, 5]
      int totalElements = 1;
      for (int dim in shape) {
        totalElements *= dim;
      }
      
      final outputBuffer = Float32List(totalElements).reshape(shape);
      _yoloInterpreter!.run(inputBuffer, outputBuffer);

      // Parse YOLO output
      // If shape is [1, 5, 8400] -> class score is at index 4
      // If shape is [1, 8400, 5] -> class score is at index 4
      bool isStained = false;
      double maxStainConfidence = 0.0;
      
      if (shape.length == 3) {
        if (shape[1] >= 5 && shape[2] > 100) {
          // Format [1, C, 8400]
          List<List<List<double>>> out = outputBuffer.cast<List<List<double>>>();
          for (int i = 0; i < shape[2]; i++) {
            double conf = out[0][4][i]; // Class 0 (Stain)
            if (conf > maxStainConfidence) maxStainConfidence = conf;
          }
        } else if (shape[2] >= 5 && shape[1] > 100) {
          // Format [1, 8400, C]
          List<List<List<double>>> out = outputBuffer.cast<List<List<double>>>();
          for (int i = 0; i < shape[1]; i++) {
            double conf = out[0][i][4]; // Class 0 (Stain)
            if (conf > maxStainConfidence) maxStainConfidence = conf;
          }
        }
      }

      // Threshold for stain
      if (maxStainConfidence > 0.40) {
        isStained = true;
      }

      return {
        'isUsable': !isStained,
        'confidence': maxStainConfidence,
        'message': isStained ? 'Stain detected' : 'Clean'
      };

    } catch (e) {
      debugPrint('YOLO inference error: $e');
      return {'isUsable': true, 'message': 'Error: $e'};
    }
  }

  Future<Map<String, dynamic>> checkUsabilityFile(String imagePath, String denomination) async {
    if (_yoloInterpreter == null) {
      return {'isUsable': true, 'message': 'YOLO not loaded'};
    }

    try {
      final File imageFile = File(imagePath);
      final Uint8List bytes = await imageFile.readAsBytes();
      final img.Image? originalImage = img.decodeImage(bytes);
      if (originalImage == null) return {'isUsable': true, 'message': 'Decode failed'};
      
      double noteAreaPercentage = 0.5; // Default fallback
      Map<String, dynamic>? noteBox;

      // 1. Letterbox the image to preserve aspect ratio (fixes the "Squish" bug)
      int targetSize = _yoloInputSize;
      int ow = originalImage.width;
      int oh = originalImage.height;
      double scale = targetSize / (ow > oh ? ow : oh);
      int newW = (ow * scale).round();
      int newH = (oh * scale).round();
      
      final img.Image resizedImage = img.copyResize(originalImage, width: newW, height: newH);
      final img.Image paddedImage = img.Image(width: targetSize, height: targetSize);
      img.fill(paddedImage, color: img.ColorRgb8(114, 114, 114)); // YOLO padding color
      int offsetX = (targetSize - newW) ~/ 2;
      int offsetY = (targetSize - newH) ~/ 2;
      img.compositeImage(paddedImage, resizedImage, dstX: offsetX, dstY: offsetY);

      // Check expected input shape
      final inputTensor = _yoloInterpreter!.getInputTensor(0);
      final inputShape = inputTensor.shape;
      final isNCHW = inputShape.length == 4 && inputShape[1] == 3;

      final input = Float32List(_yoloInputSize * _yoloInputSize * 3);
      
      if (isNCHW) {
        int rIndex = 0;
        int gIndex = _yoloInputSize * _yoloInputSize;
        int bIndex = _yoloInputSize * _yoloInputSize * 2;
        
        for (var y = 0; y < _yoloInputSize; y++) {
          for (var x = 0; x < _yoloInputSize; x++) {
            final pixel = paddedImage.getPixel(x, y);
            input[rIndex++] = pixel.r / 255.0;
            input[gIndex++] = pixel.g / 255.0;
            input[bIndex++] = pixel.b / 255.0;
          }
        }
      } else {
        var index = 0;
        for (var y = 0; y < _yoloInputSize; y++) {
          for (var x = 0; x < _yoloInputSize; x++) {
            final pixel = paddedImage.getPixel(x, y);
            input[index++] = pixel.r / 255.0;
            input[index++] = pixel.g / 255.0;
            input[index++] = pixel.b / 255.0;
          }
        }
      }

      final inputBuffer = input.reshape(inputShape);

      final outputTensor = _yoloInterpreter!.getOutputTensor(0);
      final shape = outputTensor.shape;
      int totalElements = 1;
      for (int dim in shape) {
        totalElements *= dim;
      }
      
      final outputBuffer = Float32List(totalElements).reshape(shape);
      _yoloInterpreter!.run(inputBuffer, outputBuffer);

      List<_BoundingBox> stainBoxes = [];
      List<_BoundingBox> noteBoxes = [];
      
      if (shape.length == 3) {
        if (shape[1] >= 5 && shape[2] > 100) {
          List<List<List<double>>> out = outputBuffer.cast<List<List<double>>>();
          for (int i = 0; i < shape[2]; i++) {
            double stainConf = out[0][4][i]; // Class 0 (Stain)
            double noteConf = (shape[1] >= 6) ? out[0][5][i] : 0.0; // Class 1 (Note)
            
            if (stainConf > 0.05) { 
              stainBoxes.add(_BoundingBox(out[0][0][i], out[0][1][i], out[0][2][i], out[0][3][i], stainConf));
            }
            if (noteConf > 0.05) {
              noteBoxes.add(_BoundingBox(out[0][0][i], out[0][1][i], out[0][2][i], out[0][3][i], noteConf));
            }
          }
        } else if (shape[2] >= 5 && shape[1] > 100) {
          List<List<List<double>>> out = outputBuffer.cast<List<List<double>>>();
          for (int i = 0; i < shape[1]; i++) {
            double stainConf = out[0][i][4]; // Class 0 (Stain)
            double noteConf = (shape[2] >= 6) ? out[0][i][5] : 0.0; // Class 1 (Note)
            
            if (stainConf > 0.05) { 
              stainBoxes.add(_BoundingBox(out[0][i][0], out[0][i][1], out[0][i][2], out[0][i][3], stainConf));
            }
            if (noteConf > 0.05) {
              noteBoxes.add(_BoundingBox(out[0][i][0], out[0][i][1], out[0][i][2], out[0][i][3], noteConf));
            }
          }
        }
      }

      // Process best Note Box
      if (noteBoxes.isNotEmpty) {
        noteBoxes.sort((a, b) => b.confidence.compareTo(a.confidence));
        var bestNote = noteBoxes.first;
        if (bestNote.confidence > 0.3) {
          double px = bestNote.x;
          double py = bestNote.y;
          double pw = bestNote.w;
          double ph = bestNote.h;
          
          if (pw <= 1.0 && ph <= 1.0) {
            px *= targetSize; py *= targetSize; pw *= targetSize; ph *= targetSize;
          }
          
          double rx = px - offsetX;
          double ry = py - offsetY;
          double origX = rx / scale;
          double origY = ry / scale;
          double origW = pw / scale;
          double origH = ph / scale;
          
          double normX = origX / ow;
          double normY = origY / oh;
          double normW = origW / ow;
          double normH = origH / oh;
          
          noteBox = {
            'x': normX,
            'y': normY,
            'w': normW,
            'h': normH,
          };
          
          noteAreaPercentage = (normW * normH).clamp(0.1, 1.0);
          debugPrint("YOLO Note: Found note bounds! Confidence=${bestNote.confidence}, Area=$noteAreaPercentage");
        }
      }

      // Sort stains by confidence descending
      stainBoxes.sort((a, b) => b.confidence.compareTo(a.confidence));

      // Non-Maximum Suppression (NMS) to filter duplicates of the same stain
      List<_BoundingBox> finalBoxes = [];
      for (var box in stainBoxes) {

        bool keep = true;
        for (var finalBox in finalBoxes) {
          if (_calculateIoU(box, finalBox) > 0.45) { // 45% overlap threshold
            keep = false;
            break;
          }
        }
        if (keep) {
          finalBoxes.add(box);
        }
      }

      // Sum the area of all distinct stains
      double totalStainArea = 0.0;
      double maxStainConfidence = 0.0;
      List<Map<String, dynamic>> outputBoxes = [];
      
      for (var box in finalBoxes) {
        if (box.confidence > maxStainConfidence) maxStainConfidence = box.confidence;
        
        double px = box.x;
        double py = box.y;
        double pw = box.w;
        double ph = box.h;
        
        // If YOLO returned normalized coordinates, scale them up to paddedImage size first
        if (pw <= 1.0 && ph <= 1.0) {
          px *= targetSize;
          py *= targetSize;
          pw *= targetSize;
          ph *= targetSize;
        }

        // Remove padding offset
        double rx = px - offsetX;
        double ry = py - offsetY;
        
        // Scale back to original image size
        double origX = rx / scale;
        double origY = ry / scale;
        double origW = pw / scale;
        double origH = ph / scale;
        
        // Normalize against original image size (0.0 to 1.0)
        double normX = origX / ow;
        double normY = origY / oh;
        double normW = origW / ow;
        double normH = origH / oh;

        // Check if stain is actually ON the note!
        bool isStainOnNote = false;
        if (noteBox != null) {
          double nx = noteBox!['x'];
          double ny = noteBox!['y'];
          double nw = noteBox!['w'];
          double nh = noteBox!['h'];
          
          double noteMinX = nx - nw / 2;
          double noteMaxX = nx + nw / 2;
          double noteMinY = ny - nh / 2;
          double noteMaxY = ny + nh / 2;
          
          // If the center of the stain is inside the note's bounding box
          if (normX >= noteMinX && normX <= noteMaxX && normY >= noteMinY && normY <= noteMaxY) {
            isStainOnNote = true;
          }
        }

        if (isStainOnNote) {
          outputBoxes.add({'x': normX, 'y': normY, 'w': normW, 'h': normH});
          totalStainArea += (normW * normH); // Area relative to whole image (0.0 to 1.0)
        }
      }

      bool isStained = outputBoxes.isNotEmpty;
      double stainPercentageOfImage = totalStainArea * 100;
      
      // Calculate true percentage relative to the note itself!
      double trueStainPercentage = stainPercentageOfImage / noteAreaPercentage;

      debugPrint("YOLO STATS: Stains Found = ${outputBoxes.length}");
      debugPrint("YOLO STATS: Max Confidence = $maxStainConfidence");
      debugPrint("YOLO STATS: Note Area % of Screen = ${noteAreaPercentage * 100}");
      debugPrint("YOLO STATS: True Stain Area on Note = $trueStainPercentage");

      double threshold = 2.6; // default fallback
      switch (denomination) {
        case '20': threshold = 2.62; break;
        case '50': threshold = 2.52; break;
        case '100': threshold = 2.43; break;
        case '500': threshold = 2.35; break;
        case '1000': threshold = 2.27; break;
        case '5000': threshold = 2.19; break;
        default: threshold = 2.6; break;
      }

      bool isUsable = true;
      if (isStained && trueStainPercentage > threshold) {
        isUsable = false;
      }

      return {
        'isUsable': isUsable,
        'confidence': maxStainConfidence,
        'percentage': trueStainPercentage,
        'message': isStained ? 'Stain detected' : 'Clean',
        'boxes': outputBoxes,
        'noteBox': noteBox,
        'yoloInputSize': _yoloInputSize
      };

    } catch (e) {
      debugPrint('YOLO file inference error: $e');
      return {'isUsable': true, 'message': 'Error: $e'};
    }
  }

  double _calculateIoU(_BoundingBox a, _BoundingBox b) {
    double aMinX = a.x - a.w / 2;
    double aMaxX = a.x + a.w / 2;
    double aMinY = a.y - a.h / 2;
    double aMaxY = a.y + a.h / 2;

    double bMinX = b.x - b.w / 2;
    double bMaxX = b.x + b.w / 2;
    double bMinY = b.y - b.h / 2;
    double bMaxY = b.y + b.h / 2;

    double interMinX = aMinX > bMinX ? aMinX : bMinX;
    double interMaxX = aMaxX < bMaxX ? aMaxX : bMaxX;
    double interMinY = aMinY > bMinY ? aMinY : bMinY;
    double interMaxY = aMaxY < bMaxY ? aMaxY : bMaxY;

    double interWidth = interMaxX - interMinX;
    double interHeight = interMaxY - interMinY;

    if (interWidth <= 0 || interHeight <= 0) return 0.0;

    double interArea = interWidth * interHeight;
    double unionArea = (a.w * a.h) + (b.w * b.h) - interArea;

    return interArea / unionArea;
  }

  img.Image? _convertAndResizeCameraImage(CameraImage image, int targetSize) {
    try {
      if (image.format.group == ImageFormatGroup.yuv420) {
        final width = image.width;
        final height = image.height;
        final uvRowStride = image.planes[1].bytesPerRow;
        final uvPixelStride = image.planes[1].bytesPerPixel ?? 1;
        
        final img.Image imgResult = img.Image(width: targetSize, height: targetSize);
        
        final double ratioX = width / targetSize;
        final double ratioY = height / targetSize;

        for (var y = 0; y < targetSize; y++) {
          final sourceY = (y * ratioY).round().clamp(0, height - 1);
          var pY = sourceY * image.planes[0].bytesPerRow;
          var pUV = (sourceY >> 1) * uvRowStride;
          
          for (var x = 0; x < targetSize; x++) {
            final sourceX = (x * ratioX).round().clamp(0, width - 1);
            var currentPY = pY + sourceX;
            var uvOffset = pUV + (sourceX >> 1) * uvPixelStride;
            
            final yValue = image.planes[0].bytes[currentPY];
            final uValue = image.planes[1].bytes[uvOffset];
            final vValue = image.planes[2].bytes[uvOffset];
            
            var r = (yValue + vValue * 1436 / 1024 - 179).round().clamp(0, 255);
            var g = (yValue - uValue * 46549 / 131072 + 44 - vValue * 93604 / 131072 + 91).round().clamp(0, 255);
            var b = (yValue + uValue * 1814 / 1024 - 227).round().clamp(0, 255);
            
            imgResult.setPixelRgb(x, y, r, g, b);
          }
        }
        return imgResult;
      } else if (image.format.group == ImageFormatGroup.bgra8888) {
        final width = image.width;
        final height = image.height;
        final img.Image imgResult = img.Image(width: targetSize, height: targetSize);
        
        final double ratioX = width / targetSize;
        final double ratioY = height / targetSize;
        
        final bytes = image.planes[0].bytes;
        final rowStride = image.planes[0].bytesPerRow;
        final pixelStride = image.planes[0].bytesPerPixel ?? 4;

        for (var y = 0; y < targetSize; y++) {
          final sourceY = (y * ratioY).round().clamp(0, height - 1);
          final rowOffset = sourceY * rowStride;
          for (var x = 0; x < targetSize; x++) {
            final sourceX = (x * ratioX).round().clamp(0, width - 1);
            final offset = rowOffset + (sourceX * pixelStride);
            
            final b = bytes[offset];
            final g = bytes[offset + 1];
            final r = bytes[offset + 2];
            
            imgResult.setPixelRgb(x, y, r, g, b);
          }
        }
        return imgResult;
      }
    } catch (e) {
      debugPrint('Error converting image: $e');
    }
    return null;
  }

  void dispose() {
    _interpreter?.close();
    _yoloInterpreter?.close();
  }
}

class _BoundingBox {
  final double x, y, w, h, confidence;
  _BoundingBox(this.x, this.y, this.w, this.h, this.confidence);
}
