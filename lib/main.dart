import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:camera/camera.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:path_provider/path_provider.dart';
import 'package:path/path.dart' as path;
import 'dart:io';
import 'dart:async';
import 'package:currency_note_app/classifier_service.dart';
import 'package:perfect_volume_control/perfect_volume_control.dart';
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';
import 'package:google_mlkit_commons/google_mlkit_commons.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  
  // Get available cameras
  final cameras = await availableCameras();
  
  // Get the rear camera (first camera is usually rear)
  final rearCamera = cameras.firstWhere(
    (camera) => camera.lensDirection == CameraLensDirection.back,
    orElse: () => cameras.first,
  );
  
  runApp(CurrencyNoteApp(camera: rearCamera));
}

class CurrencyNoteApp extends StatelessWidget {
  final CameraDescription camera;
  
  const CurrencyNoteApp({super.key, required this.camera});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Currency Note Camera',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        primarySwatch: Colors.blue,
        scaffoldBackgroundColor: Colors.black,
        colorScheme: ColorScheme.dark(
          primary: Colors.blue.shade400,
          secondary: Colors.green.shade400,
        ),
      ),
      home: CameraScreen(camera: camera),
    );
  }
}

class CameraScreen extends StatefulWidget {
  final CameraDescription camera;
  
  const CameraScreen({super.key, required this.camera});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  late CameraController _controller;
  late Future<void> _initializeControllerFuture;
  final FlutterTts _tts = FlutterTts();
  final ClassifierService _classifier = ClassifierService();
  bool _isCapturing = false;
  bool _isProcessingFrame = false;
  bool _isCooldown = false;
  String _statusMessage = 'Scanning...';
  String _detectedDenomination = '';
  double _confidence = 0.0;
  StreamSubscription<double>? _volumeSubscription;
  late ObjectDetector _objectDetector;

  @override
  void initState() {
    super.initState();

    
    _initializeCamera();
    _initializeTts();
    _classifier.loadModel();
    _initializeVolumeListener();
  }

  void _initializeVolumeListener() {
    // Hide system volume UI for cleaner experience
    PerfectVolumeControl.hideUI = true;
    
    // Listen to volume button presses
    _volumeSubscription = PerfectVolumeControl.stream.listen((volume) {
      // Trigger capture when volume button is pressed (if not already capturing)
      if (!_isCapturing) {
        _captureImage();
      }
    });
  }

  void _initializeCamera() {
    _controller = CameraController(
      widget.camera,
      ResolutionPreset.high,
      enableAudio: false,
    );
    
    _initializeControllerFuture = _controller.initialize().then((_) {
      if (!mounted) return;
    });
  }

  InputImage? _inputImageFromCameraImage(CameraImage image) {
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (format == null) {
      // Hardcode fallback for iOS BGRA8888
      if (Platform.isIOS) {
        return InputImage.fromBytes(
          bytes: image.planes.first.bytes,
          metadata: InputImageMetadata(
            size: Size(image.width.toDouble(), image.height.toDouble()),
            rotation: InputImageRotationValue.fromRawValue(widget.camera.sensorOrientation) ?? InputImageRotation.rotation90deg,
            format: InputImageFormat.bgra8888,
            bytesPerRow: image.planes.first.bytesPerRow,
          ),
        );
      }
      return null;
    }
    
    final rotation = InputImageRotationValue.fromRawValue(widget.camera.sensorOrientation);
    if (rotation == null) return null;

    return InputImage.fromBytes(
      bytes: image.planes.first.bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Future<void> _processCameraFrame(CameraImage image) async {
    if (_isProcessingFrame || _isCooldown || _isCapturing) return;

    _isProcessingFrame = true;

    try {
      final inputImage = _inputImageFromCameraImage(image);
      if (inputImage == null) {
        debugPrint("ML_KIT: Input image format rejected");
        return;
      }

      final objects = await _objectDetector.processImage(inputImage);
      
      if (objects.isNotEmpty) {
        final rect = objects.first.boundingBox;
        final objectArea = rect.width * rect.height;
        final totalArea = image.width * image.height;
        final percentage = objectArea / totalArea;

        debugPrint("ML_KIT: Object found! Area % = ${percentage * 100}");

        // Smart Capture: If the note takes up more than 30% of the screen, snap!
        if (percentage > 0.30) {
          debugPrint("ML_KIT: Area > 30%, triggering capture!");
          // Stop stream immediately to freeze frame and free resources
          await _controller.stopImageStream();
          // Trigger the high-res capture
          _captureImage();
        }
      } else {
         debugPrint("ML_KIT: No objects detected");
      }
    } catch (e) {
      debugPrint('Frame processing error: $e');
    } finally {
      if (mounted) {
        setState(() {
          _isProcessingFrame = false;
        });
      }
    }
  }

  Future<void> _initializeTts() async {
    await _tts.setLanguage("en-US");
    await _tts.setSpeechRate(0.5);
    await _tts.setVolume(1.0);
    await _tts.setPitch(1.0);
    
    // Configure audio session for iOS to play even if silent switch is on
    await _tts.setIosAudioCategory(
      IosTextToSpeechAudioCategory.playback,
      [
        IosTextToSpeechAudioCategoryOptions.duckOthers,
        IosTextToSpeechAudioCategoryOptions.allowBluetooth,
        IosTextToSpeechAudioCategoryOptions.allowBluetoothA2DP,
      ],
    );
    // Explicitly await the setting to ensure it takes effect
    await _tts.awaitSpeakCompletion(true);
    
    // Announce startup instruction
    await Future.delayed(const Duration(seconds: 1)); // Small delay to ensure TTS is ready
    await _speak("Place the note in front of the camera");
  }

  @override
  void dispose() {
        _volumeSubscription?.cancel();
    _controller.dispose();
    _tts.stop();
    _classifier.dispose();
    super.dispose();
  }

  Future<void> _speak(String text) async {
    await _tts.speak(text);
  }

  Future<void> _captureImage() async {
    if (_isCapturing || _isCooldown) return;
    
    setState(() {
      _isCapturing = true;
      _statusMessage = 'Capturing...';
      _detectedDenomination = '';
      _confidence = 0.0;
    });

    try {
      // Haptic feedback
      await HapticFeedback.mediumImpact();
      
      // Ensure camera is initialized
      await _initializeControllerFuture;
      
      // Get the temporary directory
      final directory = await getTemporaryDirectory();
      final timestamp = DateTime.now().millisecondsSinceEpoch;
      final imagePath = path.join(directory.path, 'currency_note_$timestamp.jpg');
      
      // Take the picture
      final image = await _controller.takePicture();
      
      // Move the file to our desired location
      final File imageFile = File(image.path);
      await imageFile.copy(imagePath);
      
      // Provide audio feedback
      await _speak('Image captured');
      
      setState(() {
        _statusMessage = 'Analyzing...';
      });

      // Run inference
      final result = await _classifier.predict(imagePath);
      final String tempDenomination = result['label'];
      final double tempConfidence = result['confidence'];

      // Announce result
      if (tempDenomination != 'Error' && tempDenomination != '' && tempDenomination != 'Unknown') {
        // Run YOLO on the saved image file
        final usabilityResult = await _classifier.checkUsabilityFile(imagePath, tempDenomination);
        
        // GATEKEEPER: If YOLO didn't find a currency note in the image, the CNN was just hallucinating!
        if (usabilityResult['noteBox'] == null) {
          setState(() {
            _detectedDenomination = 'Unknown';
            _statusMessage = 'Could not detect any currency note.';
            _isCapturing = false;
          });
          await _speak('Could not detect any currency note.');
          return;
        }

        final isUsable = usabilityResult['isUsable'] as bool;
        final percentageStr = usabilityResult['percentage'] != null ? (usabilityResult['percentage'] as double).toStringAsFixed(1) : "0.0";
        final isStained = usabilityResult['percentage'] != null && (usabilityResult['percentage'] as double) > 0;
        
        setState(() {
           _detectedDenomination = tempDenomination;
           _confidence = tempConfidence;
           if (isStained) {
             _statusMessage = 'Result: $_detectedDenomination\nStain Area: $percentageStr%\n${isUsable ? "Usable" : "Unusable"}';
           } else {
             _statusMessage = 'Result: $_detectedDenomination\nClean';
           }
        });

        if (isUsable) {
          if (isStained) {
             _speak('Detected $_detectedDenomination rupees. Minor stain of $percentageStr percent detected, but still usable.');
          } else {
             _speak('Detected $_detectedDenomination rupees.');
          }
        } else {
          _speak('Detected $_detectedDenomination rupees. Warning: Note is unusable. Stain covers $percentageStr percent.');
        }

        if (mounted) {
          _showResultDialog(imagePath, usabilityResult, _detectedDenomination);
        }
      } else if (tempDenomination == 'Unknown') {
        setState(() {
          _detectedDenomination = 'Unknown';
          _confidence = tempConfidence;
          _statusMessage = 'Analysis complete';
        });
        _speak('No currency note recognized. Please hold a note in view.');
      } else {
        setState(() {
          _detectedDenomination = tempDenomination;
          _confidence = tempConfidence;
          _statusMessage = 'Analysis complete';
        });
        _speak('No currency note recognized.');
      }
      
      // Show success message
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              'Result: $_detectedDenomination',
              style: const TextStyle(fontSize: 18),
            ),
            duration: const Duration(seconds: 3),
            backgroundColor: Colors.green.shade700,
          ),
        );
      }
      
      // Reset status after delay
      await Future.delayed(const Duration(seconds: 4));
      if (mounted) {
        setState(() {
          _statusMessage = 'Scanning...';
          _isCapturing = false;
        });
      }
      

      
    } catch (e) {
      await _speak('Error during analysis');
      if (mounted) {
        setState(() {
          _statusMessage = 'Error: ${e.toString()}';
        });
        
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              'Error: ${e.toString()}',
              style: const TextStyle(fontSize: 18),
            ),
            duration: const Duration(seconds: 3),
            backgroundColor: Colors.red.shade700,
          ),
        );
      }
      if (mounted) {
        setState(() {
          _isCapturing = false;
        });
      }
      
      _isCooldown = false;
      if (mounted && !_controller.value.isStreamingImages) {
        _controller.startImageStream((CameraImage image) {
          _processCameraFrame(image);
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: FutureBuilder<void>(
        future: _initializeControllerFuture,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.done) {
            // Camera is initialized, show preview
            return Stack(
              children: [
                // Camera preview
                Positioned.fill(
                  child: CameraPreview(_controller),
                ),
                
                // Status bar at top
                Positioned(
                  top: 0,
                  left: 0,
                  right: 0,
                  child: Container(
                    padding: EdgeInsets.only(
                      top: MediaQuery.of(context).padding.top + 16,
                      bottom: 16,
                      left: 24,
                      right: 24,
                    ),
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        begin: Alignment.topCenter,
                        end: Alignment.bottomCenter,
                        colors: [
                          Colors.black.withValues(alpha: 0.7),
                          Colors.transparent,
                        ],
                      ),
                    ),
                    child: Semantics(
                      label: _detectedDenomination.isNotEmpty 
                          ? 'Status: $_statusMessage. Detected: $_detectedDenomination rupees.'
                          : 'Status: $_statusMessage',
                      child: Column(
                        children: [
                          Text(
                            _statusMessage,
                            style: const TextStyle(
                              color: Colors.white,
                              fontSize: 18,
                              fontWeight: FontWeight.w400,
                            ),
                            textAlign: TextAlign.center,
                          ),
                          if (_detectedDenomination.isNotEmpty) ...[
                            const SizedBox(height: 8),
                            Text(
                              (_detectedDenomination == 'Unknown' || _detectedDenomination == 'Other') 
                                  ? _detectedDenomination 
                                  : 'Rs. $_detectedDenomination',
                              style: const TextStyle(
                                color: Colors.green,
                                fontSize: 32,
                                fontWeight: FontWeight.bold,
                              ),
                              textAlign: TextAlign.center,
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                ),
                
                // Capture button at bottom
                Positioned(
                  bottom: 0,
                  left: 0,
                  right: 0,
                  child: Container(
                    padding: EdgeInsets.only(
                      bottom: MediaQuery.of(context).padding.bottom + 32,
                      top: 32,
                      left: 24,
                      right: 24,
                    ),
                    decoration: BoxDecoration(
                      gradient: LinearGradient(
                        begin: Alignment.bottomCenter,
                        end: Alignment.topCenter,
                        colors: [
                          Colors.black.withValues(alpha: 0.7),
                          Colors.transparent,
                        ],
                      ),
                    ),
                    child: Center(
                      child: Semantics(
                        label: 'Capture currency note photo',
                        hint: 'Double tap to take a picture',
                        button: true,
                        child: Material(
                          color: Colors.transparent,
                          child: InkWell(
                            onTap: _isCapturing ? null : _captureImage,
                            borderRadius: BorderRadius.circular(50),
                            child: Container(
                              width: 100,
                              height: 100,
                              decoration: BoxDecoration(
                                shape: BoxShape.circle,
                                color: _isCapturing 
                                    ? Colors.grey.shade600 
                                    : Colors.white,
                                border: Border.all(
                                  color: Colors.blue.shade400,
                                  width: 6,
                                ),
                                boxShadow: [
                                  BoxShadow(
                                    color: Colors.blue.shade400.withValues(alpha: 0.5),
                                    blurRadius: 20,
                                    spreadRadius: 5,
                                  ),
                                ],
                              ),
                              child: _isCapturing
                                  ? const Padding(
                                      padding: EdgeInsets.all(20),
                                      child: CircularProgressIndicator(
                                        color: Colors.white,
                                        strokeWidth: 4,
                                      ),
                                    )
                                  : Icon(
                                      Icons.camera_alt,
                                      size: 50,
                                      color: Colors.blue.shade700,
                                    ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
            );
          } else if (snapshot.hasError) {
            // Error initializing camera
            return Center(
              child: Padding(
                padding: const EdgeInsets.all(24.0),
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    const Icon(
                      Icons.error_outline,
                      color: Colors.red,
                      size: 80,
                    ),
                    const SizedBox(height: 24),
                    Semantics(
                      label: 'Camera error',
                      child: Text(
                        'Error initializing camera',
                        style: const TextStyle(
                          color: Colors.white,
                          fontSize: 24,
                          fontWeight: FontWeight.bold,
                        ),
                        textAlign: TextAlign.center,
                      ),
                    ),
                    const SizedBox(height: 16),
                    Text(
                      '${snapshot.error}',
                      style: const TextStyle(
                        color: Colors.white70,
                        fontSize: 18,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
              ),
            );
          } else {
            // Loading
            return Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const CircularProgressIndicator(
                    color: Colors.blue,
                    strokeWidth: 4,
                  ),
                  const SizedBox(height: 24),
                  Semantics(
                    label: 'Initializing camera',
                    child: const Text(
                      'Initializing camera...',
                      style: TextStyle(
                        color: Colors.white,
                        fontSize: 24,
                      ),
                    ),
                  ),
                ],
              ),
            );
          }
        },
      ),
    );
  }

  void _showResultDialog(String imagePath, Map<String, dynamic> usabilityResult, String denomination) {
    final boxes = (usabilityResult['boxes'] as List?)?.cast<Map<String, dynamic>>() ?? [];
    final Map<String, dynamic>? noteBox = usabilityResult['noteBox'] as Map<String, dynamic>?;
    final yoloSize = usabilityResult['yoloInputSize'] as int? ?? 1024;
    final isUsable = usabilityResult['isUsable'] as bool;
    final percentage = usabilityResult['percentage'] != null ? (usabilityResult['percentage'] as double).toStringAsFixed(1) : "0.0";

    showDialog(
      context: context,
      builder: (context) => AlertDialog(
        title: Text('Detected: Rs. $denomination'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(isUsable ? 'Usable Note ($percentage% Stained)' : 'UNUSABLE NOTE ($percentage% Stained)'),
            const SizedBox(height: 10),
            Container(
              width: 300,
              height: 300,
              decoration: BoxDecoration(
                image: DecorationImage(
                  image: FileImage(File(imagePath)),
                  fit: BoxFit.fill,
                ),
                border: Border.all(color: Colors.blue),
              ),
              child: CustomPaint(
                painter: StainPainter(boxes, noteBox, yoloSize),
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context),
            child: const Text('Close'),
          ),
        ],
      ),
    );
  }
}

class StainPainter extends CustomPainter {
  final List<Map<String, dynamic>> boxes;
  final Map<String, dynamic>? noteBox;
  final int yoloSize;

  StainPainter(this.boxes, this.noteBox, this.yoloSize);

  @override
  void paint(Canvas canvas, Size size) {
    // Draw the invisible Text Bound Box (The Currency Note outline) in Green
    if (noteBox != null) {
      final greenPaint = Paint()
        ..color = Colors.greenAccent
        ..style = PaintingStyle.stroke
        ..strokeWidth = 3.0;
        
      double nx = noteBox!['x'] as double;
      double ny = noteBox!['y'] as double;
      double nw = noteBox!['w'] as double;
      double nh = noteBox!['h'] as double;
      
      double nLeft = (nx - nw / 2) * size.width;
      double nTop = (ny - nh / 2) * size.height;
      double nBoxWidth = nw * size.width;
      double nBoxHeight = nh * size.height;
      
      canvas.drawRect(Rect.fromLTWH(nLeft, nTop, nBoxWidth, nBoxHeight), greenPaint);
    }

    // Draw YOLO stain boxes in Red


    final redPaint = Paint()
      ..color = Colors.red
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    for (var box in boxes) {
      double x = box['x'] as double;
      double y = box['y'] as double;
      double w = box['w'] as double;
      double h = box['h'] as double;
      
      double left, top, boxWidth, boxHeight;

      if (w <= 1.0 && h <= 1.0) {
        // Normalized coordinates (0.0 to 1.0)
        left = (x - w / 2) * size.width;
        top = (y - h / 2) * size.height;
        boxWidth = w * size.width;
        boxHeight = h * size.height;
      } else {
        // Absolute pixel coordinates (0 to yoloSize)
        left = (x - w / 2) / yoloSize * size.width;
        top = (y - h / 2) / yoloSize * size.height;
        boxWidth = w / yoloSize * size.width;
        boxHeight = h / yoloSize * size.height;
      }

      canvas.drawRect(Rect.fromLTWH(left, top, boxWidth, boxHeight), redPaint);
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
