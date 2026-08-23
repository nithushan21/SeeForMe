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
  String _statusMessage = 'Camera ready';
  String _detectedDenomination = '';
  double _confidence = 0.0;
  StreamSubscription<double>? _volumeSubscription;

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
    
    _initializeControllerFuture = _controller.initialize();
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
    if (_isCapturing) return;
    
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
      
      setState(() {
        _detectedDenomination = result['label'];
        _confidence = result['confidence'];
        _statusMessage = 'Analysis complete';
      });

      // Announce result
      if (_detectedDenomination != 'Error') {
        await _speak('Detected denomination is $_detectedDenomination rupees');
      } else {
        await _speak('Could not identify the currency');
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
      setState(() {
        _statusMessage = 'Camera ready';
      });
      
    } catch (e) {
      await _speak('Error during analysis');
      setState(() {
        _statusMessage = 'Error: ${e.toString()}';
      });
      
      if (mounted) {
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
    } finally {
      setState(() {
        _isCapturing = false;
      });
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
                              'Rs. $_detectedDenomination',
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
}
