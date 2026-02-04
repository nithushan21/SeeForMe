# Currency Assistant for Visually Impaired Users

A Flutter mobile application designed to assist visually impaired users in Sri Lanka in identifying currency denominations and determining the usability of currency notes using computer vision and voice guidance.

## Features

- **Camera Capture**: Capture images of Sri Lankan currency notes
- **Voice Guidance**: Complete voice-based interaction for accessibility
- **Denomination Detection**: Identifies Rs. 20, 50, 100, 500, 1000, 5000 notes using CNN
- **Stain Detection**: Detects stained regions using YOLO model
- **Usability Assessment**: Determines if the note is usable based on stain severity
- **Offline Processing**: All ML inference runs locally on device
- **Accessible UI**: Minimal interface optimized for voice interaction

## Technology Stack

- **Framework**: Flutter
- **Language**: Dart
- **ML Inference**: TensorFlow Lite
- **Object Detection**: YOLO (TFLite)
- **Camera**: Flutter camera plugin
- **Voice**: Flutter TTS plugin

## Setup

### Prerequisites

1. Flutter SDK (3.0.0 or higher)
2. Android Studio or Xcode
3. Trained TensorFlow Lite models:
   - `denomination_model.tflite` - CNN model for denomination classification
   - `stain_detection_model.tflite` - YOLO model for stain detection
   - `labels.txt` - Label file for denominations

### Installation

1. Clone this repository
2. Navigate to the project directory
3. Install dependencies:
   ```bash
   flutter pub get
   ```

4. Place your trained models in `assets/models/`:
   - `denomination_model.tflite`
   - `stain_detection_model.tflite`
   - `labels.txt`

5. Run the app:
   ```bash
   flutter run
   ```

## Model Requirements

### Denomination Classification Model (CNN)
- Input: 224x224 RGB image
- Output: 6 classes (Rs. 20, 50, 100, 500, 1000, 5000)
- Format: TensorFlow Lite (.tflite)

### Stain Detection Model (YOLO)
- Input: 320x320 RGB image
- Output: Bounding boxes with class and confidence
- Format: TensorFlow Lite (.tflite)

## Permissions

The app requires the following permissions:
- **Camera**: To capture currency note images
- **Microphone**: For potential voice commands (optional)

## Usage

1. Launch the app
2. Follow voice instructions to position the currency note
3. Tap the capture button or wait for automatic capture
4. Listen to voice feedback for:
   - Detected denomination
   - Stain severity
   - Usability decision

## Project Structure

```
lib/
├── main.dart                    # App entry point
├── screens/
│   ├── home_screen.dart        # Home screen
│   ├── camera_screen.dart      # Camera interface
│   └── results_screen.dart     # Results display
├── services/
│   ├── tts_service.dart        # Text-to-speech service
│   ├── ml_service.dart         # ML model inference
│   └── image_processor.dart    # Image preprocessing
├── models/
│   ├── currency_result.dart    # Data models
│   └── stain_info.dart
└── utils/
    └── constants.dart          # App constants

assets/
└── models/
    ├── denomination_model.tflite
    ├── stain_detection_model.tflite
    └── labels.txt
```

## Building for Release

### Android
```bash
flutter build apk --release
```

### iOS
```bash
flutter build ios --release
```

## Future Enhancements

- Multi-language support (Sinhala, Tamil)
- Counterfeit detection
- Transaction history
- Cloud model updates
- Improved accessibility features

## License

This project is created for educational and accessibility purposes.
