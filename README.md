# Aerial Threat Detection

Offline object detection for drone and aerial imagery, running fully on an Android phone with no internet connection.

A YOLOv8n model was trained on the VisDrone dataset to detect people and vehicles from above, converted to LiteRT (TensorFlow Lite), and deployed in a Flutter app.

## Results

| Metric | Value |
|---|---|
| Dataset | VisDrone (6,471 train / 548 val images, 10 classes) |
| Model | YOLOv8n, 3.0M parameters, 640×640 input |
| mAP50 (all classes) | 0.316 |
| mAP50-95 | 0.175 |
| Best class (car) | 0.727 mAP50 |
| Training | 50 epochs, 52 minutes on a Kaggle T4 GPU |
| Phone model | best.tflite, 12.2 MB (FP32) |

Per-class mAP50: car 0.727, bus 0.441, van 0.361, motor 0.334, pedestrian 0.323, truck 0.295, people 0.259, tricycle 0.218, awning-tricycle 0.119, bicycle 0.079.

## How it works

1. **Training:** Ultralytics YOLOv8n fine-tuned on VisDrone in a Kaggle notebook.
2. **Export:** `.pt` → LiteRT `.tflite`, checked against the original model on validation images (42 vs 40 detections on the same image).
3. **App:** Flutter app using `tflite_flutter`.
   - Letterbox pre-processing in a background isolate
   - YOLOv8 output decoding (8,400 candidate boxes) and per-class non-max suppression written in Dart
   - Adjustable confidence threshold, per-class object counts, on-device inference timing

## Build

The APK is built in the cloud by GitHub Actions (`.github/workflows/build.yml`) on every push. Download it from the latest run's **Artifacts**.

## Project structure

```
lib/main.dart                 App, detector and drawing code
assets/best.tflite            Trained model
pubspec.yaml                  Dependencies
.github/workflows/build.yml   Cloud APK build
```
