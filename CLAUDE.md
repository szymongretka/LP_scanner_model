# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Train the model and export to TFLite
python main.py

# Run inference on all images in data/test/
python test_model.py

# Run inference on a specific image
python test_model.py data/test/test1.jpeg
```

The virtual environment is in `.venv`. Activate it before running (or configure the interpreter in PyCharm). Key packages: `tensorflow`, `opencv-contrib-python`, `numpy`, `mediapipe`.

## Project Goal

Train a single-class license plate detector on ~80 annotated images and export it as a MediaPipe-compatible TFLite model for use on Android with `ObjectDetector`.

## Architecture

**`main.py`** — full pipeline in 6 numbered sections:
1. **Data loading** — reads JPEG images + Pascal VOC XML annotations from `data/img/` and `data/annotation/`, applies letterbox resize to 256×256, normalizes to `[-1, 1]`, splits 80/20 train/val.
2. **Augmentation** — 15× multiplier per image (flip, brightness/contrast, color shift, zoom crop, rotation, noise, blur, grayscale). Only applied to training set.
3. **Model** — MobileNetV2 backbone (first 100 layers frozen) + two Conv2D layers + GAP + Dense head. Predicts `[cy, cx, h, w]` with sigmoid, converted to `[ymin, xmin, ymax, xmax]` via a Lambda layer. Separate sigmoid head outputs a binary confidence score (is plate present?).
4. **Training** — Combined loss: GIoU + 0.5 × Smooth L1 for boxes; binary cross-entropy (weight 0.1) for score. EarlyStopping + ReduceLROnPlateau on `val_boxes_iou_metric`.
5. **TFLite conversion** — Wraps the trained model in a 4-output Keras model matching MediaPipe's expected SSD format (`boxes [1,N,4]`, `classes [1,N]`, `scores [1,N]`, `num_detections [1]`). After `TFLiteConverter`, the flatbuffer output indices are reordered manually because the converter does not guarantee the correct order.
6. **MediaPipe metadata** — Adds `ObjectDetector` metadata using `mediapipe.tasks.python.metadata`. The `mediapipe.tasks.cc` C++ extension is missing on Windows and is monkey-patched with a stub.

**`test_model.py`** — loads `exported_model/model.tflite`, runs letterbox preprocessing (mirroring training), maps predicted normalised boxes back to original pixel coordinates, draws bounding boxes, and saves results to `data/test_results/`.

## Key Data Conventions

- **Box format throughout**: `[ymin, xmin, ymax, xmax]` normalised to `[0, 1]` (TensorFlow / MediaPipe convention — note Y before X).
- **Letterbox**: resize preserving aspect ratio, pad to 256×256 with gray `(114, 114, 114)`, pad amounts stored as `(pad_x, pad_y)`. Inverse transform to original coords: `x_orig = (x_norm * 256 - pad_x) / scale`.
- **Pixel normalisation**: `float32 = uint8 / 127.5 - 1.0` → range `[-1, 1]`.
- **Score head**: outputs `~1.0` for all training images (all positives). It is a presence classifier, not a localization quality metric — a high score does not mean the box is accurate. Localization quality is tracked separately via `iou_metric`.
- **Annotations**: Pascal VOC XML created with `data/windows_v1.8.1/labelImg.exe`. One bounding box per image, class `license_plate`.

## Exported Model

`exported_model/` contains:
- `model.tflite` — final model with MediaPipe metadata embedded
- `model_raw.tflite` — same weights, no metadata (fallback if metadata writing fails)
- `labels.txt` — single line: `license_plate`
- `metadata.json` — human-readable metadata dump