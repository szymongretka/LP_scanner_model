# License-plate detector — handoff to the Android project

Drop this file (and the model) into the Android repo. It tells the Claude agent
there exactly what the model is, how to wire it into MediaPipe `ObjectDetector`,
and the **one parameter that matters most** (score threshold = 0.8).

## What to copy

From the training project, copy **one file**:

```
exported_model/model.tflite   ->   <android-app>/src/main/assets/   (or wherever you keep models)
```

That `.tflite` already has MediaPipe metadata **and** the label file embedded —
you do NOT need `labels.txt`, `metadata.json`, or `model_raw.tflite`. Those are
just human-readable/fallback artifacts.

- Size: ~11.8 MB, float16-quantized.
- Ops: **TFLite builtins only** — no Flex / `SELECT_TF_OPS`. Runs in MediaPipe
  `ObjectDetector` on-device with no extra delegate.

## What the model does

- **Single class**: `license_plate`.
- **Multi-detection**: returns up to **10** boxes per image (e.g. several plates
  in one photo — a car plus a truck's plate in the background).
- Input: 256×256 RGB. Normalization is **embedded in the metadata**
  (mean 127.5, std 127.5 → pixels mapped to [-1, 1]). MediaPipe applies this for
  you; just feed a normal image.
- Output: standard SSD 4-tensor format MediaPipe expects
  (`boxes [1,N,4]`, `classes [1,N]`, `scores [1,N]`, `num_detections [1]`),
  boxes as `[ymin, xmin, ymax, xmax]` normalized — but you receive them through
  the MediaPipe `Detection` API as pixel rectangles, so you don't touch raw
  tensors.

## CRITICAL: set the score threshold to 0.8

This is the single most important integration parameter.

The model emits a lot of **medium-confidence false positives** (car badges,
road texture, etc.) in the 0.4–0.75 range, while **real plates score ≥ 0.89**.
There is a clean gap. So configure the detector to keep only high-confidence
detections:

```kotlin
val options = ObjectDetector.ObjectDetectorOptions.builder()
    .setBaseOptions(BaseOptions.builder().setModelAssetPath("model.tflite").build())
    .setScoreThreshold(0.8f)     // <-- KEY: below this you'll get badge/road false positives
    .setMaxResults(10)
    .setRunningMode(RunningMode.IMAGE)   // or LIVE_STREAM / VIDEO as needed
    .build()
val detector = ObjectDetector.createFromOptions(context, options)
```

- **Too low (e.g. default 0.3–0.5)** → false boxes on badges/road appear.
- **0.8** → on the validation photos this kept every real plate and dropped
  every false positive.
- If in the field a genuine plate is occasionally missed, lower toward **0.75**;
  if false positives creep in, raise toward **0.85**. The 0.75–0.85 band is the
  tuning range.

## Known considerations (worth a quick check, not blockers)

1. **Aspect ratio / letterbox.** The model was trained on **letterboxed** input
   (aspect-preserving resize + gray padding to 256×256). MediaPipe's default
   preprocessing resizes (stretches) the image to 256×256. On roughly-square
   frames this is fine (validated). On very wide/tall frames, plate localization
   may drift slightly. If you see that, pre-process the frame with an
   aspect-preserving letterbox to a square before handing it to the detector.

2. **Score is a presence classifier, not a localization-quality score.** A high
   score means "a plate is here", not "the box is pixel-perfect". Boxes are
   usually tight but a small/distant plate's box can be a little loose.

3. **Single class.** No category filtering needed; everything returned is
   `license_plate`.

## If you re-train and re-export

The exported model is deterministic now (fixed seed). If the training set
changes and you re-export, **re-check the score distribution** and re-tune the
threshold — the 0.8 cutoff is calibrated to the current model. The training repo
has `diag_test4.py` / `test_model.py` that print per-image scores for this.
