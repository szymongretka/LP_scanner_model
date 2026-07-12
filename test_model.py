"""Test license plate detection model on images from data/test/.

Usage:
    python test_model.py                      # all images in data/test/
    python test_model.py data/test/test1.jpeg # specific image
"""

import os
import sys
import glob

import cv2
import numpy as np
import tensorflow as tf

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "exported_model", "model.tflite")
TEST_DIR = os.path.join(PROJECT_DIR, "data", "test")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "data", "test_results")
INPUT_SIZE = 512  # must match main.py (coordinated with the Android letterbox size)
# Display/keep threshold. Real plates score high while false positives (badges,
# road, text) score lower, so a threshold in the gap separates them. The exported
# model still emits everything above its in-graph floor (EXPORT_SCORE_THRESH=0.2);
# this is the visualisation/keep cutoff. RE-DERIVE after every retrain with
# inspect_model.py (the score distribution shifts) and set the Android threshold
# to the same value.
DISPLAY_THRESHOLD = 0.64


def load_interpreter(model_path: str) -> tf.lite.Interpreter:
    interp = tf.lite.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    return interp


def letterbox(image_bgr: np.ndarray, target: int):
    """Resize preserving aspect ratio, pad to square — mirrors training pipeline."""
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = target / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    canvas = np.full((target, target, 3), 114, dtype=np.uint8)
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    tensor = canvas.astype(np.float32) / 127.5 - 1.0
    return np.expand_dims(tensor, axis=0), scale, pad_x, pad_y


def preprocess(image_bgr: np.ndarray):
    """Letterbox + normalise to [-1, 1] float32, add batch dim.

    Returns (tensor [1,H,W,3], scale, pad_x, pad_y) needed to reverse the
    transform when mapping predicted boxes back to original image coordinates.
    """
    return letterbox(image_bgr, INPUT_SIZE)


def run_inference(interp: tf.lite.Interpreter, input_tensor: np.ndarray):
    """Return (boxes, scores) for the first detection."""
    inp = interp.get_input_details()[0]
    interp.set_tensor(inp["index"], input_tensor)
    interp.invoke()

    out = interp.get_output_details()
    # Output order after flatbuffer fix:
    #   [0] detection_boxes   [1, N, 4]  ymin xmin ymax xmax  (normalised)
    #   [1] detection_classes [1, N]
    #   [2] detection_scores  [1, N]
    #   [3] num_detections    [1]
    boxes  = interp.get_tensor(out[0]["index"])[0]   # [N, 4]
    scores = interp.get_tensor(out[2]["index"])[0]   # [N]
    return boxes, scores


def draw_detections(image_bgr: np.ndarray, boxes: np.ndarray,
                    scores: np.ndarray, scale: float, pad_x: int, pad_y: int,
                    score_threshold: float = 0.3) -> np.ndarray:
    """Draw bounding boxes on the original image, reversing letterbox transform.

    Boxes from the model are normalised to [0,1] in the letterboxed INPUT_SIZE
    space.  We convert them back to original pixel coordinates:
        x_orig = (x_norm * INPUT_SIZE - pad_x) / scale
        y_orig = (y_norm * INPUT_SIZE - pad_y) / scale
    """
    orig_h, orig_w = image_bgr.shape[:2]
    result = image_bgr.copy()

    for box, score in zip(boxes, scores):
        if score < score_threshold:
            continue
        ymin_n, xmin_n, ymax_n, xmax_n = box

        x1 = int((xmin_n * INPUT_SIZE - pad_x) / scale)
        y1 = int((ymin_n * INPUT_SIZE - pad_y) / scale)
        x2 = int((xmax_n * INPUT_SIZE - pad_x) / scale)
        y2 = int((ymax_n * INPUT_SIZE - pad_y) / scale)

        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, orig_w), min(y2, orig_h)

        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 3)

        label = f"license_plate {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        bg_y1 = max(y1 - th - 8, 0)
        cv2.rectangle(result, (x1, bg_y1), (x1 + tw + 4, y1), (0, 255, 0), -1)
        cv2.putText(result, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    return result


def process_image(interp: tf.lite.Interpreter, image_path: str,
                  score_threshold: float = DISPLAY_THRESHOLD) -> str:
    """Run detection on one image, save annotated result, return output path."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"  [!] Cannot read {image_path}")
        return None

    tensor, scale, pad_x, pad_y = preprocess(img)
    boxes, scores = run_inference(interp, tensor)

    # Report every detection above the display threshold (multi-plate model).
    n_kept = 0
    for box, score in zip(boxes, scores):
        if float(score) < score_threshold:
            continue
        ymin_n, xmin_n, ymax_n, xmax_n = box
        x1 = int((xmin_n * INPUT_SIZE - pad_x) / scale)
        y1 = int((ymin_n * INPUT_SIZE - pad_y) / scale)
        x2 = int((xmax_n * INPUT_SIZE - pad_x) / scale)
        y2 = int((ymax_n * INPUT_SIZE - pad_y) / scale)
        print(f"  det score={float(score):.4f}  box=[x1={x1}, y1={y1}, x2={x2}, y2={y2}]")
        n_kept += 1
    if n_kept == 0:
        top = float(scores[0]) if len(scores) > 0 else 0.0
        print(f"  no detections above {score_threshold:.2f} (top score={top:.4f})")

    annotated = draw_detections(img, boxes, scores, scale, pad_x, pad_y,
                                score_threshold)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    basename = os.path.basename(image_path)
    name, ext = os.path.splitext(basename)
    out_path = os.path.join(OUTPUT_DIR, f"{name}_detected{ext}")
    cv2.imwrite(out_path, annotated)
    return out_path


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}")
        sys.exit(1)

    print(f"Loading model: {MODEL_PATH}")
    interp = load_interpreter(MODEL_PATH)

    # Determine which images to test
    if len(sys.argv) > 1:
        image_paths = sys.argv[1:]
    else:
        extensions = ("*.jpeg", "*.jpg", "*.png", "*.JPEG", "*.JPG", "*.PNG")
        image_paths = []
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(TEST_DIR, ext)))
        image_paths = sorted(set(image_paths))

    if not image_paths:
        print(f"No images found in {TEST_DIR}")
        sys.exit(1)

    print(f"\nTesting {len(image_paths)} image(s)...\n")
    saved = []
    for path in image_paths:
        print(f"[{os.path.basename(path)}]")
        out = process_image(interp, path)
        if out:
            saved.append(out)
            print(f"  -> saved: {out}")

    print(f"\nDone. Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
