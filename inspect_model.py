"""Inspect the exported model's detection-score distribution and suggest a
display/keep threshold.

The MODEL_CONTRACT hard-codes a score threshold on the Android side (currently
0.8). Every retrain shifts the score distribution, so the threshold MUST be
re-derived and handed to Android. This tool runs the exported model over a set of
images, prints every detection score, and suggests a cut at the widest gap in the
distribution — the point that most cleanly separates confident (real) detections
from weak (false-positive) ones.

Usage:
    python inspect_model.py                 # all images in data/test/
    python inspect_model.py data/test/x.jpeg [more images...]

Note: this has no ground truth, so the suggested threshold is a heuristic — always
eyeball data/test_results/ to confirm the kept boxes are the real plates.
"""

import os
import sys
import glob

from test_model import (
    MODEL_PATH, TEST_DIR, INPUT_SIZE,
    load_interpreter, preprocess, run_inference,
)

# Scores at or below this are padded/empty NMS slots, not real candidates.
MIN_REAL_SCORE = 0.05


def collect_scores(interp, image_paths):
    """Return (per_image, all_scores) where per_image is [(name, [scores])]."""
    per_image = []
    all_scores = []
    for path in image_paths:
        import cv2
        img = cv2.imread(path)
        if img is None:
            print(f"  [!] cannot read {path}")
            continue
        tensor, scale, pad_x, pad_y = preprocess(img)
        _, scores = run_inference(interp, tensor)
        kept = sorted((float(s) for s in scores if float(s) > MIN_REAL_SCORE),
                      reverse=True)
        per_image.append((os.path.basename(path), kept))
        all_scores.extend(kept)
    return per_image, all_scores


def suggest_threshold(all_scores, lo=0.3, hi=0.99):
    """Suggest a cut at the widest gap between consecutive scores in [lo, hi]."""
    xs = sorted({round(s, 4) for s in all_scores if lo <= s <= hi}, reverse=True)
    if len(xs) < 2:
        return None, 0.0
    best_gap, best_mid = 0.0, None
    for a, b in zip(xs, xs[1:]):        # a > b
        gap = a - b
        if gap > best_gap:
            best_gap, best_mid = gap, (a + b) / 2
    return best_mid, best_gap


def histogram(all_scores):
    buckets = [(0.05, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.8),
               (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]
    print("\nScore histogram (all detections):")
    for lo, hi in buckets:
        cnt = sum(1 for s in all_scores if lo <= s < hi)
        print(f"  {lo:.2f}-{hi:.2f}: {cnt:3d}  {'#' * cnt}")


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}")
        sys.exit(1)

    if len(sys.argv) > 1:
        image_paths = sys.argv[1:]
    else:
        exts = ("*.jpeg", "*.jpg", "*.png", "*.JPEG", "*.JPG", "*.PNG")
        image_paths = sorted({p for e in exts
                              for p in glob.glob(os.path.join(TEST_DIR, e))})
    if not image_paths:
        print(f"No images found in {TEST_DIR}")
        sys.exit(1)

    print(f"Model: {MODEL_PATH}")
    print(f"Input size: {INPUT_SIZE}x{INPUT_SIZE}")
    interp = load_interpreter(MODEL_PATH)

    per_image, all_scores = collect_scores(interp, image_paths)

    print(f"\nPer-image detection scores ({len(image_paths)} images):")
    for name, kept in per_image:
        shown = ", ".join(f"{s:.3f}" for s in kept[:10]) if kept else "(none)"
        print(f"  {name:24s} {shown}")

    if not all_scores:
        print("\nNo detections above the noise floor — nothing to threshold.")
        return

    histogram(all_scores)

    thr, gap = suggest_threshold(all_scores)
    print("\n--- Threshold suggestion ---")
    if thr is None:
        print("  Not enough spread to find a gap; inspect the histogram manually.")
    else:
        print(f"  Widest gap = {gap:.3f}; suggested cut ≈ {thr:.2f}")
        print(f"  → set DISPLAY_THRESHOLD (test_model.py) and the Android score")
        print(f"    threshold to ~{thr:.2f}, then confirm against data/test_results/.")


if __name__ == "__main__":
    main()
