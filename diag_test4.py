"""One-off diagnostic: dump EVERY raw detection the exported model emits for
test4 (all MAX_DETECTIONS slots), with score + box in original pixels.

Tells us whether the missing second plate is:
  • emitted at score 0.2-0.3  -> just hidden under the display threshold, or
  • absent (score < 0.2)       -> filtered by the in-graph NMS score floor.

Run:  python diag_test4.py
"""
import os
import numpy as np
import tensorflow as tf

from test_model import (
    MODEL_PATH, TEST_DIR, INPUT_SIZE,
    load_interpreter, preprocess, run_inference,
)

import cv2

img_path = os.path.join(TEST_DIR, "test4.jpeg")
img = cv2.imread(img_path)
interp = load_interpreter(MODEL_PATH)
tensor, scale, pad_x, pad_y = preprocess(img)
boxes, scores = run_inference(interp, tensor)

orig_h, orig_w = img.shape[:2]
print(f"test4: {orig_w}x{orig_h}  |  in-graph score floor = 0.20")
print(f"{'slot':>4} {'score':>7}   box (orig px) [x1,y1,x2,y2]")
order = np.argsort(scores)[::-1]
for rank, i in enumerate(order):
    s = float(scores[i])
    ymin_n, xmin_n, ymax_n, xmax_n = boxes[i]
    x1 = int((xmin_n * INPUT_SIZE - pad_x) / scale)
    y1 = int((ymin_n * INPUT_SIZE - pad_y) / scale)
    x2 = int((xmax_n * INPUT_SIZE - pad_x) / scale)
    y2 = int((ymax_n * INPUT_SIZE - pad_y) / scale)
    tag = "  <- below display 0.3" if 0.0 < s < 0.3 else ""
    print(f"{rank:>4} {s:7.4f}   [{x1},{y1},{x2},{y2}]{tag}")
