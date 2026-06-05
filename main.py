"""Train a license plate detection model and export as MediaPipe-compatible TFLite.

Since mediapipe-model-maker has unresolvable dependency conflicts on Windows,
this script:
  1. Trains an SSD-style detector (MobileNetV2 backbone) with Keras
  2. Converts to TFLite with float16 quantization
  3. Adds MediaPipe ObjectDetector metadata via monkey-patched mediapipe writer
"""

import os
import sys
import types
import shutil
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_IMG_DIR = os.path.join(PROJECT_DIR, "data", "img")
DATA_ANN_DIR = os.path.join(PROJECT_DIR, "data", "annotation")
EXPORT_DIR = os.path.join(PROJECT_DIR, "exported_model")

SEED = 42
TRAIN_RATIO = 0.8  # 80% train / 20% val — enables EarlyStopping on real val data
INPUT_SIZE = 256
NUM_CLASSES = 1  # license_plate
LABEL_NAME = "license_plate"
EPOCHS = 300
BATCH_SIZE = 4
LEARNING_RATE = 1e-3
# Inflate every ground-truth box by this fraction of its size before training so
# the model learns to predict a box that fully encloses the plate (the bare head
# regresses a tight core and undershoots).  Set generously: the head reaches only
# part-way to its target, so a chunk of this margin is absorbed by that
# undershoot — net predicted box ends up modestly larger than the true plate.
# Baked into the model here so no post-processing margin is needed at inference
# / on Android.
TARGET_BOX_MARGIN = 0.30


# ---------------------------------------------------------------------------
# 1. Data loading helpers
# ---------------------------------------------------------------------------

def letterbox_image(img_rgb: np.ndarray, target_size: int):
    """Resize preserving aspect ratio, pad to square with neutral gray (114).

    Returns:
        canvas   — uint8 [target_size, target_size, 3]
        scale    — resize scale factor applied to original dimensions
        pad_x    — horizontal padding added (pixels, left side)
        pad_y    — vertical padding added (pixels, top side)
    """
    h, w = img_rgb.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img_rgb, (new_w, new_h))
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y

def parse_voc_xml(xml_path):
    """Return (filename, [(xmin, ymin, xmax, ymax), ...]) from Pascal VOC XML."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = root.find("filename").text
    size_el = root.find("size")
    w = int(size_el.find("width").text)
    h = int(size_el.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        boxes.append((
            int(bb.find("xmin").text),
            int(bb.find("ymin").text),
            int(bb.find("xmax").text),
            int(bb.find("ymax").text),
        ))
    return filename, w, h, boxes


def load_dataset():
    """Load all images + annotations, return split into train/val."""
    stems = sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(DATA_IMG_DIR)
        if f.upper().endswith((".JPEG", ".JPG", ".PNG"))
    )
    print(f"Found {len(stems)} images: {stems}")

    random.seed(SEED)
    shuffled = stems[:]
    random.shuffle(shuffled)
    train_count = max(1, int(len(stems) * TRAIN_RATIO))
    train_stems = set(shuffled[:train_count])

    train_imgs, train_boxes = [], []
    val_imgs, val_boxes = [], []

    for stem in stems:
        # Find image file
        img_path = None
        for f in os.listdir(DATA_IMG_DIR):
            if os.path.splitext(f)[0] == stem:
                img_path = os.path.join(DATA_IMG_DIR, f)
                break
        xml_path = os.path.join(DATA_ANN_DIR, stem + ".xml")
        if not img_path or not os.path.exists(xml_path):
            continue

        fname, orig_w, orig_h, boxes = parse_voc_xml(xml_path)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Letterbox: preserve aspect ratio, pad to square
        img, scale, pad_x, pad_y = letterbox_image(img, INPUT_SIZE)
        # MobileNetV2 expects [-1, 1] range: (pixel / 127.5) - 1
        img = img.astype(np.float32) / 127.5 - 1.0

        # Normalize boxes to [0, 1] as [ymin, xmin, ymax, xmax] (TF convention)
        # Account for letterbox scale and padding offsets
        norm_boxes = []
        for xmin, ymin, xmax, ymax in boxes:
            norm_boxes.append([
                (ymin * scale + pad_y) / INPUT_SIZE,
                (xmin * scale + pad_x) / INPUT_SIZE,
                (ymax * scale + pad_y) / INPUT_SIZE,
                (xmax * scale + pad_x) / INPUT_SIZE,
            ])
        # Select the largest-area box as the single training target.
        # Many images contain several plates (distant cars / parked rows); this
        # model is a single-object regressor, so always supervising it with the
        # most prominent (closest) plate keeps the target consistent and avoids
        # mushy, oversized predictions that try to straddle multiple plates.
        if norm_boxes:
            areas = [(xmax - xmin) * (ymax - ymin)
                     for (xmin, ymin, xmax, ymax) in boxes]
            box = norm_boxes[int(np.argmax(areas))]
            # Inflate target by TARGET_BOX_MARGIN so the model learns a box that
            # fully encloses the plate rather than its tight core.
            ymn, xmn, ymx, xmx = box
            mh = (ymx - ymn) * TARGET_BOX_MARGIN
            mw = (xmx - xmn) * TARGET_BOX_MARGIN
            box = [
                max(ymn - mh, 0.0), max(xmn - mw, 0.0),
                min(ymx + mh, 1.0), min(xmx + mw, 1.0),
            ]
        else:
            box = [0, 0, 0, 0]

        if stem in train_stems:
            train_imgs.append(img)
            train_boxes.append(box)
        else:
            val_imgs.append(img)
            val_boxes.append(box)

    print(f"Train: {len(train_imgs)}, Val: {len(val_imgs)}")
    return (
        np.array(train_imgs), np.array(train_boxes, dtype=np.float32),
        np.array(val_imgs), np.array(val_boxes, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Data augmentation
# ---------------------------------------------------------------------------

def augment_single(img, box):
    """Apply random augmentation to one image+box pair.

    img: float32 [-1, 1], box: [ymin, xmin, ymax, xmax] in [0, 1].
    """
    ymin, xmin, ymax, xmax = box

    # Horizontal flip (50% chance)
    if random.random() < 0.5:
        img = np.fliplr(img).copy()
        xmin, xmax = 1.0 - xmax, 1.0 - xmin

    # Brightness + contrast jitter (in [-1,1] space)
    if random.random() < 0.7:
        brightness = random.uniform(-0.3, 0.3)
        contrast = random.uniform(0.7, 1.3)
        img = np.clip(img * contrast + brightness, -1, 1).astype(np.float32)

    # Color channel shift
    if random.random() < 0.5:
        shifts = np.array([random.uniform(-0.2, 0.2) for _ in range(3)], dtype=np.float32)
        img = np.clip(img + shifts, -1, 1).astype(np.float32)

    # Random zoom-in crop (30% chance): crop a region containing the box
    if random.random() < 0.3:
        # Choose crop boundaries that include the box with some margin
        margin = random.uniform(0.02, 0.15)
        crop_ymin = max(0, ymin - random.uniform(margin, margin * 3))
        crop_xmin = max(0, xmin - random.uniform(margin, margin * 3))
        crop_ymax = min(1, ymax + random.uniform(margin, margin * 3))
        crop_xmax = min(1, xmax + random.uniform(margin, margin * 3))

        h, w = img.shape[:2]
        cy1, cx1 = int(crop_ymin * h), int(crop_xmin * w)
        cy2, cx2 = int(crop_ymax * h), int(crop_xmax * w)
        if cy2 - cy1 > 10 and cx2 - cx1 > 10:
            img = cv2.resize(img[cy1:cy2, cx1:cx2], (w, h))
            # Rescale box to crop coordinates
            ch = crop_ymax - crop_ymin
            cw = crop_xmax - crop_xmin
            ymin = (ymin - crop_ymin) / ch
            xmin = (xmin - crop_xmin) / cw
            ymax = (ymax - crop_ymin) / ch
            xmax = (xmax - crop_xmin) / cw

    # Gaussian noise (40% chance)
    if random.random() < 0.4:
        noise = np.random.normal(0, 0.05, img.shape).astype(np.float32)
        img = np.clip(img + noise, -1, 1).astype(np.float32)

    # Gaussian blur (30% chance) — simulates motion blur / out-of-focus plates
    if random.random() < 0.3:
        ksize = random.choice([3, 5])
        img_uint8 = np.clip((img + 1.0) * 127.5, 0, 255).astype(np.uint8)
        img_uint8 = cv2.GaussianBlur(img_uint8, (ksize, ksize), 0)
        img = img_uint8.astype(np.float32) / 127.5 - 1.0

    # Random grayscale (20% chance) — improves robustness to color shifts
    if random.random() < 0.2:
        gray = np.mean(img, axis=-1, keepdims=True)
        img = np.repeat(gray, 3, axis=-1).astype(np.float32)

    box_out = np.array([
        np.clip(ymin, 0, 1), np.clip(xmin, 0, 1),
        np.clip(ymax, 0, 1), np.clip(xmax, 0, 1),
    ], dtype=np.float32)
    return img, box_out


def augment_batch(images, boxes, multiplier=15):
    """Generate multiplier * len(images) augmented samples + originals."""
    aug_images, aug_boxes = list(images), list(boxes)

    for img, box in zip(images, boxes):
        for _ in range(multiplier):
            a_img, a_box = augment_single(img.copy(), box.copy())
            aug_images.append(a_img)
            aug_boxes.append(a_box)

    return np.array(aug_images), np.array(aug_boxes)


# ---------------------------------------------------------------------------
# 3. Build SSD-style detection model
# ---------------------------------------------------------------------------

def build_model():
    """MobileNetV2 backbone + regression head for single-class detection.

    Outputs 4 tensors matching MediaPipe ObjectDetector expectations:
      - boxes: [1, N, 4] in [ymin, xmin, ymax, xmax] format
      - classes: [1, N]  (class indices)
      - scores: [1, N]   (confidence scores)
      - count:  [1]      (number of detections)

    For training we use a simpler architecture that outputs [batch, 4] boxes
    and [batch, 1] score, then reshape for TFLite export.
    """
    import tensorflow as tf

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze only the first ~100 layers (early feature extractors),
    # fine-tune the rest for better adaptation to our domain.
    for layer in backbone.layers[:100]:
        layer.trainable = False

    x = backbone.output  # [batch, 8, 8, 1280] for 256x256 input
    # Conv layers to learn spatial detection features before pooling
    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)

    # Predict [cy, cx, h, w].  Centre (cy, cx) and size (h, w) both use sigmoid
    # → [0, 1].  Plates occupy at most ~15% of the frame, so a [0, 1] size range
    # is ample; an inflated range only biases the head toward large boxes.
    cxcy = tf.keras.layers.Dense(2, activation="sigmoid")(x)
    hw = tf.keras.layers.Dense(2, activation="sigmoid")(x)
    raw_output = tf.keras.layers.Concatenate(name="boxes_raw")([cxcy, hw])

    # Convert [cy, cx, h, w] → [ymin, xmin, ymax, xmax]
    def cxywh_to_yxyx(cxywh):
        cy, cx, h, w = cxywh[:, 0], cxywh[:, 1], cxywh[:, 2], cxywh[:, 3]
        ymin = tf.clip_by_value(cy - h / 2, 0, 1)
        xmin = tf.clip_by_value(cx - w / 2, 0, 1)
        ymax = tf.clip_by_value(cy + h / 2, 0, 1)
        xmax = tf.clip_by_value(cx + w / 2, 0, 1)
        return tf.stack([ymin, xmin, ymax, xmax], axis=-1)

    box_output = tf.keras.layers.Lambda(cxywh_to_yxyx, name="boxes")(raw_output)

    # Confidence score head: sigmoid output in [0, 1]
    # stop_gradient prevents score BCE loss from influencing the shared
    # backbone/dense layers — only the box loss drives those weights.
    score_output = tf.keras.layers.Dense(1, activation="sigmoid", name="score")(
        tf.keras.layers.Lambda(tf.stop_gradient)(x)
    )

    model = tf.keras.Model(inputs=backbone.input, outputs=[box_output, score_output])
    return model


def giou_loss(y_true, y_pred):
    """Generalized IoU loss for box regression.

    Boxes: [ymin, xmin, ymax, xmax] with ymin < ymax, xmin < xmax guaranteed
    by the cxywh parameterization.
    """
    import tensorflow as tf
    pred_ymin, pred_xmin = y_pred[:, 0], y_pred[:, 1]
    pred_ymax, pred_xmax = y_pred[:, 2], y_pred[:, 3]
    true_ymin, true_xmin = y_true[:, 0], y_true[:, 1]
    true_ymax, true_xmax = y_true[:, 2], y_true[:, 3]

    inter_ymin = tf.maximum(pred_ymin, true_ymin)
    inter_xmin = tf.maximum(pred_xmin, true_xmin)
    inter_ymax = tf.minimum(pred_ymax, true_ymax)
    inter_xmax = tf.minimum(pred_xmax, true_xmax)
    inter_area = tf.maximum(inter_ymax - inter_ymin, 0) * tf.maximum(inter_xmax - inter_xmin, 0)

    pred_area = tf.maximum(pred_ymax - pred_ymin, 0) * tf.maximum(pred_xmax - pred_xmin, 0)
    true_area = (true_ymax - true_ymin) * (true_xmax - true_xmin)
    union_area = pred_area + true_area - inter_area

    iou = inter_area / (union_area + 1e-7)

    enc_ymin = tf.minimum(pred_ymin, true_ymin)
    enc_xmin = tf.minimum(pred_xmin, true_xmin)
    enc_ymax = tf.maximum(pred_ymax, true_ymax)
    enc_xmax = tf.maximum(pred_xmax, true_xmax)
    enc_area = (enc_ymax - enc_ymin) * (enc_xmax - enc_xmin)

    giou = iou - (enc_area - union_area) / (enc_area + 1e-7)
    return tf.reduce_mean(1.0 - giou)


def iou_metric(y_true, y_pred):
    """Compute mean IoU between predicted and ground truth boxes."""
    import tensorflow as tf
    # Boxes are [ymin, xmin, ymax, xmax]
    inter_ymin = tf.maximum(y_true[:, 0], y_pred[:, 0])
    inter_xmin = tf.maximum(y_true[:, 1], y_pred[:, 1])
    inter_ymax = tf.minimum(y_true[:, 2], y_pred[:, 2])
    inter_xmax = tf.minimum(y_true[:, 3], y_pred[:, 3])

    inter_area = tf.maximum(inter_ymax - inter_ymin, 0) * tf.maximum(inter_xmax - inter_xmin, 0)
    area_true = (y_true[:, 2] - y_true[:, 0]) * (y_true[:, 3] - y_true[:, 1])
    area_pred = (y_pred[:, 2] - y_pred[:, 0]) * (y_pred[:, 3] - y_pred[:, 1])
    union = area_true + area_pred - inter_area
    return tf.reduce_mean(inter_area / (union + 1e-7))


def combined_loss(y_true, y_pred):
    """GIoU loss + Smooth L1 (Huber) for more stable box regression.

    GIoU handles overlap, Smooth L1 penalises centre/size drift even
    when boxes don't overlap at all — helps early in training.
    """
    import tensorflow as tf
    g = giou_loss(y_true, y_pred)
    diff = tf.abs(y_true - y_pred)
    smooth_l1 = tf.where(diff < 1.0, 0.5 * tf.square(diff), diff - 0.5)
    return g + 0.5 * tf.reduce_mean(smooth_l1)


# ---------------------------------------------------------------------------
# 3.5  PyTorch model, losses, and head-weight transfer to Keras
# ---------------------------------------------------------------------------

def build_torch_model():
    """MobileNetV2 backbone + detection head in PyTorch.

    Architecture mirrors build_model() so trained head weights can be
    transferred to the Keras model for TFLite export.
    Input: (B, C, H, W) float32 in [-1, 1].
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

    class _Detector(nn.Module):
        def __init__(self):
            super().__init__()
            mv2 = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
            self.backbone = mv2.features  # → [B, 1280, 8, 8] for 256×256 input

            # Freeze entire backbone — weights stay as ImageNet pretrained.
            # Fine-tuned backbone layers are NOT transferred to Keras, so
            # training them in PyTorch would create a mismatch.
            for sub in self.backbone:
                for p in sub.parameters():
                    p.requires_grad = False

            self.head = nn.Sequential(
                nn.Conv2d(1280, 256, 3, padding=1),  # [0]
                nn.BatchNorm2d(256),                  # [1]
                nn.ReLU(inplace=True),                # [2]
                nn.Conv2d(256, 128, 3, padding=1),    # [3]
                nn.BatchNorm2d(128),                  # [4]
                nn.ReLU(inplace=True),                # [5]
            )
            self.pool       = nn.AdaptiveAvgPool2d(1)
            self.fc1        = nn.Linear(128, 256)
            self.drop1      = nn.Dropout(0.3)
            self.fc2        = nn.Linear(256, 128)
            self.drop2      = nn.Dropout(0.2)
            self.boxes_raw  = nn.Linear(128, 4)
            self.score_head = nn.Linear(128, 1)

        def forward(self, x):
            x = self.backbone(x)
            x = self.head(x)
            x = self.pool(x).flatten(1)
            x = F.relu(self.fc1(x))
            x = self.drop1(x)
            x = F.relu(self.fc2(x))
            x = self.drop2(x)

            raw = torch.sigmoid(self.boxes_raw(x))
            cy, cx, h, wb = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
            boxes = torch.stack([
                (cy - h  / 2).clamp(0, 1),  # ymin
                (cx - wb / 2).clamp(0, 1),  # xmin
                (cy + h  / 2).clamp(0, 1),  # ymax
                (cx + wb / 2).clamp(0, 1),  # xmax
            ], dim=-1)

            score = self.score_head(x.detach())  # raw logits — BCEWithLogitsLoss applies sigmoid
            return boxes, score

    return _Detector()


def _giou_loss_torch(y_true, y_pred):
    import torch
    py, px, py2, px2 = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2], y_pred[:, 3]
    ty, tx, ty2, tx2 = y_true[:, 0], y_true[:, 1], y_true[:, 2], y_true[:, 3]
    inter_h = torch.clamp(torch.minimum(py2, ty2) - torch.maximum(py,  ty),  min=0)
    inter_w = torch.clamp(torch.minimum(px2, tx2) - torch.maximum(px,  tx),  min=0)
    inter   = inter_h * inter_w
    area_p  = torch.clamp(py2 - py, min=0) * torch.clamp(px2 - px, min=0)
    area_t  = (ty2 - ty) * (tx2 - tx)
    union   = area_p + area_t - inter
    iou     = inter / (union + 1e-7)
    enc_h   = torch.maximum(py2, ty2) - torch.minimum(py, ty)
    enc_w   = torch.maximum(px2, tx2) - torch.minimum(px, tx)
    enc     = enc_h * enc_w
    giou    = iou - (enc - union) / (enc + 1e-7)
    return torch.mean(1.0 - giou)


def _combined_loss_torch(y_true, y_pred):
    import torch
    diff      = torch.abs(y_true - y_pred)
    smooth_l1 = torch.where(diff < 1.0, 0.5 * diff ** 2, diff - 0.5)
    return _giou_loss_torch(y_true, y_pred) + 0.5 * torch.mean(smooth_l1)


def _iou_metric_torch(y_true, y_pred):
    import torch
    iy    = torch.clamp(torch.minimum(y_true[:, 2], y_pred[:, 2])
                        - torch.maximum(y_true[:, 0], y_pred[:, 0]), min=0)
    ix    = torch.clamp(torch.minimum(y_true[:, 3], y_pred[:, 3])
                        - torch.maximum(y_true[:, 1], y_pred[:, 1]), min=0)
    inter = iy * ix
    area_t = (y_true[:, 2] - y_true[:, 0]) * (y_true[:, 3] - y_true[:, 1])
    area_p = (y_pred[:, 2] - y_pred[:, 0]) * (y_pred[:, 3] - y_pred[:, 1])
    return torch.mean(inter / (area_t + area_p - inter + 1e-7))


def _transfer_head_weights_to_keras(torch_model, keras_model):
    """Copy trained head weights: PyTorch → Keras (backbone keeps ImageNet weights).

    Shape conventions:
      Conv2D  — PyTorch (out, in, H, W)  →  Keras (H, W, in, out)  : transpose(2,3,1,0)
      Linear  — PyTorch (out, in)        →  Keras (in, out)         : .T
      BatchNorm — same semantics, different attribute names
    """
    import tensorflow as tf

    def w(p):
        return p.detach().cpu().numpy()

    head = torch_model.head

    # Conv2D — MobileNetV2 never uses 256 or 128 filters, so these are unambiguous
    conv_256 = next(l for l in keras_model.layers
                    if isinstance(l, tf.keras.layers.Conv2D) and l.filters == 256)
    conv_128 = next(l for l in keras_model.layers
                    if isinstance(l, tf.keras.layers.Conv2D) and l.filters == 128)
    conv_256.set_weights([w(head[0].weight).transpose(2, 3, 1, 0), w(head[0].bias)])
    conv_128.set_weights([w(head[3].weight).transpose(2, 3, 1, 0), w(head[3].bias)])

    # BatchNorm — identified by gamma shape (256 / 128)
    bn_256 = next(l for l in keras_model.layers
                  if isinstance(l, tf.keras.layers.BatchNormalization)
                  and l.gamma is not None and l.gamma.shape[0] == 256)
    bn_128 = next(l for l in keras_model.layers
                  if isinstance(l, tf.keras.layers.BatchNormalization)
                  and l.gamma is not None and l.gamma.shape[0] == 128)
    for pt_bn, k_bn in [(head[1], bn_256), (head[4], bn_128)]:
        k_bn.set_weights([w(pt_bn.weight), w(pt_bn.bias),
                          w(pt_bn.running_mean), w(pt_bn.running_var)])

    # Dense — identified by units count; named layers use get_layer
    dense_256 = next(l for l in keras_model.layers
                     if isinstance(l, tf.keras.layers.Dense) and l.units == 256)
    dense_128 = next(l for l in keras_model.layers
                     if isinstance(l, tf.keras.layers.Dense) and l.units == 128)
    dense_256.set_weights([w(torch_model.fc1.weight).T,       w(torch_model.fc1.bias)])
    dense_128.set_weights([w(torch_model.fc2.weight).T,       w(torch_model.fc2.bias)])
    keras_model.get_layer('boxes_raw').set_weights(
        [w(torch_model.boxes_raw.weight).T,  w(torch_model.boxes_raw.bias)])
    keras_model.get_layer('score').set_weights(
        [w(torch_model.score_head.weight).T, w(torch_model.score_head.bias)])

    print("Head weights transferred: Conv×2  BN×2  Dense×4")


def _init_torch_backbone_from_keras(torch_model):
    """Load Keras MobileNetV2 ImageNet weights into the PyTorch backbone.

    Keras MobileNetV2 expects [-1, 1] inputs — same as our pipeline.
    After this call both backbones produce identical features for the same input,
    so the trained PyTorch head works correctly with the Keras model at export.

    Weight shape mapping:
      Conv2D regular   — Keras (H, W, in, out) → PyTorch (out, in, H, W)
      DepthwiseConv2D  — Keras (H, W, in, 1)   → PyTorch (in, 1, H, W)
      BatchNormalization — same values, different attribute names
    """
    import tensorflow as tf
    import torch
    import numpy as np

    kb = tf.keras.applications.MobileNetV2(
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    keras_layers = [
        l for l in kb.layers
        if isinstance(l, (tf.keras.layers.Conv2D,
                          tf.keras.layers.DepthwiseConv2D,
                          tf.keras.layers.BatchNormalization))
        and l.get_weights()
    ]

    torch_layers = []
    def _collect(mod):
        for child in mod.children():
            if isinstance(child, (torch.nn.Conv2d, torch.nn.BatchNorm2d)):
                torch_layers.append(child)
            else:
                _collect(child)
    _collect(torch_model.backbone)

    if len(keras_layers) != len(torch_layers):
        print(f"  [init] layer count mismatch — Keras {len(keras_layers)}, "
              f"PyTorch {len(torch_layers)}. Transferring minimum.")

    for k_l, t_l in zip(keras_layers, torch_layers):
        kw = k_l.get_weights()
        with torch.no_grad():
            if isinstance(k_l, tf.keras.layers.DepthwiseConv2D):
                t_l.weight.copy_(torch.from_numpy(np.transpose(kw[0], (2, 3, 0, 1))))
            elif isinstance(k_l, tf.keras.layers.Conv2D):
                t_l.weight.copy_(torch.from_numpy(np.transpose(kw[0], (3, 2, 0, 1))))
                if len(kw) > 1 and t_l.bias is not None:
                    t_l.bias.copy_(torch.from_numpy(kw[1]))
            else:  # BatchNormalization
                gamma, beta, mean, var = kw
                t_l.weight.copy_(torch.from_numpy(gamma))
                t_l.bias.copy_(torch.from_numpy(beta))
                t_l.running_mean.copy_(torch.from_numpy(mean))
                t_l.running_var.copy_(torch.from_numpy(var))

    del kb
    n = min(len(keras_layers), len(torch_layers))
    print(f"  PyTorch backbone initialized from Keras ImageNet weights ({n} layers)")


# ---------------------------------------------------------------------------
# 4. Train  (PyTorch — GPU / Blackwell compatible)
# ---------------------------------------------------------------------------

def train():
    import tensorflow as tf

    print("\n=== Loading data ===")
    train_imgs, train_boxes, val_imgs, val_boxes = load_dataset()

    print("\n=== Augmenting training data ===")
    train_imgs_aug, train_boxes_aug = augment_batch(train_imgs, train_boxes)
    print(f"After augmentation: {len(train_imgs_aug)} training samples")

    print("\n=== Building model ===")
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss={"boxes": combined_loss, "score": "binary_crossentropy"},
        loss_weights={"boxes": 1.0, "score": 0.1},
        metrics={"boxes": iou_metric},
    )

    train_scores_aug = np.ones((len(train_boxes_aug), 1), dtype=np.float32)
    has_val = len(val_imgs) > 0

    print("\n=== Training ===")
    if has_val:
        val_scores = np.ones((len(val_boxes), 1), dtype=np.float32)
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_boxes_iou_metric", mode="max",
                patience=20, factor=0.5, min_lr=1e-6,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_boxes_iou_metric", mode="max",
                patience=60, restore_best_weights=True,
            ),
        ]
        model.fit(
            train_imgs_aug,
            {"boxes": train_boxes_aug, "score": train_scores_aug},
            validation_data=(val_imgs, {"boxes": val_boxes, "score": val_scores}),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
        )
        results = model.evaluate(val_imgs, {"boxes": val_boxes, "score": val_scores})
        print(f"Val results: {dict(zip(model.metrics_names, results))}")
    else:
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="boxes_iou_metric", mode="max",
                patience=25, factor=0.5, min_lr=1e-6,
            ),
        ]
        model.fit(
            train_imgs_aug,
            {"boxes": train_boxes_aug, "score": train_scores_aug},
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
        )
        train_scores = np.ones((len(train_boxes), 1), dtype=np.float32)
        results = model.evaluate(train_imgs, {"boxes": train_boxes, "score": train_scores})
        print(f"Train results: {dict(zip(model.metrics_names, results))}")

    return model


# ---------------------------------------------------------------------------
# 5. Convert to TFLite with SSD output format
# ---------------------------------------------------------------------------

def _build_keras_wrapper(trained_model):
    """Wrap box regression model in a Keras model with 4 SSD-style outputs.

    Each output uses a distinct computation path so TFLite won't deduplicate.
    """
    import tensorflow as tf

    input_tensor = tf.keras.Input(
        shape=(INPUT_SIZE, INPUT_SIZE, 3), batch_size=1, name="image",
    )
    box_pred, score_pred = trained_model(input_tensor)  # [1, 4], [1, 1]

    # Output 0: detection_boxes [1, 1, 4]
    boxes = tf.keras.layers.Reshape((1, 4), name="detection_boxes")(box_pred)

    # Output 1: detection_classes [1, 1] — always 0 (single class)
    classes = tf.keras.layers.Lambda(
        lambda bp: bp[:, :1] * 0.0,
        name="detection_classes",
    )(box_pred)

    # Output 2: detection_scores [1, 1] — real confidence from trained score head
    scores = tf.keras.layers.Lambda(
        lambda sp: sp,
        name="detection_scores",
    )(score_pred)

    # Output 3: num_detections [1] (must be 1D for MediaPipe)
    num_det = tf.keras.layers.Lambda(
        lambda bp: tf.squeeze(
            tf.cast(
                tf.greater(tf.reduce_max(bp, axis=-1, keepdims=True), -1.0),
                tf.float32,
            ),
            axis=-1,
        ),
        name="num_detections",
    )(box_pred)

    return tf.keras.Model(
        inputs=input_tensor,
        outputs=[boxes, classes, scores, num_det],
    )


def convert_to_tflite(trained_model):
    """Export as TFLite with 4-tensor SSD output format.

    MediaPipe ObjectDetector expects outputs in this exact order:
      0: detection_boxes    [1, N, 4]
      1: detection_classes  [1, N]
      2: detection_scores   [1, N]
      3: num_detections     [1]

    Steps:
      1. Wrap trained model in a Keras model with 4 outputs
      2. Convert with from_keras_model (preserves weights)
      3. Patch flatbuffer subgraph.outputs to enforce correct order
    """
    import tensorflow as tf
    from tensorflow.lite.tools import flatbuffer_utils

    os.makedirs(EXPORT_DIR, exist_ok=True)

    wrapper = _build_keras_wrapper(trained_model)

    # Verify Keras wrapper works
    test_input = np.random.rand(1, INPUT_SIZE, INPUT_SIZE, 3).astype(np.float32)
    test_out = wrapper(test_input)
    print(f"Wrapper test: boxes={test_out[0].numpy().flatten()[:4]}, "
          f"score={test_out[2].numpy().flatten()[0]:.4f}")

    converter = tf.lite.TFLiteConverter.from_keras_model(wrapper)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = bytearray(converter.convert())

    # --- Fix output tensor order in the flatbuffer ---
    model_obj = flatbuffer_utils.read_model_from_bytearray(tflite_bytes)
    subgraph = model_obj.subgraphs[0]

    # Identify each output tensor by shape: [1,1,4]=boxes, others by name
    output_indices = list(subgraph.outputs)
    tensor_info = []
    for idx in output_indices:
        t = subgraph.tensors[idx]
        shape = tuple(t.shape)
        tensor_info.append((idx, shape, t.name))

    # Classify outputs by shape:
    #   [1, N, 4] → boxes (pos 0)
    #   [1]       → num_detections (pos 3)
    #   [1, N]    → classes (pos 1) and scores (pos 2)
    boxes_idx = None
    num_det_idx = None
    flat_indices = []  # 2D tensors: classes and scores
    for idx, shape, name in tensor_info:
        if len(shape) == 3 and shape[-1] == 4:
            boxes_idx = idx
        elif len(shape) == 1:
            num_det_idx = idx
        else:
            flat_indices.append(idx)

    # Deduplicate the 2D tensors
    seen = set()
    unique_flat = []
    for idx in flat_indices:
        if idx not in seen:
            seen.add(idx)
            unique_flat.append(idx)

    # classes and scores: preserve their relative order from the converter
    if len(unique_flat) >= 2:
        classes_idx, scores_idx = unique_flat[0], unique_flat[1]
    else:
        classes_idx = unique_flat[0]
        scores_idx = unique_flat[0]

    desired_order = [boxes_idx, classes_idx, scores_idx, num_det_idx]
    print(f"Reordering outputs: {output_indices} -> {desired_order}")
    subgraph.outputs = desired_order

    tflite_fixed = flatbuffer_utils.convert_object_to_bytearray(model_obj)

    raw_path = os.path.join(EXPORT_DIR, "model_raw.tflite")
    with open(raw_path, "wb") as f:
        f.write(tflite_fixed)
    print(f"Raw TFLite saved: {raw_path} ({len(tflite_fixed) / 1024 / 1024:.2f} MB)")

    # Verify inference works
    interp = tf.lite.Interpreter(model_content=bytes(tflite_fixed))
    interp.allocate_tensors()
    print("TFLite output tensors (after fix):")
    for i, d in enumerate(interp.get_output_details()):
        print(f"  [{i}] {d['name']}, shape={d['shape']}")

    interp.set_tensor(interp.get_input_details()[0]["index"], test_input)
    interp.invoke()
    for i, d in enumerate(interp.get_output_details()):
        val = interp.get_tensor(d["index"])
        print(f"  [{i}] value={val.flatten()}")

    return raw_path


# ---------------------------------------------------------------------------
# 6. Add MediaPipe metadata
# ---------------------------------------------------------------------------

def _patch_mediapipe_cc():
    """Create stub for missing mediapipe.tasks.cc C++ extension on Windows."""
    stub = types.ModuleType(
        "mediapipe.tasks.cc.metadata.python._pywrap_metadata_version"
    )
    stub.GetMinimumMetadataParserVersion = lambda buf: "1.5.0"
    for pkg in [
        "mediapipe.tasks.cc",
        "mediapipe.tasks.cc.metadata",
        "mediapipe.tasks.cc.metadata.python",
    ]:
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    sys.modules[
        "mediapipe.tasks.cc.metadata.python._pywrap_metadata_version"
    ] = stub


def add_mediapipe_metadata(raw_tflite_path):
    """Add MediaPipe ObjectDetector metadata to the TFLite model.

    After flatbuffer patching, outputs are in the correct order:
      0: detection_boxes   [1,1,4]
      1: detection_classes  [1,1]
      2: detection_scores   [1,1]
      3: num_detections     [1,1]

    The high-level create_for_models_with_nms() sorts by internal tensor
    index which STILL won't match, so we build metadata manually.
    """
    _patch_mediapipe_cc()

    from mediapipe.tasks.python.metadata.metadata_writers import (
        metadata_writer,
        metadata_info,
        writer_utils,
    )

    with open(raw_tflite_path, "rb") as f:
        model_buf = bytearray(f.read())

    # Write label file
    labels = ["license_plate"]
    label_file_path = os.path.join(EXPORT_DIR, "labels.txt")
    with open(label_file_path, "w") as f:
        f.write("\n".join(labels))

    label_files = [metadata_info.LabelFileMd(
        file_path=label_file_path, locale="en",
    )]

    content_range = metadata_info.ValueRangeMd(min_value=2, max_value=2)

    location_md = metadata_info.LocationTensorMd(
        name="location",
        description="The locations of the detected boxes.",
        content_range_md=content_range,
    )
    category_md = metadata_info.CategoryTensorMd(
        name="category",
        description="The categories of the detected boxes.",
        label_files=label_files,
        content_range_md=content_range,
    )
    score_md = metadata_info.ClassificationTensorMd(
        name="score",
        description="The scores of the detected boxes.",
        content_range_md=content_range,
    )
    number_md = metadata_info.TensorMd(
        name="number of detections",
        description="The number of the detected boxes.",
    )

    # Build writer and assign metadata in output-position order
    writer = metadata_writer.MetadataWriter(model_buf)
    writer.add_general_info(
        "ObjectDetector", "Detect license plates in images.",
    )
    writer.add_image_input([127.5], [127.5])

    output_mds = [location_md, category_md, score_md, number_md]
    output_names = writer_utils.get_output_tensor_names(model_buf)
    for i, md in enumerate(output_mds):
        md.tensor_name = output_names[i]

    writer._output_mds = output_mds
    writer._output_group_mds = [metadata_info.TensorGroupMd(
        name="detection_result",
        tensor_names=[md.name for md in output_mds[:3]],
    )]

    # Load the label file into the populator so it gets embedded in the TFLite
    writer._associated_files = [label_file_path]

    model_with_metadata, json_content = writer.populate()

    output_path = os.path.join(EXPORT_DIR, "model.tflite")
    with open(output_path, "wb") as f:
        f.write(model_with_metadata)

    json_path = os.path.join(EXPORT_DIR, "metadata.json")
    with open(json_path, "w") as f:
        f.write(json_content)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nModel with metadata: {output_path} ({size_mb:.2f} MB)")
    print(f"Metadata JSON: {json_path}")
    print("Ready for use with MediaPipe ObjectDetector on Android!")
    return output_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = train()
    raw_path = convert_to_tflite(model)
    try:
        add_mediapipe_metadata(raw_path)
    except Exception as e:
        print(f"\nWarning: could not add MediaPipe metadata: {e}")
        print("The raw TFLite model is still available at:")
        print(f"  {raw_path}")
        # Copy as model.tflite anyway
        fallback = os.path.join(EXPORT_DIR, "model.tflite")
        shutil.copy2(raw_path, fallback)
        print(f"  Copied to: {fallback}")
