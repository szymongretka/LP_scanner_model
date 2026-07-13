"""Train a multi-object license plate detector and export as MediaPipe-compatible TFLite.

Anchor-free, dense FCOS-style single-class detector:
  1. MobileNetV2 backbone + a 96x96 detection feature map (mini-FPN).
  2. Per-cell head: objectness + box geometry; every cell inside a plate is a
     positive that regresses that plate's box (robust on small datasets — a big
     plate gives many positive cells, not one fragile centre peak).
  3. On-device decode uses IoU-NMS (non_max_suppression_padded) + gather — all
     TFLite *builtin* ops, so the exported model runs in MediaPipe
     ObjectDetector on Android with no Flex/SELECT_TF_OPS dependency.

The model emits the 4 SSD-style output tensors MediaPipe expects
(boxes [1,N,4], classes [1,N], scores [1,N], num_detections [1]); unlike the
previous single-box regressor it can return several plates per image, each
sized from its own local cell response instead of one global scale factor.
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
# Model input resolution. Raised 512→768 (coordinated MODEL_CONTRACT change: the
# Android side must letterbox to 768 as well) so small/distant plates — the
# dominant case when reading cars tens of metres away — land on enough pixels to
# be resolved. At 256, 57% of annotated plates were <16 px wide and 18% sub-cell
# (<8 px); each resolution bump pushes more of them into the learnable range. 768
# costs ~2.25× the inference of 512 (~9 GMAC vs ~4).
INPUT_SIZE = 768
NUM_CLASSES = 1  # license_plate
LABEL_NAME = "license_plate"
EPOCHS = 300
BATCH_SIZE = 4  # 768×768 uses ~2.25× the memory of 512; drop to 2 if the GPU OOMs
LEARNING_RATE = 1e-3
# Detection grid resolution. The backbone is 24x24 for 768x768 input; we upsample
# ×4 (fused with a stride-8 skip) to 96x96 = 8 px/cell so small/distant plates
# span resolvable cells.  Each cell predicts one candidate box. GRID must equal
# INPUT_SIZE/8 (the actual fused feature-map size) to hold 8 px/cell — the tuned
# sweet spot — otherwise the target/prediction shapes disagree. Raising the input
# scales plates up too, so the positive/negative-cell ratio is preserved.
GRID = 96
# Max detections returned by the exported model (after IoU-NMS).
MAX_DETECTIONS = 10
# IoU-NMS settings used in the exported graph to merge the many overlapping
# per-cell boxes a single plate produces (dense FCOS-style supervision). With
# centre sampling (below) the per-plate boxes agree closely, so a moderate
# threshold merges same-plate duplicates while keeping genuinely separate
# nearby plates apart.
NMS_IOU_THRESH = 0.4
# Candidate score floor for NMS; MediaPipe / test_model apply their own (higher)
# display threshold on top.
EXPORT_SCORE_THRESH = 0.2
# Small safety margin baked into the training target boxes so the predicted box
# fully encloses the plate rather than its tight text core.
TARGET_BOX_MARGIN = 0.05
# Plates smaller than this (in input pixels, expressed as a fraction of
# INPUT_SIZE) are too low-resolution to localise or read. Their cells are marked
# IGNORE in the targets — excluded from the objectness loss (counted as neither a
# positive nor background) — so the model neither learns to fire on tiny dark
# smudges (the main source of the "random fragment" false positives) nor is
# penalised for missing them. The 12/4 px floor is absolute input pixels, so a
# higher INPUT_SIZE rescues more real plates (fewer fall below it): ~9% fell
# below at 512, fewer at 768.
IGNORE_MIN_W = 12.0 / INPUT_SIZE
IGNORE_MIN_H = 4.0 / INPUT_SIZE
IGNORE_VALUE = -1.0  # sentinel written into the score target for ignored cells
# Centre sampling (FCOS): a cell is positive only if its centre is within this
# many cells of the GT box centre (in addition to being inside the box). This
# restricts supervision to cells that can localise the box well — cutting the
# mislocated / duplicate boxes that edge cells otherwise produce. Small plates
# (a couple of cells wide) are bounded by the box itself, so they keep their
# positives; large plates get a tight central cluster instead of a full sheet.
CENTER_SAMPLING_RADIUS = 1.5
# How far (in cells) a cell may shift its predicted box centre from its own
# centre. MUST be >= CENTER_SAMPLING_RADIUS, otherwise off-centre positive cells
# physically cannot reach the true plate centre and emit a shifted box (which,
# if it wins NMS, mislocates the detection). Set a little above the radius so
# every positive cell can express the exact centre with margin.
OFFSET_CELLS = 2.0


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
    """Return (filename, w, h, [(xmin, ymin, xmax, ymax), ...]) from Pascal VOC XML."""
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


def _inflate_box(box, margin):
    """Grow a normalised [ymin, xmin, ymax, xmax] box by `margin` of its size."""
    ymn, xmn, ymx, xmx = box
    mh = (ymx - ymn) * margin
    mw = (xmx - xmn) * margin
    return [
        max(ymn - mh, 0.0), max(xmn - mw, 0.0),
        min(ymx + mh, 1.0), min(xmx + mw, 1.0),
    ]


def load_dataset():
    """Load all images + annotations, return split into train/val.

    Boxes are returned as a *list of arrays* (one [K, 4] per image) — every
    annotated plate is kept (not just the largest) so the per-cell detector
    learns to find multiple plates, including small/distant ones.
    """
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
        img, scale, pad_x, pad_y = letterbox_image(img, INPUT_SIZE)
        # MobileNetV2 expects [-1, 1]: (pixel / 127.5) - 1
        img = img.astype(np.float32) / 127.5 - 1.0

        # Normalise every box to [0, 1] as [ymin, xmin, ymax, xmax], accounting
        # for letterbox scale + padding, then inflate by the safety margin.
        norm_boxes = []
        for xmin, ymin, xmax, ymax in boxes:
            b = [
                (ymin * scale + pad_y) / INPUT_SIZE,
                (xmin * scale + pad_x) / INPUT_SIZE,
                (ymax * scale + pad_y) / INPUT_SIZE,
                (xmax * scale + pad_x) / INPUT_SIZE,
            ]
            norm_boxes.append(_inflate_box(b, TARGET_BOX_MARGIN))
        boxes_arr = np.array(norm_boxes, dtype=np.float32).reshape(-1, 4)

        if stem in train_stems:
            train_imgs.append(img)
            train_boxes.append(boxes_arr)
        else:
            val_imgs.append(img)
            val_boxes.append(boxes_arr)

    n_train_boxes = sum(len(b) for b in train_boxes)
    n_val_boxes = sum(len(b) for b in val_boxes)
    print(f"Train: {len(train_imgs)} imgs / {n_train_boxes} boxes, "
          f"Val: {len(val_imgs)} imgs / {n_val_boxes} boxes")
    return np.array(train_imgs), train_boxes, np.array(val_imgs), val_boxes


# ---------------------------------------------------------------------------
# 2. Data augmentation (multi-box)
# ---------------------------------------------------------------------------

def augment_single(img, boxes):
    """Apply random augmentation to one image and its set of boxes.

    img: float32 [-1, 1] [H, W, 3];  boxes: [K, 4] [ymin, xmin, ymax, xmax] in [0, 1].
    Returns (img, boxes) — boxes may be fewer if a crop removes some plates.
    """
    boxes = boxes.copy()

    # Horizontal flip (50% chance) — mirror every box in x.
    if random.random() < 0.5:
        img = np.fliplr(img).copy()
        if len(boxes):
            xmin = boxes[:, 1].copy()
            xmax = boxes[:, 3].copy()
            boxes[:, 1] = 1.0 - xmax
            boxes[:, 3] = 1.0 - xmin

    # Brightness + contrast jitter (boxes unaffected).
    if random.random() < 0.7:
        brightness = random.uniform(-0.3, 0.3)
        contrast = random.uniform(0.7, 1.3)
        img = np.clip(img * contrast + brightness, -1, 1).astype(np.float32)

    # Color channel shift.
    if random.random() < 0.5:
        shifts = np.array([random.uniform(-0.2, 0.2) for _ in range(3)], dtype=np.float32)
        img = np.clip(img + shifts, -1, 1).astype(np.float32)

    # Random crop, two mutually exclusive modes chosen by one roll:
    #   • hard-NEGATIVE crop (15%): enlarge a plate-free sub-region → an image
    #     with ZERO boxes, so the model learns that background (signs, text,
    #     reflections, truck markings) scores 0.  This is the main defence
    #     against confident false positives, which a score threshold cannot
    #     remove because such FPs can outscore real plates.
    #   • zoom-IN crop (30%): crop around a plate and enlarge it; boxes are
    #     remapped to crop coords and dropped if cropped out (no phantom labels).
    crop_roll = random.random()
    if crop_roll < 0.15 and len(boxes):
        h, w = img.shape[:2]
        for _ in range(10):  # try a few windows; accept one that misses all plates
            cw = random.uniform(0.25, 0.55)
            ch = random.uniform(0.25, 0.55)
            cx0 = random.uniform(0.0, 1.0 - cw)
            cy0 = random.uniform(0.0, 1.0 - ch)
            cx1f, cy1f = cx0 + cw, cy0 + ch
            if all(cx1f <= b[1] or cx0 >= b[3] or cy1f <= b[0] or cy0 >= b[2]
                   for b in boxes):
                iy0, ix0 = int(cy0 * h), int(cx0 * w)
                iy1, ix1 = int(cy1f * h), int(cx1f * w)
                if iy1 - iy0 > 10 and ix1 - ix0 > 10:
                    img = cv2.resize(img[iy0:iy1, ix0:ix1], (w, h))
                    boxes = np.zeros((0, 4), dtype=np.float32)
                break
    elif crop_roll < 0.45 and len(boxes):
        # Crop region must contain at least the union of all boxes' centres so
        # we don't accidentally drop every plate; bias toward a random box.
        ref = boxes[random.randrange(len(boxes))]
        margin = random.uniform(0.02, 0.15)
        crop_ymin = max(0.0, ref[0] - random.uniform(margin, margin * 3))
        crop_xmin = max(0.0, ref[1] - random.uniform(margin, margin * 3))
        crop_ymax = min(1.0, ref[2] + random.uniform(margin, margin * 3))
        crop_xmax = min(1.0, ref[3] + random.uniform(margin, margin * 3))

        h, w = img.shape[:2]
        cy1, cx1 = int(crop_ymin * h), int(crop_xmin * w)
        cy2, cx2 = int(crop_ymax * h), int(crop_xmax * w)
        if cy2 - cy1 > 10 and cx2 - cx1 > 10:
            img = cv2.resize(img[cy1:cy2, cx1:cx2], (w, h))
            ch = crop_ymax - crop_ymin
            cw = crop_xmax - crop_xmin
            kept = []
            for ymn, xmn, ymx, xmx in boxes:
                # Intersection with crop region.
                iy1, ix1 = max(ymn, crop_ymin), max(xmn, crop_xmin)
                iy2, ix2 = min(ymx, crop_ymax), min(xmx, crop_xmax)
                if iy2 <= iy1 or ix2 <= ix1:
                    continue  # plate not in crop → not in image → drop label
                nb = [
                    (iy1 - crop_ymin) / ch, (ix1 - crop_xmin) / cw,
                    (iy2 - crop_ymin) / ch, (ix2 - crop_xmin) / cw,
                ]
                kept.append(nb)
            boxes = np.array(kept, dtype=np.float32).reshape(-1, 4)

    # Gaussian noise (40% chance).
    if random.random() < 0.4:
        noise = np.random.normal(0, 0.05, img.shape).astype(np.float32)
        img = np.clip(img + noise, -1, 1).astype(np.float32)

    # Gaussian blur (30% chance) — motion blur / out-of-focus plates.
    if random.random() < 0.3:
        ksize = random.choice([3, 5])
        img_uint8 = np.clip((img + 1.0) * 127.5, 0, 255).astype(np.uint8)
        img_uint8 = cv2.GaussianBlur(img_uint8, (ksize, ksize), 0)
        img = img_uint8.astype(np.float32) / 127.5 - 1.0

    # Random grayscale (20% chance).
    if random.random() < 0.2:
        gray = np.mean(img, axis=-1, keepdims=True)
        img = np.repeat(gray, 3, axis=-1).astype(np.float32)

    if len(boxes):
        boxes = np.clip(boxes, 0.0, 1.0).astype(np.float32)
    return img, boxes


def augment_batch(images, boxes_list, multiplier=15):
    """Generate multiplier * len(images) augmented samples + originals.

    Fills a single pre-allocated array rather than building a Python list and
    calling np.array() on it — at 768×768 the batch is ~9 GB, and the list route
    briefly holds two copies (~18 GB peak) which can OOM the host before training
    even starts. Augmentation order (hence the RNG sequence) is unchanged, so the
    result is identical and still deterministic.
    """
    n = len(images)
    h, w = images.shape[1], images.shape[2]
    out = np.empty((n * (1 + multiplier), h, w, 3), dtype=np.float32)
    out[:n] = images
    aug_boxes = [b.copy() for b in boxes_list]

    write = n
    for img, boxes in zip(images, boxes_list):
        for _ in range(multiplier):
            a_img, a_box = augment_single(img.copy(), boxes.copy())
            out[write] = a_img
            aug_boxes.append(a_box)
            write += 1

    return out, aug_boxes


# ---------------------------------------------------------------------------
# 3. Dense (FCOS-style) targets
# ---------------------------------------------------------------------------

def build_targets(boxes_list, grid=GRID):
    """Build dense per-cell targets from per-image box lists.

    A cell is a positive (regressing the GT box) when its centre is both inside
    the box *and* within CENTER_SAMPLING_RADIUS cells of the box centre — FCOS
    centre sampling.  A plate still yields several positive cells (a strong,
    stable signal, not one fragile peak), but only well-centred ones, so edge
    cells don't emit mislocated/duplicate boxes.  In overlap regions the
    *smaller* box wins (assigned last), so small plates aren't swallowed by
    large ones.

    Plates too small to localise/read (below IGNORE_MIN_W/H) are marked IGNORE
    (score = IGNORE_VALUE = -1) instead of positive: their cells are dropped from
    the objectness loss so tiny/unresolvable plates neither train false positives
    nor are counted as misses.

    Returns:
        score_t — [N, grid, grid, 1] objectness (1.0 at positive cells,
                  -1.0 at ignored cells, else 0)
        box_t   — [N, grid, grid, 4] GT box at each positive cell
                  (0 elsewhere; positive cells = box area > 0)
    """
    n = len(boxes_list)
    score_t = np.zeros((n, grid, grid, 1), dtype=np.float32)
    box_t = np.zeros((n, grid, grid, 4), dtype=np.float32)
    centres = (np.arange(grid, dtype=np.float32) + 0.5) / grid
    radius = CENTER_SAMPLING_RADIUS / grid  # centre-sampling radius in [0, 1] coords

    for k, boxes in enumerate(boxes_list):
        if len(boxes) == 0:
            continue
        # Assign largest boxes first so smaller boxes overwrite shared cells.
        areas = [(ymax - ymin) * (xmax - xmin) for ymin, xmin, ymax, xmax in boxes]
        for idx in np.argsort(areas)[::-1]:
            ymin, xmin, ymax, xmax = boxes[idx]
            # Centre-sampled band: inside the box, clamped to ±radius of centre.
            cy = (ymin + ymax) / 2
            cx = (xmin + xmax) / 2
            my = (centres >= max(ymin, cy - radius)) & (centres <= min(ymax, cy + radius))
            mx = (centres >= max(xmin, cx - radius)) & (centres <= min(xmax, cx + radius))
            mask = np.outer(my, mx)
            if not mask.any():
                # Box smaller than one cell — mark its centre cell.
                ci = int(np.clip((ymin + ymax) / 2 * grid, 0, grid - 1))
                cj = int(np.clip((xmin + xmax) / 2 * grid, 0, grid - 1))
                mask[ci, cj] = True
            if (xmax - xmin) < IGNORE_MIN_W or (ymax - ymin) < IGNORE_MIN_H:
                # Too small to localise/read → IGNORE these cells (drop from the
                # objectness loss). Only touch cells still marked background so a
                # real positive from a larger overlapping plate is never lost.
                bg = mask & (score_t[k, :, :, 0] == 0.0)
                score_t[k, :, :, 0][bg] = IGNORE_VALUE
                continue
            score_t[k, :, :, 0][mask] = 1.0
            box_t[k][mask] = [ymin, xmin, ymax, xmax]

    return score_t, box_t


# ---------------------------------------------------------------------------
# 4. Build the per-cell detection model
# ---------------------------------------------------------------------------

def _decode_boxes(geo):
    """Decode raw per-cell geometry → [B, G, G, 4] boxes [ymin, xmin, ymax, xmax].

    geo channels: [off_y, off_x, h_raw, w_raw].
      centre = cell_centre + tanh(off) * OFFSET_CELLS cells
               (range matches centre sampling so any positive cell can reach
                the true plate centre — all positives predict the same box)
      size   = sigmoid(h_raw|w_raw)            (normalised box height/width)
    """
    import tensorflow as tf
    off_y = tf.tanh(geo[..., 0:1]) * OFFSET_CELLS
    off_x = tf.tanh(geo[..., 1:2]) * OFFSET_CELLS
    h = tf.sigmoid(geo[..., 2:3])
    w = tf.sigmoid(geo[..., 3:4])

    gr = tf.range(GRID, dtype=tf.float32)
    cy_cell = (gr[:, tf.newaxis] + 0.5)        # [G, 1]
    cx_cell = (gr[tf.newaxis, :] + 0.5)        # [1, G]
    cy = (cy_cell[tf.newaxis, :, :, tf.newaxis] + off_y) / GRID
    cx = (cx_cell[tf.newaxis, :, :, tf.newaxis] + off_x) / GRID

    ymin = tf.clip_by_value(cy - h / 2, 0, 1)
    xmin = tf.clip_by_value(cx - w / 2, 0, 1)
    ymax = tf.clip_by_value(cy + h / 2, 0, 1)
    xmax = tf.clip_by_value(cx + w / 2, 0, 1)
    return tf.concat([ymin, xmin, ymax, xmax], axis=-1)


def build_model():
    """MobileNetV2 backbone + 96x96 per-cell detection head (at 768x768 input).

    Outputs (named, for the loss dict):
      score — [B, G, G, 1] sigmoid objectness heatmap
      boxes — [B, G, G, 4] decoded boxes [ymin, xmin, ymax, xmax] in [0, 1]
    """
    import tensorflow as tf

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    for layer in backbone.layers[:100]:
        layer.trainable = False

    x = backbone.output  # [B, 24, 24, 1280]
    x = tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    feat = tf.keras.layers.BatchNormalization()(x)  # [B, 24, 24, 128]

    # Mini-FPN: fuse deep semantics (×4 upsample) with a stride-8 skip so the
    # 96x96 map carries real high-resolution detail (8 px/cell) — essential for
    # localising small/distant plates that span only a couple of cells.
    skip = backbone.get_layer("block_6_expand_relu").output  # [B, 96, 96, 192]
    deep_up = tf.keras.layers.UpSampling2D(size=4, interpolation="bilinear")(feat)
    skip_red = tf.keras.layers.Conv2D(64, 1, activation="relu")(skip)
    fused = tf.keras.layers.Concatenate()([deep_up, skip_red])
    fused = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(fused)
    fused = tf.keras.layers.BatchNormalization()(fused)
    fused = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(fused)
    fused = tf.keras.layers.BatchNormalization()(fused)  # [B, 96, 96, 128]

    # Objectness heatmap. Bias init negative so early training starts with low
    # scores (most cells are background) — stabilises the focal loss.
    score = tf.keras.layers.Conv2D(
        1, 1, activation="sigmoid", name="score_map",
        bias_initializer=tf.keras.initializers.Constant(-4.6),  # sigmoid(-4.6)≈0.01
    )(fused)

    # Per-cell box geometry → decoded boxes.
    geo = tf.keras.layers.Conv2D(4, 1, name="geo")(fused)
    boxes = tf.keras.layers.Lambda(_decode_boxes, name="boxes_map")(geo)

    # Single fused output [B, G, G, 5] = [score, ymin, xmin, ymax, xmax].
    # Using ONE output (rather than two named outputs) sidesteps a Keras 3 quirk
    # where multi-output dict/list losses & metrics get mapped to the wrong
    # tensor (named outputs are reordered alphabetically internally), which
    # silently trains the wrong head.  det_loss/masked_iou slice the channels.
    det = tf.keras.layers.Concatenate(axis=-1, name="det")([score, boxes])
    return tf.keras.Model(inputs=backbone.input, outputs=det)


# ---------------------------------------------------------------------------
# Losses & metrics
# ---------------------------------------------------------------------------

def focal_loss(y_true, y_pred):
    """Focal loss on the objectness map (dense 0/1 targets).

    With hard targets the (1 - y_true)^4 term is 1 for negatives, so this
    reduces to gamma=2 focal loss: easy negatives are down-weighted by p^2,
    which handles the large negative/positive cell imbalance.  Normalised by
    the number of positive cells.
    """
    import tensorflow as tf
    y_pred = tf.clip_by_value(y_pred, 1e-4, 1.0 - 1e-4)
    pos_inds = tf.cast(tf.equal(y_true, 1.0), tf.float32)
    # Ignore cells carry a sentinel (IGNORE_VALUE = -1): they are neither positive
    # nor background, so tiny/unresolvable plates drop out of the objectness loss.
    neg_inds = tf.cast(tf.equal(y_true, 0.0), tf.float32)
    neg_weights = tf.pow(1.0 - y_true, 4.0)

    pos_loss = tf.math.log(y_pred) * tf.pow(1.0 - y_pred, 2.0) * pos_inds
    neg_loss = tf.math.log(1.0 - y_pred) * tf.pow(y_pred, 2.0) * neg_weights * neg_inds

    num_pos = tf.reduce_sum(pos_inds)
    loss = -(tf.reduce_sum(pos_loss) + tf.reduce_sum(neg_loss))
    return loss / tf.maximum(num_pos, 1.0)


def _giou(y_true, y_pred):
    """Per-cell GIoU on [..., 4] boxes [ymin, xmin, ymax, xmax] → [...]."""
    import tensorflow as tf
    ty1, tx1, ty2, tx2 = y_true[..., 0], y_true[..., 1], y_true[..., 2], y_true[..., 3]
    py1, px1, py2, px2 = y_pred[..., 0], y_pred[..., 1], y_pred[..., 2], y_pred[..., 3]

    inter = (tf.maximum(tf.minimum(ty2, py2) - tf.maximum(ty1, py1), 0)
             * tf.maximum(tf.minimum(tx2, px2) - tf.maximum(tx1, px1), 0))
    area_t = tf.maximum(ty2 - ty1, 0) * tf.maximum(tx2 - tx1, 0)
    area_p = tf.maximum(py2 - py1, 0) * tf.maximum(px2 - px1, 0)
    union = area_t + area_p - inter
    iou = inter / (union + 1e-7)

    enc = ((tf.maximum(ty2, py2) - tf.minimum(ty1, py1))
           * (tf.maximum(tx2, px2) - tf.minimum(tx1, px1)))
    return iou - (enc - union) / (enc + 1e-7)


def box_loss(y_true, y_pred):
    """Masked GIoU + Smooth-L1 box loss, active only at object centre cells."""
    import tensorflow as tf
    area_t = (y_true[..., 2] - y_true[..., 0]) * (y_true[..., 3] - y_true[..., 1])
    mask = tf.cast(area_t > 1e-6, tf.float32)            # [B, G, G]
    num = tf.maximum(tf.reduce_sum(mask), 1.0)

    giou = _giou(y_true, y_pred)                         # [B, G, G]
    diff = tf.abs(y_true - y_pred)
    smooth_l1 = tf.reduce_sum(
        tf.where(diff < 1.0, 0.5 * tf.square(diff), diff - 0.5), axis=-1)
    per_cell = (1.0 - giou) + 0.5 * smooth_l1
    return tf.reduce_sum(per_cell * mask) / num


def det_loss(y_true, y_pred):
    """Combined loss on the fused [B, G, G, 5] output.

    Channel 0 = objectness (focal loss), channels 1:5 = box (GIoU + Smooth-L1).
    """
    s_true, b_true = y_true[..., 0:1], y_true[..., 1:5]
    s_pred, b_pred = y_pred[..., 0:1], y_pred[..., 1:5]
    return focal_loss(s_true, s_pred) + 2.0 * box_loss(b_true, b_pred)


def masked_iou(y_true, y_pred):
    """Mean IoU at object centre cells — localisation quality metric.

    Operates on the box channels (1:5) of the fused output.
    """
    import tensorflow as tf
    yt, yp = y_true[..., 1:5], y_pred[..., 1:5]
    area_t = (yt[..., 2] - yt[..., 0]) * (yt[..., 3] - yt[..., 1])
    mask = tf.cast(area_t > 1e-6, tf.float32)
    inter = (tf.maximum(tf.minimum(yt[..., 2], yp[..., 2]) - tf.maximum(yt[..., 0], yp[..., 0]), 0)
             * tf.maximum(tf.minimum(yt[..., 3], yp[..., 3]) - tf.maximum(yt[..., 1], yp[..., 1]), 0))
    area_p = (yp[..., 2] - yp[..., 0]) * (yp[..., 3] - yp[..., 1])
    iou = inter / (area_t + area_p - inter + 1e-7)
    return tf.reduce_sum(iou * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def _set_global_seeds(seed=SEED):
    """Seed Python / NumPy / TensorFlow for a reproducible, deterministic export.

    The MODEL_CONTRACT requires a deterministic export (stały seed). Previously
    only `random` was seeded (in load_dataset); augmentation noise (np.random)
    and TF weight init were not, so retrains — and the exported weights — were not
    reproducible. `set_random_seed` seeds all three RNGs together.
    """
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)


def train():
    import tensorflow as tf

    _set_global_seeds()
    print("\n=== Loading data ===")
    train_imgs, train_boxes, val_imgs, val_boxes = load_dataset()

    print("\n=== Augmenting training data ===")
    train_imgs_aug, train_boxes_aug = augment_batch(train_imgs, train_boxes)
    print(f"After augmentation: {len(train_imgs_aug)} training samples")

    print("\n=== Building targets ===")
    train_score_t, train_box_t = build_targets(train_boxes_aug)
    train_det_t = np.concatenate([train_score_t, train_box_t], axis=-1)  # [N,G,G,5]

    print("\n=== Building model ===")
    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=det_loss,
        metrics=[masked_iou],
    )

    has_val = len(val_imgs) > 0
    print("\n=== Training ===")
    if has_val:
        val_score_t, val_box_t = build_targets(val_boxes)
        val_det_t = np.concatenate([val_score_t, val_box_t], axis=-1)
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_masked_iou", mode="max",
                patience=20, factor=0.5, min_lr=1e-6,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_masked_iou", mode="max",
                patience=60, restore_best_weights=True,
            ),
        ]
        model.fit(
            train_imgs_aug, train_det_t,
            validation_data=(val_imgs, val_det_t),
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks,
        )
        results = model.evaluate(val_imgs, val_det_t)
        print(f"Val results: {dict(zip(model.metrics_names, results))}")
    else:
        callbacks = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="masked_iou", mode="max",
                patience=25, factor=0.5, min_lr=1e-6,
            ),
        ]
        model.fit(
            train_imgs_aug, train_det_t,
            epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=callbacks,
        )

    return model


# ---------------------------------------------------------------------------
# 5. Convert to TFLite with SSD output format (builtin-op peak-NMS)
# ---------------------------------------------------------------------------

def _build_keras_wrapper(trained_model):
    """Wrap the per-cell model in a 4-output SSD-style decoder.

    Decoding uses only TFLite builtin ops:
      non_max_suppression_padded  → merges the many overlapping per-cell boxes
                                     of each plate into one (lowers to builtin
                                     NMS, no Flex), padded to MAX_DETECTIONS
      gather                      → their boxes/scores
    so the exported model needs no Flex / SELECT_TF_OPS to run in MediaPipe.
    """
    import tensorflow as tf

    inp = tf.keras.Input(shape=(INPUT_SIZE, INPUT_SIZE, 3), batch_size=1, name="image")
    det = trained_model(inp)  # [1, G, G, 5] = [score, ymin, xmin, ymax, xmax]

    def postprocess(det):
        scores = tf.reshape(det[..., 0], [GRID * GRID])       # [G*G]
        flat_boxes = tf.reshape(det[..., 1:5], [GRID * GRID, 4])

        sel, num_valid = tf.image.non_max_suppression_padded(
            flat_boxes, scores, max_output_size=MAX_DETECTIONS,
            iou_threshold=NMS_IOU_THRESH, score_threshold=EXPORT_SCORE_THRESH,
            pad_to_max_output_size=True)
        gathered_boxes = tf.gather(flat_boxes, sel)           # [MAX_DET, 4]
        gathered_scores = tf.gather(scores, sel)              # [MAX_DET]
        # Zero out the padded slots (indices past num_valid gather box 0).
        valid = tf.cast(tf.range(MAX_DETECTIONS) < num_valid, tf.float32)
        gathered_scores = gathered_scores * valid

        det_boxes = tf.reshape(gathered_boxes, [1, MAX_DETECTIONS, 4])
        det_scores = tf.reshape(gathered_scores, [1, MAX_DETECTIONS])
        det_classes = tf.zeros([1, MAX_DETECTIONS], dtype=tf.float32)
        num_det = tf.reshape(tf.cast(num_valid, tf.float32), [1])
        return [det_boxes, det_classes, det_scores, num_det]

    outs = tf.keras.layers.Lambda(postprocess)(det)
    det_boxes = tf.keras.layers.Lambda(lambda t: t, name="detection_boxes")(outs[0])
    det_classes = tf.keras.layers.Lambda(lambda t: t, name="detection_classes")(outs[1])
    det_scores = tf.keras.layers.Lambda(lambda t: t, name="detection_scores")(outs[2])
    num_det = tf.keras.layers.Lambda(lambda t: t, name="num_detections")(outs[3])

    return tf.keras.Model(inputs=inp, outputs=[det_boxes, det_classes, det_scores, num_det])


def convert_to_tflite(trained_model):
    """Export as TFLite with the 4-tensor SSD output format MediaPipe expects.

    Output order after the flatbuffer fix:
      0: detection_boxes    [1, N, 4]
      1: detection_classes  [1, N]
      2: detection_scores   [1, N]
      3: num_detections     [1]
    """
    import tensorflow as tf
    from tensorflow.lite.tools import flatbuffer_utils

    os.makedirs(EXPORT_DIR, exist_ok=True)

    wrapper = _build_keras_wrapper(trained_model)

    test_input = np.random.rand(1, INPUT_SIZE, INPUT_SIZE, 3).astype(np.float32)
    test_out = wrapper(test_input)
    print(f"Wrapper test: boxes[0]={test_out[0].numpy().flatten()[:4]}, "
          f"top_score={test_out[2].numpy().flatten()[0]:.4f}, "
          f"num_det={test_out[3].numpy().flatten()[0]:.0f}")

    converter = tf.lite.TFLiteConverter.from_keras_model(wrapper)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    # Keep strictly to TFLite builtins — fail loudly if anything needs Flex,
    # because MediaPipe ObjectDetector on Android has no Flex delegate.
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = bytearray(converter.convert())

    # --- Fix output tensor order in the flatbuffer ---
    model_obj = flatbuffer_utils.read_model_from_bytearray(tflite_bytes)
    subgraph = model_obj.subgraphs[0]

    output_indices = list(subgraph.outputs)
    tensor_info = [(idx, tuple(subgraph.tensors[idx].shape)) for idx in output_indices]

    boxes_idx = num_det_idx = None
    flat_indices = []
    for idx, shape in tensor_info:
        if len(shape) == 3 and shape[-1] == 4:
            boxes_idx = idx
        elif len(shape) == 1:
            num_det_idx = idx
        else:
            flat_indices.append(idx)

    seen, unique_flat = set(), []
    for idx in flat_indices:
        if idx not in seen:
            seen.add(idx)
            unique_flat.append(idx)
    if len(unique_flat) >= 2:
        classes_idx, scores_idx = unique_flat[0], unique_flat[1]
    else:
        classes_idx = scores_idx = unique_flat[0]

    desired_order = [boxes_idx, classes_idx, scores_idx, num_det_idx]
    print(f"Reordering outputs: {output_indices} -> {desired_order}")
    subgraph.outputs = desired_order

    tflite_fixed = flatbuffer_utils.convert_object_to_bytearray(model_obj)

    raw_path = os.path.join(EXPORT_DIR, "model_raw.tflite")
    with open(raw_path, "wb") as f:
        f.write(tflite_fixed)
    print(f"Raw TFLite saved: {raw_path} ({len(tflite_fixed) / 1024 / 1024:.2f} MB)")

    interp = tf.lite.Interpreter(model_content=bytes(tflite_fixed))
    interp.allocate_tensors()
    print("TFLite output tensors (after fix):")
    for i, d in enumerate(interp.get_output_details()):
        print(f"  [{i}] {d['name']}, shape={d['shape']}")

    interp.set_tensor(interp.get_input_details()[0]["index"], test_input)
    interp.invoke()
    for i, d in enumerate(interp.get_output_details()):
        print(f"  [{i}] value={interp.get_tensor(d['index']).flatten()}")

    return raw_path


# ---------------------------------------------------------------------------
# 6. Add MediaPipe metadata
# ---------------------------------------------------------------------------

def _patch_mediapipe_cc():
    """Create stub for the missing mediapipe.tasks.cc C++ extension on Windows."""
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
    """Add MediaPipe ObjectDetector metadata to the TFLite model."""
    _patch_mediapipe_cc()

    from mediapipe.tasks.python.metadata.metadata_writers import (
        metadata_writer,
        metadata_info,
        writer_utils,
    )

    with open(raw_tflite_path, "rb") as f:
        model_buf = bytearray(f.read())

    labels = ["license_plate"]
    label_file_path = os.path.join(EXPORT_DIR, "labels.txt")
    with open(label_file_path, "w") as f:
        f.write("\n".join(labels))

    label_files = [metadata_info.LabelFileMd(file_path=label_file_path, locale="en")]
    content_range = metadata_info.ValueRangeMd(min_value=2, max_value=2)

    location_md = metadata_info.LocationTensorMd(
        name="location", description="The locations of the detected boxes.",
        content_range_md=content_range,
    )
    category_md = metadata_info.CategoryTensorMd(
        name="category", description="The categories of the detected boxes.",
        label_files=label_files, content_range_md=content_range,
    )
    score_md = metadata_info.ClassificationTensorMd(
        name="score", description="The scores of the detected boxes.",
        content_range_md=content_range,
    )
    number_md = metadata_info.TensorMd(
        name="number of detections", description="The number of the detected boxes.",
    )

    writer = metadata_writer.MetadataWriter(model_buf)
    writer.add_general_info("ObjectDetector", "Detect license plates in images.")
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
        fallback = os.path.join(EXPORT_DIR, "model.tflite")
        shutil.copy2(raw_path, fallback)
        print(f"  Copied to: {fallback}")
