"""Standalone script: add MediaPipe ObjectDetector metadata to model_raw.tflite.

Run this in WSL where mediapipe works correctly:
    python3 add_metadata.py
"""

import os
import sys
import types

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPORT_DIR = os.path.join(PROJECT_DIR, "exported_model")
RAW_MODEL = os.path.join(EXPORT_DIR, "model_raw.tflite")


def _patch_mediapipe_cc():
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


def add_metadata(raw_tflite_path):
    _patch_mediapipe_cc()

    from mediapipe.tasks.python.metadata.metadata_writers import (
        metadata_writer,
        metadata_info,
        writer_utils,
    )

    with open(raw_tflite_path, "rb") as f:
        model_buf = bytearray(f.read())

    label_file_path = os.path.join(EXPORT_DIR, "labels.txt")
    with open(label_file_path, "w") as f:
        f.write("license_plate")

    label_files = [metadata_info.LabelFileMd(file_path=label_file_path, locale="en")]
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
    print(f"model.tflite ({size_mb:.2f} MB) — metadane dodane pomyslnie")
    print(f"metadata.json zapisany")


if __name__ == "__main__":
    if not os.path.exists(RAW_MODEL):
        print(f"Nie znaleziono: {RAW_MODEL}")
        sys.exit(1)
    print(f"Wczytuje: {RAW_MODEL}")
    add_metadata(RAW_MODEL)
