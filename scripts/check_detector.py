#!/usr/bin/env python3
"""Check that the shipped ONNX nose detector loads and matches the app contract.

The apps load ``checkpoints/nose_detector.onnx`` through ``cv2.dnn`` and decode
YOLOv8-style output in ``nose_detector.py``. This script verifies, on a
deterministic synthetic frame, that:

  1. the file loads in OpenCV DNN (the runtime the apps actually use),
  2. the output tensor has the YOLOv8 contract (1, 4 + classes, 8400),
  3. decoded boxes stay inside the image and confidences are in [0, 1],
  4. digging the raw output through ``NoseDetector._parse_yolo_outputs`` works.

With ``--compare`` it also reports whether two exports produce identical
output. ``checkpoints/best.onnx`` and ``checkpoints/nose_detector.onnx`` are
*fixed-geometry exports of different training runs*; the comparison documents
that they are not interchangeable, so it is informational only.

Usage:
    python scripts/check_detector.py
    python scripts/check_detector.py --compare checkpoints/best.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(REPO_ROOT, "checkpoints", "nose_detector.onnx")
EXPECTED_SHAPE = (1, 5, 8400)  # 4 box coords + 1 nose class, 8400 anchors at 640px

sys.path.insert(0, os.path.join(REPO_ROOT, "vidog_pure_cosine_similarity"))


def _load_nose_detector_module():
    path = os.path.join(REPO_ROOT, "vidog_pure_cosine_similarity", "nose_detector.py")
    spec = importlib.util.spec_from_file_location("_dogid_nose_detector", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _synthetic_frame(seed: int = 0, width: int = 640, height: int = 480) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _forward(cv2, net, frame: np.ndarray, input_size: int = 640) -> np.ndarray:
    blob = cv2.dnn.blobFromImage(
        frame, scalefactor=1.0 / 255.0, size=(input_size, input_size), swapRB=False, crop=False
    )
    net.setInput(blob)
    return np.asarray(net.forward())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="detector to check")
    parser.add_argument("--compare", help="second ONNX export to compare against")
    parser.add_argument("--seed", type=int, default=0, help="synthetic frame seed")
    args = parser.parse_args(argv)

    try:
        import cv2
    except ImportError:
        print("[FAIL] OpenCV is not installed; install requirements.txt first.")
        return 2

    if not os.path.exists(args.model):
        print(f"[FAIL] {args.model} not found.")
        return 2

    print(f"[INFO] model      {args.model}")
    print(f"[INFO] sha256     {_sha256(args.model)}")
    print(f"[INFO] opencv     {cv2.__version__}")

    net = cv2.dnn.readNetFromONNX(args.model)
    frame = _synthetic_frame(args.seed)
    output = _forward(cv2, net, frame)
    print(f"[INFO] output     shape={output.shape} dtype={output.dtype}")

    problems = []
    if output.shape != EXPECTED_SHAPE:
        problems.append(
            f"unexpected output shape {output.shape}; nose_detector.py decodes {EXPECTED_SHAPE}"
        )

    module = _load_nose_detector_module()
    detector = module.NoseDetector.__new__(module.NoseDetector)
    detector.input_size = 640
    detector.confidence_threshold = 0.0  # decode everything for a geometry check
    boxes = detector._parse_yolo_outputs(output, frame.shape[1], frame.shape[0])
    print(f"[INFO] decoded    {len(boxes)} raw box(es) at confidence 0.0")

    height, width = frame.shape[:2]
    for bbox, confidence in boxes:
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            problems.append(f"box outside frame: {bbox}")
            break
        if not (0.0 <= confidence <= 1.0):
            problems.append(f"confidence out of range: {confidence}")
            break

    result = module.NoseDetector(weights_path=args.model)
    crop = result.detect_and_crop(module.Image.fromarray(frame) if hasattr(module, "Image") else None)
    if crop is None:
        print("[WARN] could not run detect_and_crop (PIL unavailable)")
    else:
        print(
            f"[INFO] runtime    has_model={result.has_model} source={crop.source} "
            f"conf={crop.confidence:.3f} crop={crop.crop.size}"
        )

    if args.compare:
        if not os.path.exists(args.compare):
            problems.append(f"comparison model missing: {args.compare}")
        else:
            other = _forward(cv2, cv2.dnn.readNetFromONNX(args.compare), frame)
            if np.array_equal(output, other):
                print("[INFO] compare    outputs are byte-identical")
            else:
                diff = np.abs(output.astype(np.float64) - other.astype(np.float64))
                print(
                    f"[INFO] compare    outputs differ: max|diff|={diff.max():.3e}, "
                    f"mean|diff|={diff.mean():.3e} (different exports, not interchangeable)"
                )

    if problems:
        for problem in problems:
            print(f"[FAIL] {problem}")
        return 1

    print("[PASS] detector loads and matches the app's output contract.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
