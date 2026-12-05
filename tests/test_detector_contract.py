"""YOLOv8 output decoding and ONNX export contract.

``nose_detector.py`` decodes a (1, 5, 8400) tensor by transposing it and
reading ``x, y, w, h, confidence`` rows. A swapped export or a changed opset
would silently produce nonsense crops, which is what these tests catch.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = REPO_ROOT / "checkpoints" / "nose_detector.onnx"

EXPECTED_SHAPE = (1, 5, 8400)


def load_nose_detector():
    path = REPO_ROOT / "vidog_pure_cosine_similarity" / "nose_detector.py"
    spec = importlib.util.spec_from_file_location("_nd_contract", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def detector_stub(module, confidence: float = 0.0):
    detector = module.NoseDetector.__new__(module.NoseDetector)
    detector.input_size = 640
    detector.confidence_threshold = confidence
    return detector


def yolo_tensor(rows: list[list[float]], anchors: int = 16) -> np.ndarray:
    """Build a (1, 5, N) YOLOv8-style output from [x, y, w, h, conf] rows.

    Real exports carry thousands of anchors and the decoder uses the tensor
    shape to decide whether to transpose, so pad to a realistic width.
    """
    tensor = np.zeros((5, max(anchors, len(rows))), dtype=np.float32)
    tensor[:, : len(rows)] = np.asarray(rows, dtype=np.float32).T
    return tensor[None, :, :]


def test_decodes_normalized_boxes():
    module = load_nose_detector()
    detector = detector_stub(module, confidence=0.6)
    # centre (0.5, 0.5), 20% x 20% of the frame, high confidence
    output = yolo_tensor([[0.5, 0.5, 0.2, 0.2, 0.9], [0.1, 0.1, 0.05, 0.05, 0.2]])

    boxes = detector._parse_yolo_outputs(output, orig_w=800, orig_h=600)

    assert len(boxes) == 1, "low-confidence row must be filtered out"
    (x1, y1, x2, y2), confidence = boxes[0]
    assert confidence == pytest.approx(0.9, abs=1e-6)
    assert (x1, y1, x2, y2) == (320, 240, 480, 360)
    assert 0 <= x1 < x2 <= 800 and 0 <= y1 < y2 <= 600


def test_scales_pixel_space_boxes_from_model_input():
    module = load_nose_detector()
    detector = detector_stub(module)
    # pixel coordinates in 640-space; frame is 2x larger
    output = yolo_tensor([[320.0, 240.0, 64.0, 64.0, 0.75]])

    boxes = detector._parse_yolo_outputs(output, orig_w=1280, orig_h=960)

    assert len(boxes) == 1
    (x1, y1, x2, y2), _ = boxes[0]
    assert (x1, y1, x2, y2) == (576, 312, 704, 408)


def test_rejects_degenerate_and_out_of_frame_boxes():
    module = load_nose_detector()
    detector = detector_stub(module)
    output = yolo_tensor([[0.5, 0.5, 0.0, 0.0, 0.9]])  # zero area

    assert detector._parse_yolo_outputs(output, orig_w=640, orig_h=480) == []


def test_row_confidence_handles_multiclass_exports():
    module = load_nose_detector()

    assert module.NoseDetector._row_confidence(np.array([0, 0, 0, 0, 0.8])) == pytest.approx(0.8)
    assert module.NoseDetector._row_confidence(
        np.array([0, 0, 0, 0, 0.8, 0.5])
    ) == pytest.approx(0.8)
    # 84/85-column exports store objectness then per-class scores
    assert module.NoseDetector._row_confidence(
        np.array([0, 0, 0, 0, 0.5, 0.0, 0.9])
    ) == pytest.approx(0.45)


def test_center_fallback_crop_stays_in_frame():
    module = load_nose_detector()

    bbox = module.NoseDetector._center_bbox((800, 600), 0.55)

    x1, y1, x2, y2 = bbox
    assert 0 <= x1 < x2 <= 800 and 0 <= y1 < y2 <= 600


def test_shipped_onnx_matches_contract():
    cv2 = pytest.importorskip("cv2")
    if not MODEL.exists():
        pytest.skip("checkpoints/nose_detector.onnx not present")

    net = cv2.dnn.readNetFromONNX(str(MODEL))
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640), swapRB=False, crop=False)
    net.setInput(blob)
    output = np.asarray(net.forward())

    assert output.shape == EXPECTED_SHAPE
    assert np.isfinite(output).all()
