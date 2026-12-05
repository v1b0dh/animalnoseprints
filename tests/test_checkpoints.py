"""Tests for weight distribution and integrity.

The 1024-d backbone checkpoints live on the ``weights-v2`` release; only the
nose detector is tracked. These tests keep the manifest, the fetch script and
the files on disk in agreement.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = REPO_ROOT / "checkpoints"
MANIFEST = CHECKPOINTS / "SHA256SUMS"
FETCH_SCRIPT = REPO_ROOT / "scripts" / "fetch_weights.py"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

RELEASED = ("teacher_best.pth", "dnnet_v3_best.pth", "best.onnx")
TRACKED_RUNTIME = "nose_detector.onnx"


def parse_manifest() -> tuple[dict[str, str], str | None]:
    entries: dict[str, str] = {}
    release_tag = None
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            match = re.match(r"#\s*release-tag:\s*(\S+)", line)
            if match:
                release_tag = match.group(1)
            continue
        digest, name = line.split()
        entries[name] = digest.lower()
    return entries, release_tag


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_manifest_exists_and_is_well_formed():
    entries, _ = parse_manifest()

    assert entries, "checksum manifest is empty"
    for name, digest in entries.items():
        assert SHA256_RE.match(digest), f"{name} has a malformed digest"
        assert "/" not in name, f"{name} should be a bare filename"


def test_manifest_covers_every_shipped_weight():
    entries, _ = parse_manifest()

    for name in RELEASED + (TRACKED_RUNTIME,):
        assert name in entries, f"{name} missing from checksums"


def test_manifest_tag_matches_fetch_script():
    _, release_tag = parse_manifest()
    source = FETCH_SCRIPT.read_text(encoding="utf-8")

    assert release_tag, "manifest does not declare a release tag"
    assert f'RELEASE_TAG = "{release_tag}"' in source
    assert "releases/download/" in source


def test_fetch_script_lists_the_released_files():
    spec = importlib.util.spec_from_file_location("_fetch_weights", FETCH_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    assert tuple(module.RELEASED_FILES) == RELEASED


def test_tracked_detector_is_present_and_matches_manifest():
    entries, _ = parse_manifest()
    path = CHECKPOINTS / TRACKED_RUNTIME

    assert path.is_file(), "checkpoints/nose_detector.onnx is tracked and must exist"
    assert sha256(path) == entries[TRACKED_RUNTIME]


def test_every_present_checkpoint_matches_manifest():
    entries, _ = parse_manifest()

    for path in sorted(CHECKPOINTS.iterdir()):
        if not path.is_file() or path.name not in entries:
            continue
        assert sha256(path) == entries[path.name], f"{path.name} does not match SHA256SUMS"


@pytest.mark.parametrize("variant", ["vidog_pure_cosine_similarity", "vidog_train_model"])
def test_detector_default_resolves_to_shared_checkpoint(variant):
    import inspect

    module_path = REPO_ROOT / variant / "nose_detector.py"
    spec = importlib.util.spec_from_file_location(f"_nd_{variant}", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    default = inspect.signature(module.NoseDetector.__init__).parameters["weights_path"].default
    assert Path(default) == CHECKPOINTS / TRACKED_RUNTIME
