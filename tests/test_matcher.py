"""Unit tests for PureCosineMatcher decision rules.

These pin the thresholds the apps depend on: 0.68 open-set gate, 0.78 match
gate, 0.82 stricter body-only gate, 80/20 nose-body fusion and the 85/15
nose-face blend inside the nose stream.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from matcher import PureCosineMatcher


DIM = 8


def unit(*values) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float32)
    vec[: len(values)] = values
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def orthogonal(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def write_dog(gallery, name, nose=None, face=None, body=None, gender=None) -> None:
    dog_dir = gallery / name
    dog_dir.mkdir(parents=True)
    if nose is not None:
        payload = {"nose_vectors": np.asarray(nose, dtype=np.float32)}
        if face is not None:
            payload["face_vectors"] = np.asarray(face, dtype=np.float32)
        np.savez(dog_dir / "nose_vectors.npz", **payload)
    if body is not None:
        np.savez(dog_dir / "body_vectors.npz", body_vectors=np.asarray(body, dtype=np.float32))
    if gender is not None:
        (dog_dir / "meta.json").write_text(json.dumps({"gender": gender}), encoding="utf-8")


def matcher(gallery) -> PureCosineMatcher:
    return PureCosineMatcher(gallery_dir=str(gallery))


def test_exact_nose_embedding_matches(tmp_path):
    nose = unit(1.0)
    write_dog(tmp_path, "rex", nose=[nose])

    best, candidates = matcher(tmp_path).match(query_nose_emb=nose)

    assert best is not None
    assert best.dog_name == "rex"
    assert best.status == "MATCH"
    assert best.rule_applied == "NOSE_ONLY_100"
    assert best.cosine_score == pytest.approx(1.0, abs=1e-5)
    assert best.body_score is None
    assert len(candidates) == 1


def test_orthogonal_embedding_is_unknown(tmp_path):
    write_dog(tmp_path, "rex", nose=[unit(1.0)])

    best, candidates = matcher(tmp_path).match(query_nose_emb=unit(0.0, 1.0))

    assert best is None
    assert [c.status for c in candidates] == ["UNKNOWN"]
    assert candidates[0].cosine_score < 0.68


def test_similarity_between_gates_is_low_confidence(tmp_path):
    angle = math.acos(0.72)
    query = np.zeros(DIM, dtype=np.float32)
    query[0], query[1] = math.cos(angle), math.sin(angle)
    write_dog(tmp_path, "rex", nose=[unit(1.0)])

    best, _ = matcher(tmp_path).match(query_nose_emb=query)

    assert best is not None
    assert best.status == "LOW_CONFIDENCE"
    assert best.cosine_score == pytest.approx(0.72, abs=1e-5)


def test_body_only_uses_stricter_gate(tmp_path):
    query = unit(1.0)
    body_sim_080 = unit(0.8, 0.6)  # cosine 0.8 against unit(1, 0)
    write_dog(tmp_path, "rex", body=[body_sim_080])

    best, _ = matcher(tmp_path).match(query_body_emb=query)

    assert best is not None
    assert best.rule_applied == "BODY_ONLY_100"
    assert best.cosine_score == pytest.approx(0.80, abs=1e-5)
    # 0.80 clears the 0.78 nose gate but sits below the 0.82 body-only gate.
    assert best.status == "LOW_CONFIDENCE"
    assert best.nose_score is None


def test_nose_and_body_fuse_eighty_twenty(tmp_path):
    query = unit(1.0)
    write_dog(tmp_path, "rex", nose=[query], body=[unit(0.5, math.sqrt(0.75))])

    best, _ = matcher(tmp_path).match(query_nose_emb=query, query_body_emb=query)

    assert best is not None
    assert best.rule_applied == "NOSE_80_BODY_20"
    assert best.nose_score == pytest.approx(1.0, abs=1e-5)
    assert best.body_score == pytest.approx(0.5, abs=1e-5)
    assert best.cosine_score == pytest.approx(0.8 * 1.0 + 0.2 * 0.5, abs=1e-5)


def test_nose_stream_blends_face_vector(tmp_path):
    query = unit(1.0)
    write_dog(tmp_path, "face_aligned", nose=[query], face=[query])
    write_dog(tmp_path, "face_miss", nose=[query], face=[unit(0.0, 1.0)])

    _, candidates = matcher(tmp_path).match(query_nose_emb=query, query_face_emb=query)
    scores = {c.dog_name: c.cosine_score for c in candidates}

    assert scores["face_aligned"] == pytest.approx(1.0, abs=1e-5)
    # Gallery face embedding orthogonal to the query face: 0.85 * nose + 0.15 * 0
    assert scores["face_miss"] == pytest.approx(0.85, abs=1e-5)


def test_dimension_mismatch_skips_modality(tmp_path):
    write_dog(tmp_path, "rex", nose=[np.ones(4, dtype=np.float32)])

    best, candidates = matcher(tmp_path).match(query_nose_emb=unit(1.0))

    assert best is None
    assert candidates[0].rule_applied == "NO_DATA"
    assert candidates[0].status == "UNKNOWN"


def test_gender_filter_excludes_other_dog(tmp_path):
    query = unit(1.0)
    write_dog(tmp_path, "male_dog", nose=[query], gender="male")
    write_dog(tmp_path, "female_dog", nose=[unit(0.0, 1.0)], gender="female")

    best, candidates = matcher(tmp_path).match(query_nose_emb=query, gender="female")

    assert [c.dog_name for c in candidates] == ["female_dog"]
    assert best is None  # the matching male dog was filtered out


def test_missing_gallery_returns_empty(tmp_path):
    best, candidates = matcher(tmp_path / "nope").match(query_nose_emb=unit(1.0))

    assert best is None
    assert candidates == []


def test_zero_vector_query_is_rejected(tmp_path):
    write_dog(tmp_path, "rex", nose=[unit(1.0)])

    best, candidates = matcher(tmp_path).match(query_nose_emb=np.zeros(DIM, dtype=np.float32))

    assert best is None
    assert candidates == []
