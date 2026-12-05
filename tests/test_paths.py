"""Guards for the shared-checkpoint path resolution.

Both variants previously looked for weights inside their own directory; the
apps and API now resolve ``checkpoints/`` from the repository root. These tests
fail if that regresses or a variant-local path creeps back in.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

APPS = (
    "vidog_pure_cosine_similarity/app.py",
    "vidog_pure_cosine_similarity/api.py",
    "vidog_train_model/app.py",
)


def checkpoint_assignments(source: str) -> list[ast.AST]:
    tree = ast.parse(source)
    values = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "CHECKPOINTS_DIR":
                    values.append(node.value)
    return values


@pytest.mark.parametrize("relative_path", APPS)
def test_checkpoints_dir_comes_from_repo_root(relative_path):
    source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
    values = checkpoint_assignments(source)

    assert values, f"{relative_path} no longer defines CHECKPOINTS_DIR"
    for value in values:
        names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
        assert "REPO_ROOT" in names, f"{relative_path} CHECKPOINTS_DIR must derive from REPO_ROOT"
        assert "CUR_DIR" not in names, (
            f"{relative_path} CHECKPOINTS_DIR must not resolve inside the variant directory"
        )


@pytest.mark.parametrize("relative_path", APPS)
def test_no_variant_local_checkpoint_paths(relative_path):
    source = (REPO_ROOT / relative_path).read_text(encoding="utf-8")

    assert 'os.path.join(CUR_DIR, "checkpoints")' not in source
