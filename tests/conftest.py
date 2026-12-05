"""Shared pytest configuration.

The variant packages use flat imports (``from matcher import ...``), so the
pure-cosine directory goes on ``sys.path`` for the tests that import them.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PURE_COSINE = REPO_ROOT / "vidog_pure_cosine_similarity"

for path in (PURE_COSINE,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
