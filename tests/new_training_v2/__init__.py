"""Test package for the independent training pipeline.

``new_training`` lives at the repository root while the repo's pytest
``pythonpath`` only covers ``src``, so the root is added to ``sys.path`` here.

Fixtures are re-exported from :mod:`tests.new_training_v2.plugin` rather than
being defined in a nested ``conftest.py``: pytest imports conftest modules by
basename, and ``tests/new_training_v2/conftest.py`` would shadow
``tests/conftest.py`` (which the existing suite imports as
``from conftest import make_config_file``).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from .plugin import (  # noqa: F401,E402
    pytest_configure,
    synthetic_dataset,
    synthetic_dataset_no_manifest,
)
