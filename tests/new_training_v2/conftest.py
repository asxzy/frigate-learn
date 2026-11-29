"""Fixture registration for the independent training pipeline tests.

This directory is a package (``__init__.py`` present), so pytest imports this
module as ``tests.new_training_v2.conftest`` rather than the bare ``conftest``.
That matters: the repository's existing tests do ``from conftest import
make_config_file``, which resolves through ``sys.modules["conftest"]``, and an
unqualified nested conftest used to occupy that name and break collection
(decision D-017).

Fixtures live in :mod:`tests.new_training_v2.plugin` so they are plain,
directly importable functions; this module only re-exports them into pytest's
fixture namespace.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.new_training_v2.plugin import (  # noqa: F401,E402
    pytest_configure,
    synthetic_dataset,
    synthetic_dataset_no_manifest,
)
