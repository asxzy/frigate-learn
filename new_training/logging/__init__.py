"""Run directory management, manifest and experiment logging.

Three concerns, kept apart on purpose:

* :mod:`new_training.logging.artifacts` — where things live and atomic writes
  of the small JSON/YAML run metadata;
* :mod:`new_training.logging.manifest` — the reproducibility record (code
  revision, library versions, dataset identity, resolved config hash);
* :mod:`new_training.logging.experiment_logger` — the three append-only streams
  under ``<run>/logs/``.

Nothing here imports torch, so the logging layer works on a collection-only
install.
"""

from __future__ import annotations

__all__: list[str] = []
