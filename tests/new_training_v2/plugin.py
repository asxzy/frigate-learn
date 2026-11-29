"""Test configuration for the independent training pipeline tests.

``new_training`` lives at the repository root while the repo's pytest
``pythonpath`` only covers ``src``, so the root is added here.

This file is deliberately NOT named ``conftest.py``: pytest imports every
conftest by module basename, and a nested ``tests/new_training/conftest.py``
would shadow ``tests/conftest.py`` (which the existing suite imports as
``from conftest import make_config_file``). The root-level
``tests/new_training_v2/`` package pulls these fixtures in explicitly instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers", "slow: integration tests that build or train a real model"
    )


def _write_image(path: Path, width: int = 320, height: int = 240) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), (32, 64, 96)).save(path)


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    """A 3-camera, 2-class dataset version with train/val/test splits.

    Layout matches ``frigate_learn.dataset.builder``:

        <root>/dataset.yaml
        <root>/images/<split>/<sample_id>.jpg
        <root>/labels/<split>/<sample_id>.txt
        <root>/manifest.jsonl
    """
    root = tmp_path / "datasets" / "v001"
    names = {0: "person", 1: "cat"}
    records = []
    plan = {
        "cam-a": ["train", "train", "train", "train", "val", "test"],
        "cam-b": ["train", "train", "val", "test"],
        "cam-c": ["train", "val"],
    }
    index = 0
    for camera, splits in plan.items():
        for offset, split in enumerate(splits):
            sample_id = f"{camera}-{offset:03d}"
            label = "person" if index % 3 else "cat"
            class_id = 0 if label == "person" else 1
            image = root / "images" / split / f"{sample_id}.jpg"
            _write_image(image)
            label_path = root / "labels" / split / f"{sample_id}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            cx = 0.3 + 0.05 * (index % 5)
            label_path.write_text(f"{class_id} {cx:.4f} 0.5 0.2 0.2\n", encoding="utf-8")
            records.append(
                {
                    "sample_id": sample_id,
                    "image": image.name,
                    "camera": camera,
                    "timestamp": 1_700_000_000 + index * 3600,
                    "split": split,
                    "source": "frigate",
                    "verified": True,
                    "labels": [label],
                }
            )
            index += 1

    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (root / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in records) + "\n",
        encoding="utf-8",
    )
    for split in ("train", "val", "test"):
        ids = [r["sample_id"] for r in records if r["split"] == split]
        (root / f"{split}.txt").write_text(
            "\n".join(ids) + ("\n" if ids else ""), encoding="utf-8"
        )
    return root


@pytest.fixture
def synthetic_dataset_no_manifest(tmp_path: Path) -> Path:
    """Same layout but without manifest.jsonl: no camera metadata available."""
    root = tmp_path / "datasets" / "v002"
    for split in ("train", "val"):
        for offset in range(3):
            sample_id = f"s{offset}"
            _write_image(root / "images" / split / f"{sample_id}.jpg")
            label_path = root / "labels" / split / f"{sample_id}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "person", 1: "cat"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root
