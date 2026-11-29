"""Padding negatives: pool split, variant generation, caps, opt-out."""

from __future__ import annotations

from PIL import Image

from frigate_learn.dataset.padding import (
    DEGENERATE_NEGATIVE_SOURCE,
    PADDING_NEGATIVE_SOURCE,
    POOL_SEED,
    PROBE_POOL,
    TRAIN_POOL,
    degenerate_negatives,
    padding_negatives,
    padding_pool,
    split_by_pool,
)


def _write_tile(path, colour=(40, 90, 140), size=(320, 320)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)
    return path


def test_pool_split_is_deterministic_and_partitioned():
    ids = [f"bg_{i:03d}" for i in range(64)]
    first = split_by_pool(ids)
    second = split_by_pool(ids)
    assert first == second
    assert set(first[TRAIN_POOL]) | set(first[PROBE_POOL]) == set(ids)
    assert not set(first[TRAIN_POOL]) & set(first[PROBE_POOL])
    assert first[TRAIN_POOL] and first[PROBE_POOL]


def test_pool_split_depends_on_the_seed_only_via_the_module_default():
    sample_id = "bg_000"
    assert padding_pool(sample_id) == padding_pool(sample_id, POOL_SEED)
    assert padding_pool(sample_id, "other-seed") in (TRAIN_POOL, PROBE_POOL)


def test_degenerate_negatives_cover_solids_blank_and_all_pad(tmp_path, config):
    variants = degenerate_negatives(config, tmp_path / "out", image_size=64)
    names = [v.name for v in variants]
    assert {"solid_0", "solid_16", "solid_114", "solid_255"} <= set(names)
    assert {"blank_letterbox", "blank_blown_out", "all_pad"} <= set(names)
    assert all(v.kind == DEGENERATE_NEGATIVE_SOURCE for v in variants)
    assert all(v.image_path.is_file() for v in variants)
    all_pad = next(v for v in variants if v.name == "all_pad")
    assert all_pad.black_fraction == 1.0
    pixel = Image.open(all_pad.image_path).convert("L").getpixel((32, 32))
    assert pixel == 0


def test_padding_negatives_materialise_padded_canvases(tmp_path, config):
    tile = _write_tile(tmp_path / "tiles" / "t1.jpg")
    variants = padding_negatives(
        config, [tile], tmp_path / "out", image_size=64
    )
    assert variants
    assert all(v.kind == PADDING_NEGATIVE_SOURCE for v in variants)
    assert all(v.image_path.is_file() for v in variants)
    assert all(v.image_path.suffix == ".jpg" for v in variants)
    assert any(v.black_fraction > 0.0 for v in variants)
    assert any(v.origin != (0, 0) for v in variants)
    assert {v.multiplier for v in variants} <= {1.0, 1.35, 2.0}


def test_padding_negatives_respect_limit(tmp_path, config):
    tiles = [_write_tile(tmp_path / "tiles" / f"t{i}.jpg") for i in range(3)]
    variants = padding_negatives(config, tiles, tmp_path / "out", image_size=64, limit=5)
    assert len(variants) == 5
    assert all(v.image_path.is_file() for v in variants)


def test_padding_negatives_skip_missing_tiles(tmp_path, config):
    missing = tmp_path / "tiles" / "gone.jpg"
    variants = padding_negatives(config, [missing], tmp_path / "out", image_size=64)
    assert variants == []


def test_padding_negatives_tag_source_ids(tmp_path, config):
    tile = _write_tile(tmp_path / "tiles" / "abc12345.jpg")
    variants = padding_negatives(
        config,
        [tile],
        tmp_path / "out",
        image_size=64,
        limit=3,
        sample_ids={str(tile): "bg_sample_1"},
    )
    assert variants
    assert all(v.source_id == "bg_sample_1" for v in variants)
    assert all(v.name.startswith("pad_bg_samp") for v in variants)
