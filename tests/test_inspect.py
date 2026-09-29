"""Inspection tests (Phase 2)."""

from __future__ import annotations

from frigate_learn.inspect.report import collect_records, render_html_report
from frigate_learn.models import Annotation, Sample, utcnow


def _seed(config, db, camera="front"):
    with db.session() as s:
        for idx in range(3):
            s.add(
                Sample(
                    id=f"s{idx}",
                    camera=camera,
                    timestamp=float(100 + idx),
                    event_id=f"e{idx}",
                    source="frigate",
                    frigate_label="person",
                    status="collected",
                    created_at=utcnow(),
                )
            )
        s.commit()


def test_collect_records_label_filter_uses_annotations(config, db):
    _seed(config, db)
    with db.session() as s:
        s.add(
            Annotation(
                id="car-ann", sample_id="s2", source="frigate", label="car",
                x1=0.1, y1=0.1, x2=0.5, y2=0.5, verified=0, created_at=utcnow(),
            )
        )
        s.commit()
    records = collect_records(config, db, labels=["car"])
    assert [r.sample_id for r in records] == ["s2"]
    assert collect_records(config, db, labels=["truck"]) == []


def test_collect_records_and_html_report(config, db, tmp_path):
    _seed(config, db)
    records = collect_records(config, db, cameras=["front"])
    assert len(records) == 3
    assert records[0].label == "person"

    out = tmp_path / "report"
    summary = render_html_report(records, out)
    index = out / "index.html"
    assert index.is_file()
    assert "Frigate Learn" in index.read_text(encoding="utf-8")
    assert summary.total == 3


def test_render_html_thumbnail_generated(config, db, tmp_path):
    from PIL import Image

    img_dir = config.images_dir() / "20260901" / "front"
    img_dir.mkdir(parents=True, exist_ok=True)
    img = img_dir / "s0.jpg"
    Image.new("RGB", (320, 240), (10, 10, 10)).save(img)
    with db.session() as s:
        s.add(
            Sample(
                id="s0", camera="front", timestamp=100.0, image_path=str(img),
                source="frigate", frigate_label="person", status="collected",
                created_at=utcnow(),
            )
        )
        s.commit()
    records = collect_records(config, db)
    out = tmp_path / "report"
    render_html_report(records, out)
    thumb = out / "thumbs" / "s0.jpg"
    assert thumb.is_file()