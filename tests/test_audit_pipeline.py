"""End-to-end pipeline tests with fakes for SAM and the VLM.

Verifies: KEEP writes exports + decision, DROP writes decision, resume skips
finished samples (and reuses caches), SAM-only mode never calls the VLM,
caching prevents recomputation, hard negatives land in the right directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest as _pytest
from PIL import Image

from frigate_learn.audit.adapter import ManifestDatasetAdapter
from frigate_learn.audit.pipeline import AuditPipeline, PipelineAbort, PipelineOptions
from frigate_learn.audit.types import (
    BoundingBox,
    Mask,
    PresenceVerdict,
    SamResult,
    VlmResult,
)


class FakeSam:
    """SamTeacher stand-in; configurable per-class outcomes."""

    model_key = "fake-sam:test:1"

    def __init__(self, outcomes=None, fail_kind: str = "run"):
        self.outcomes = dict(outcomes or {})
        self.fail_kind = fail_kind
        self.calls: list[tuple] = []

    def predict(self, image, frigate_class, frigate_bbox):
        self.calls.append((frigate_class, frigate_bbox.to_list()))
        outcome = self.outcomes.get(frigate_class, "ok")
        if outcome == "fail":
            from frigate_learn.audit.sam import SamTeacherError

            raise SamTeacherError("sam exploded", kind=self.fail_kind)
        mask = np.zeros((64, 64), dtype=bool)
        mask[10:50, 10:50] = True
        return SamResult(
            class_name=outcome if isinstance(outcome, str) and outcome not in ("ok", "fail") else frigate_class,
            bbox=BoundingBox(8, 8, 56, 56),
            mask=Mask(mask),
            confidence=0.9,
        )


class FakeVlm:
    """VisualReconciler stand-in; configurable stage verdicts."""

    def __init__(self, verdict: dict | None = None, presence: bool | None = None):
        self.verdict = verdict or {
            "label_agrees": True,
            "box_covers_object": True,
        }
        self.presence_verdict = presence
        self.calls = 0
        self.presence_calls = 0
        self.seen_paths: list[str] = []
        self.seen_labels: list[str] = []

    @property
    def vlm_key(self) -> str:
        return "fake-vlm:test:1"

    def agree(self, image_path, label):
        self.calls += 1
        self.seen_paths.append(str(image_path))
        self.seen_labels.append(label)
        return VlmResult(**self.verdict, raw=dict(self.verdict))

    def presence(self, image_path):
        self.presence_calls += 1
        self.seen_paths.append(str(image_path))
        present = True if self.presence_verdict is None else self.presence_verdict
        return PresenceVerdict(object_present=present, raw={"object_present": present})


def _make_dataset(tmp_path: Path, n: int = 3, label="person", box=None) -> Path:
    images = tmp_path / "images"
    objects = []
    for i in range(n):
        p = images / f"img{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (40 + i * 20, 90, 160)).save(p)
        objects.append({
            "id": f"s{i}",
            "image": f"img{i}.jpg",
            "class_name": label,
            "bbox": list(box or [0.1, 0.1, 0.9, 0.9]),
            "normalized": True,
        })
    ann = tmp_path / "annotations"
    ann.mkdir(exist_ok=True)
    (ann / "manifest.json").write_text(
        json.dumps({"image_root": "images", "objects": objects}), encoding="utf-8"
    )
    return tmp_path


def _pipeline(tmp_path: Path, sam=None, vlm=None, **kw):
    adapter = ManifestDatasetAdapter(tmp_path)
    return AuditPipeline(
        adapter=adapter,
        sam_teacher=sam or FakeSam(),
        reconciler=vlm or FakeVlm(),
        audit_root=tmp_path / "audit",
        training_root=tmp_path / "training",
        **kw,
    )


def test_pipeline_keep_writes_exports(tmp_path):
    pipeline = _pipeline(_make_dataset(tmp_path, n=2))
    stats = pipeline.run()
    assert stats.accepted == 2
    assert stats.dropped == 0
    assert stats.sam_ok == 2
    assert stats.vlm_calls == 2
    for i in range(2):
        image = tmp_path / "training" / "positive" / "images" / f"s{i}.jpg"
        label = tmp_path / "training" / "positive" / "labels" / f"s{i}.txt"
        mask = tmp_path / "training" / "positive" / "masks" / f"s{i}.png"
        assert image.is_file()
        assert label.is_file()
        assert mask.is_file()
        # YOLO label: class_id 0, normalized cxcywh within image
        values = label.read_text().strip().split()
        assert values[0] == "0"
        assert 0.0 <= float(values[1]) <= 1.0
    classes = tmp_path / "training" / "classes.txt"
    assert classes.read_text().strip() == "person"
    prov = json.loads((tmp_path / "training" / "positive" / "provenance.jsonl").read_text().splitlines()[0])
    assert prov["source"]["type"] == "frigate"
    assert prov["decision"]["status"] == "KEEP"
    assert prov["sam"]["class_name"] == "person"
    assert prov["geometry"]["mask_area"] > 0
    assert prov["vlm"]["agree"]["label_agrees"] is True
    assert "presence" not in prov["vlm"]


def test_pipeline_drop_writes_decision(tmp_path):
    """SAM run-failure + stage-2 no object => confirmed false positive."""
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    vlm = FakeVlm(presence=False)
    pipeline = _pipeline(_make_dataset(tmp_path, n=1), sam=sam, vlm=vlm)
    stats = pipeline.run()
    assert stats.accepted == 0
    assert stats.dropped == 1
    assert stats.presence_checks == 1
    assert stats.verified_false_positives == 1
    decision = json.loads((tmp_path / "audit" / "s0" / "decision.json").read_text())
    assert decision["decision"]["status"] == "DROP"
    assert decision["decision"]["reason"] == "verified_false_positive"
    assert "object_present" in decision["decision"]["failing_conditions"]
    assert not (tmp_path / "training" / "positive" / "images" / "s0.jpg").exists()


def test_pipeline_sam_failure_drops_no_stage2(tmp_path):
    """SAM backend failure (import kind): no stage 2, DROP sam_failure."""
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="import")
    vlm = FakeVlm()
    pipeline = _pipeline(_make_dataset(tmp_path, n=1), sam=sam, vlm=vlm)
    stats = pipeline.run()
    assert stats.sam_fail == 1
    assert stats.dropped == 1
    assert stats.presence_checks == 0
    assert vlm.presence_calls == 0
    decision = json.loads((tmp_path / "audit" / "s0" / "decision.json").read_text())
    assert decision["decision"]["reason"] == "sam_failure"
    assert decision["provenance"]["vlm"]["error"] == "sam"
    assert decision["provenance"]["vlm"]["error_kind"] == "import"


def test_pipeline_sam_failure_stage2_object_present_drops(tmp_path):
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    vlm = FakeVlm(presence=True)
    pipeline = _pipeline(_make_dataset(tmp_path, n=1), sam=sam, vlm=vlm)
    stats = pipeline.run()
    assert stats.dropped == 1
    assert stats.presence_checks == 1
    assert stats.verified_false_positives == 0
    decision = json.loads((tmp_path / "audit" / "s0" / "decision.json").read_text())
    assert decision["decision"]["reason"] == "verification_failed"
    assert "object_present" not in decision["decision"]["failing_conditions"]


def test_pipeline_vlm_disagreement_runs_stage2(tmp_path):
    """Stage-1 disagreement (reader denies the label) triggers stage 2."""
    sam = FakeSam(outcomes={"person": "cat"})  # SAM class mismatch
    vlm = FakeVlm(verdict={"label_agrees": True, "box_covers_object": True}, presence=True)
    pipeline = _pipeline(_make_dataset(tmp_path, n=1), sam=sam, vlm=vlm)
    stats = pipeline.run()
    assert vlm.presence_calls == 1
    assert stats.presence_checks == 1
    assert stats.accepted == 0
    assert stats.dropped == 1
    decision = json.loads((tmp_path / "audit" / "s0" / "decision.json").read_text())
    assert decision["decision"]["reason"] == "verification_failed"


def test_pipeline_reader_gets_label_only_no_candidate_list(tmp_path):
    vlm = FakeVlm()
    pipeline = _pipeline(_make_dataset(tmp_path, n=2), sam=FakeSam(), vlm=vlm)
    pipeline.run()
    assert vlm.seen_labels == ["person", "person"]
    assert vlm.seen_paths and all(p.endswith("vlm.png") for p in vlm.seen_paths)


def test_pipeline_per_label_limit_caps_cat_first(tmp_path):
    dataset = _make_dataset(tmp_path, n=2, label="cat")
    other = _make_dataset(tmp_path / "other", n=2, label="person")
    import shutil
    for p in (other / "images").iterdir():
        shutil.copy(p, dataset / "images" / f"person-{p.name}")
    manifest = json.loads((dataset / "annotations" / "manifest.json").read_text())
    for p in sorted((dataset / "images").glob("person-*.jpg")):
        manifest["objects"].append({
            "id": p.stem, "image": p.name, "class_name": "person",
            "bbox": [0.1, 0.1, 0.9, 0.9], "normalized": True,
        })
    (dataset / "annotations" / "manifest.json").write_text(json.dumps(manifest))
    sam = FakeSam()
    vlm = FakeVlm()
    pipeline = _pipeline(dataset, sam=sam, vlm=vlm)
    stats = pipeline.run(options=PipelineOptions(per_label_limit={"cat": 1}))
    assert stats.total == 3
    assert [label for label, _ in sam.calls] == ["cat", "person", "person"]


def test_pipeline_per_label_zero_excludes(tmp_path):
    dataset = _make_dataset(tmp_path, n=3, label="cat")
    sam = FakeSam()
    pipeline = _pipeline(dataset, sam=sam, vlm=FakeVlm())
    stats = pipeline.run(options=PipelineOptions(per_label_limit={"cat": 0}))
    assert stats.total == 0
    assert sam.calls == []


def test_pipeline_parallel_matches_serial(tmp_path):
    dataset = _make_dataset(tmp_path, n=4)
    pipeline = _pipeline(dataset, sam=FakeSam(), vlm=FakeVlm())
    stats = pipeline.run(options=PipelineOptions(vlm_concurrency=4))
    assert stats.accepted == 4
    assert stats.vlm_calls == 4


def test_pipeline_resume_skips_finished(tmp_path):
    dataset = _make_dataset(tmp_path, n=2)
    sam = FakeSam()
    vlm = FakeVlm()
    pipeline = _pipeline(dataset, sam=sam, vlm=vlm)
    pipeline.run()
    # fresh fakes so cache misses would be visible
    sam2 = FakeSam()
    vlm2 = FakeVlm()
    pipeline2 = _pipeline(dataset, sam=sam2, vlm=vlm2)
    stats2 = pipeline2.run(options=PipelineOptions(resume=True))
    assert len(sam2.calls) == 0
    assert vlm2.calls == 0
    assert stats2.cached_skipped == 2
    assert stats2.accepted == 2


def test_pipeline_resume_refreshes_stale_sam_failure(tmp_path, monkeypatch):
    dataset = _make_dataset(tmp_path, n=1)
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="import")
    pipeline = _pipeline(dataset, sam=sam)
    stats = pipeline.run()
    assert stats.sam_fail == 1
    decision = json.loads((tmp_path / "audit" / "s0" / "decision.json").read_text())
    assert decision["provenance"]["vlm"]["error_kind"] == "import"
    # backend becomes available: resume must re-attempt, not skip the DROP
    monkeypatch.setattr("frigate_learn.audit.pipeline.is_sam_available", lambda: True)
    sam2 = FakeSam()
    vlm2 = FakeVlm()
    pipeline2 = _pipeline(dataset, sam=sam2, vlm=vlm2)
    stats2 = pipeline2.run(options=PipelineOptions(resume=True))
    assert len(sam2.calls) == 1
    assert stats2.cached_skipped == 0
    assert stats2.accepted == 1


def test_pipeline_resume_keeps_run_sam_failure_final(tmp_path, monkeypatch):
    dataset = _make_dataset(tmp_path, n=1)
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    pipeline = _pipeline(dataset, sam=sam)
    pipeline.run()
    monkeypatch.setattr("frigate_learn.audit.pipeline.is_sam_available", lambda: True)
    sam2 = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    pipeline2 = _pipeline(dataset, sam=sam2)
    stats2 = pipeline2.run(options=PipelineOptions(resume=True))
    assert len(sam2.calls) == 0
    assert stats2.cached_skipped == 1
    assert stats2.dropped == 1

class AvailableSam(FakeSam):
    """FakeSam with a controllable ``is_available`` probe (remote mode)."""

    def __init__(self, available: bool = True, **kw):
        super().__init__(**kw)
        self._available = available

    def is_available(self) -> bool:
        return self._available


def test_pipeline_resume_stale_sam_failure_respects_teacher_availability(tmp_path):
    """Remote-mode staleness: import-kind sam_failure is refreshed only once
    the teacher's own availability probe turns true."""
    dataset = _make_dataset(tmp_path, n=1)
    first = _pipeline(
        dataset, sam=AvailableSam(outcomes={"person": "fail"}, fail_kind="import")
    )
    first.run()

    down = _pipeline(
        dataset,
        sam=AvailableSam(outcomes={"person": "fail"}, fail_kind="import", available=False),
    )
    stats = down.run(options=PipelineOptions(resume=True))
    assert len(down.sam_teacher.calls) == 0
    assert stats.cached_skipped == 1
    assert stats.dropped == 1

    up = _pipeline(dataset, sam=AvailableSam(available=True))
    stats = up.run(options=PipelineOptions(resume=True))
    assert len(up.sam_teacher.calls) == 1
    assert stats.cached_skipped == 0
    assert stats.accepted == 1




def test_pipeline_cache_avoids_recompute_on_plain_rerun(tmp_path):
    dataset = _make_dataset(tmp_path, n=1)
    sam = FakeSam()
    pipeline = _pipeline(dataset, sam=sam)
    pipeline.run()
    sam2 = FakeSam()
    vlm2 = FakeVlm()
    pipeline2 = _pipeline(dataset, sam=sam2, vlm=vlm2)
    # no resume flag; per-artifact caches make the second run cheap
    stats = pipeline2.run()
    assert len(sam2.calls) == 0
    assert vlm2.calls == 0
    assert stats.accepted == 1


def test_pipeline_sam_only_never_calls_vlm(tmp_path):
    dataset = _make_dataset(tmp_path, n=1)
    sam = FakeSam()
    vlm = FakeVlm()
    pipeline = _pipeline(dataset, sam=sam, vlm=vlm)
    stats = pipeline.run(options=PipelineOptions(sam_only=True))
    assert vlm.calls == 0
    assert len(sam.calls) == 1
    assert stats.sam_ok == 1
    recon = tmp_path / "audit" / "s0" / "reconciliation.png"
    assert recon.is_file()
    # no decision file in sam-only mode
    assert not (tmp_path / "audit" / "s0" / "decision.json").exists()


def test_pipeline_class_filter(tmp_path):
    dataset = _make_dataset(tmp_path, n=2, label="person")
    pipeline = _pipeline(dataset, sam=FakeSam(), vlm=FakeVlm())
    stats = pipeline.run(options=PipelineOptions(classes=["car"]))
    assert stats.total == 0
    assert stats.accepted == 0


def test_pipeline_limit(tmp_path):
    pipeline = _pipeline(_make_dataset(tmp_path, n=4), sam=FakeSam(), vlm=FakeVlm())
    stats = pipeline.run(options=PipelineOptions(limit=2))
    assert stats.accepted == 2
    assert stats.total == 2


def test_pipeline_hard_negatives(tmp_path):
    dataset = _make_dataset(tmp_path, n=1)
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    vlm = FakeVlm(presence=False)
    pipeline = _pipeline(dataset, sam=sam, vlm=vlm, hard_negatives_enabled=True)
    stats = pipeline.run()
    assert stats.hard_negatives_written == 1
    neg_image = tmp_path / "training" / "hard_negative" / "images" / "s0.jpg"
    assert neg_image.is_file()
    label = tmp_path / "training" / "hard_negative" / "labels" / "s0.txt"
    assert label.read_text().strip() == ""
    record = json.loads((tmp_path / "training" / "hard_negative" / "provenance.jsonl").read_text().splitlines()[0])
    assert record["kind"] == "hard_negative"


def test_pipeline_not_hard_negative_when_stage2_finds_object(tmp_path):
    dataset = _make_dataset(tmp_path, n=1)
    sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    vlm = FakeVlm(presence=True)
    pipeline = _pipeline(dataset, sam=sam, vlm=vlm, hard_negatives_enabled=True)
    stats = pipeline.run()
    assert stats.hard_negatives_written == 0
    assert not (tmp_path / "training" / "hard_negative" / "images" / "s0.jpg").exists()


def test_pipeline_random_backgrounds_are_box_crops(tmp_path):
    """The sampled object-free box is the image; the whole crop is not."""
    images = tmp_path / "images"
    images.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 320), (40, 90, 160)).save(images / "img0.jpg")
    ann = tmp_path / "annotations"
    ann.mkdir(exist_ok=True)
    (ann / "manifest.json").write_text(
        json.dumps({
            "image_root": "images",
            "objects": [{
                "id": "s0",
                "image": "img0.jpg",
                "class_name": "person",
                "bbox": [0.03, 0.03, 0.2, 0.2],
                "normalized": True,
            }],
        }),
        encoding="utf-8",
    )

    class _BigCropSam(FakeSam):
        def predict(self, image, frigate_class, frigate_bbox):
            mask = np.zeros((320, 320), dtype=bool)
            mask[10:60, 10:60] = True
            return SamResult(
                class_name=frigate_class,
                bbox=BoundingBox(10, 10, 60, 60),
                mask=Mask(mask),
                confidence=0.9,
            )

    pipeline = _pipeline(
        tmp_path,
        sam=_BigCropSam(),
        vlm=FakeVlm(),
        hard_negatives_enabled=True,
        negative_sampling_enabled=True,
        samples_per_crop=2,
    )
    pipeline.run()
    written = sorted((tmp_path / "training" / "hard_negative" / "images").glob("s0-bg*.jpg"))
    assert len(written) == 2
    records = [
        json.loads(l)
        for l in (tmp_path / "training" / "hard_negative" / "provenance.jsonl")
        .read_text()
        .splitlines()
    ]
    boxes = [r["extra"]["background_box"] for r in records if r["kind"] == "random_background"]
    assert len(boxes) == 2
    for path, box in zip(written, boxes):
        with Image.open(path) as img:
            assert img.size == (int(box[2] - box[0]), int(box[3] - box[1]))
            assert img.size[0] < 320 and img.size[1] < 320


def test_pipeline_vlm_transport_pending_and_abort(tmp_path):
    dataset = _make_dataset(tmp_path, n=3)
    vlm = FakeVlm()
    vlm.verdict = None
    class _FlakyVlm(FakeVlm):
        def agree(self, image_path, label):
            self.calls += 1
            from frigate_learn.audit.vlm import VlmTransportError

            raise VlmTransportError("server down")

        def presence(self, image_path):
            self.presence_calls += 1
            from frigate_learn.audit.vlm import VlmTransportError

            raise VlmTransportError("server down")

    pipeline = _pipeline(dataset, sam=FakeSam(), vlm=_FlakyVlm())
    stats = pipeline.run(options=PipelineOptions(max_consecutive_vlm_errors=5))
    assert stats.pending == 3
    assert stats.vlm_transport == 3
    # same run with a tighter error budget aborts instead

    with _pytest.raises(PipelineAbort):
        _pipeline(dataset, sam=FakeSam(), vlm=_FlakyVlm()).run(options=PipelineOptions(max_consecutive_vlm_errors=3))


def test_pipeline_resume_reprocesses_old_schema_vlm(tmp_path):
    dataset = _make_dataset(tmp_path, n=1)
    pipeline = _pipeline(dataset, sam=FakeSam(), vlm=FakeVlm())
    pipeline.run()
    sample_dir = tmp_path / "audit" / "s0"
    decision_path = sample_dir / "decision.json"
    entry = json.loads(decision_path.read_text())
    old_vlm = {
        "object_present": True,
        "class_matches_frigate": True,
        "class_matches_sam": True,
        "bbox_is_valid": True,
        "mask_is_valid": True,
        "agreement": True,
    }
    entry["provenance"]["vlm"] = old_vlm
    decision_path.write_text(json.dumps(entry))
    vlm_json = sample_dir / "vlm.json"
    ve = json.loads(vlm_json.read_text())
    ve["result"] = old_vlm
    vlm_json.write_text(json.dumps(ve))
    sam2 = FakeSam()
    vlm2 = FakeVlm()
    pipeline2 = _pipeline(dataset, sam=sam2, vlm=vlm2)
    stats2 = pipeline2.run(options=PipelineOptions(resume=True))
    assert len(sam2.calls) == 0
    assert vlm2.calls == 1
    assert stats2.cached_skipped == 0
    assert stats2.accepted == 1
    fresh = json.loads(decision_path.read_text())
    assert fresh["provenance"]["vlm"]["agree"]["label_agrees"] is True


def test_stats_scan_audit_dir(tmp_path):
    from frigate_learn.audit.stats import scan_audit_dir

    pipeline = _pipeline(_make_dataset(tmp_path, n=2), sam=FakeSam(), vlm=FakeVlm())
    pipeline.run()
    stats = scan_audit_dir(tmp_path / "audit")
    assert stats.total == 2
    assert stats.accepted == 2
    assert stats.by_class["person"]["accepted"] == 2


def _sample_export(crop, class_id, sample_id):
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:50, 10:50] = True
    sam = SamResult(
        class_name="person",
        bbox=BoundingBox(8.0, 8.0, 56.0, 56.0),
        mask=Mask(mask),
        confidence=0.9,
    )
    provenance = {"sample_id": sample_id, "decision": {"status": "KEEP"}}
    return sam, provenance


def test_export_groups_two_objects_in_one_frame(tmp_path):
    from frigate_learn.audit.export import write_positive_sample

    crop = Image.new("RGB", (64, 64), (20, 90, 160))
    positive = tmp_path / "training" / "positive"
    sam1, prov1 = _sample_export(crop, 0, "ann1")
    sam2, prov2 = _sample_export(crop, 1, "ann2")
    write_positive_sample(tmp_path / "training", "ann1", crop, 0, sam1, prov1, frame_key="s1")
    write_positive_sample(tmp_path / "training", "ann2", crop, 1, sam2, prov2, frame_key="s1")

    assert sorted(p.name for p in (positive / "images").glob("*.jpg")) == ["s1.jpg"]
    lines = (positive / "labels" / "s1.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].split()[0] == "0"
    assert lines[1].split()[0] == "1"
    assert sorted(p.name for p in (positive / "masks").glob("*.png")) == ["ann1.png", "ann2.png"]
    rows = [json.loads(l) for l in (positive / "provenance.jsonl").read_text().splitlines()]
    assert sorted(r["sample_id"] for r in rows) == ["ann1", "ann2"]


def test_export_single_object_frame_matches_classic_shape(tmp_path):
    from frigate_learn.audit.export import write_positive_sample

    crop = Image.new("RGB", (64, 64), (20, 90, 160))
    sam, prov = _sample_export(crop, 0, "s1")
    write_positive_sample(tmp_path / "training", "s1", crop, 0, sam, prov)

    positive = tmp_path / "training" / "positive"
    assert sorted(p.name for p in (positive / "images").glob("*.jpg")) == ["s1.jpg"]
    assert sorted(p.name for p in (positive / "masks").glob("*.png")) == ["s1.png"]
    lines = (positive / "labels" / "s1.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert len(lines[0].split()) == 5


def test_export_repeat_is_idempotent_per_object(tmp_path):
    from frigate_learn.audit.export import write_positive_sample

    crop = Image.new("RGB", (64, 64), (20, 90, 160))
    sam, prov = _sample_export(crop, 0, "ann1")
    write_positive_sample(tmp_path / "training", "ann1", crop, 0, sam, prov)
    write_positive_sample(tmp_path / "training", "ann1", crop, 0, sam, prov)

    positive = tmp_path / "training" / "positive"
    lines = (positive / "labels" / "ann1.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rows = [json.loads(l) for l in (positive / "provenance.jsonl").read_text().splitlines()]
    assert len(rows) == 1



def test_rejudged_drop_removes_a_stale_positive_export(tmp_path):
    """A sample re-judged as a false positive must lose its old positive rows.

    Exports are keyed by sample id and written by whichever decision settled
    last, but nothing removed the *other* copy. A sample accepted under an
    earlier rule and re-judged DROP kept its `positive/` image and label, while
    a DROP-then-KEEP left an empty-label file in `hard_negative/`. The dataset
    then contained the same crop twice with contradictory labels -- one of them
    teaching the detector that a real object is background.

    This is not hypothetical: the decision fix that keeps a grounded object with
    a sliver Frigate box re-judged `e5357d16` from DROP to KEEP, and its
    empty-label hard negative from 2026-11-24 survived into `training_audit/`.
    """
    dataset = _make_dataset(tmp_path, n=1)
    training = tmp_path / "training"

    keep = _pipeline(dataset, sam=FakeSam(), vlm=FakeVlm(), hard_negatives_enabled=True)
    keep.run()
    positive_image = training / "positive" / "images" / "s0.jpg"
    positive_label = training / "positive" / "labels" / "s0.txt"
    assert positive_image.is_file()
    assert positive_label.read_text().strip()

    drop_sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    drop = _pipeline(dataset, sam=drop_sam, vlm=FakeVlm(presence=False),
                     hard_negatives_enabled=True, pipeline_version=2)
    drop.run()

    assert not positive_image.exists()
    assert not positive_label.exists()
    assert (training / "hard_negative" / "images" / "s0.jpg").is_file()


def test_rejudged_keep_removes_a_stale_hard_negative(tmp_path):
    """The same rule in the other direction: a KEEP must drop its old negative.

    Matches the real defect -- a true object left with an empty label in
    `hard_negative/` after the audit started keeping it.
    """
    dataset = _make_dataset(tmp_path, n=1)
    training = tmp_path / "training"

    drop_sam = FakeSam(outcomes={"person": "fail"}, fail_kind="run")
    drop = _pipeline(dataset, sam=drop_sam, vlm=FakeVlm(presence=False),
                     hard_negatives_enabled=True)
    drop.run()
    neg_image = training / "hard_negative" / "images" / "s0.jpg"
    neg_label = training / "hard_negative" / "labels" / "s0.txt"
    assert neg_image.is_file()

    keep = _pipeline(dataset, sam=FakeSam(), vlm=FakeVlm(),
                     hard_negatives_enabled=True, pipeline_version=2)
    keep.run()

    assert not neg_image.exists()
    assert not neg_label.exists()
    assert (training / "positive" / "images" / "s0.jpg").is_file()


def test_a_frame_kept_for_another_object_is_never_a_hard_negative(tmp_path):
    """One crop, two objects: a DROP for one must not blank the whole frame.

    A crop image and its label file are shared by every accepted object in it.
    Writing a hard negative for one rejected annotation would emit the same
    pixels a second time under an empty label, so the detector learns that the
    object still in the frame is background. The negative must be refused.
    """
    dataset = _make_dataset(tmp_path, n=2)
    training = tmp_path / "training"
    _pipeline(dataset, sam=FakeSam(), vlm=FakeVlm(), hard_negatives_enabled=True).run()

    frame = tmp_path / "bare" / "images" / "img0.jpg"
    frame.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (40, 90, 160)).save(frame)
    from frigate_learn.audit.export import write_hard_negative
    provenance = {"sample_id": "second-object", "source": {"sample_id": "s0"}}

    assert write_hard_negative(
        training, "second-object", Image.new("RGB", (64, 64), (40, 90, 160)),
        provenance, frame_key="s0",
    ) is None
    assert not (training / "hard_negative" / "images" / "s0.jpg").exists()
    assert (training / "positive" / "images" / "s0.jpg").is_file()
    assert (training / "positive" / "labels" / "s0.txt").read_text().strip()


def test_reconcile_withdraws_exports_a_rule_change_rejected(tmp_path):
    """Resume never re-visits a settled sample, so stale exports must be swept.

    A re-judged DROP keeps its positive export and a re-judged KEEP keeps its
    empty-label negative, because writes only happen where a decision is
    settled. In the live audit that left 305 positives whose decision was a
    `presence_confirmed` DROP and one dismissed KEEP still marked background.
    """
    from frigate_learn.audit.export import reconcile_exports

    training = tmp_path / "training"
    audit = tmp_path / "audit"

    def export(group, frame, status):
        (training / group / "images").mkdir(parents=True, exist_ok=True)
        (training / group / "labels").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(training / group / "images" / f"{frame}.jpg")
        label = "" if group == "hard_negative" else "0 .5 .5 .2 .2" + chr(10)
        (training / group / "labels" / f"{frame}.txt").write_text(label)
        (audit / frame).mkdir(parents=True, exist_ok=True)
        if status is not None:
            (audit / frame / "decision.json").write_text(
                json.dumps({"decision": {"status": status}})
            )
        with (training / group / "provenance.jsonl").open("a") as fh:
            fh.write(json.dumps({"sample_id": frame, "source": {"sample_id": frame}}) + chr(10))

    export("positive", "kept", "KEEP")
    export("positive", "rejected", "DROP")
    export("positive", "undecided", None)
    export("hard_negative", "true_negative", "DROP")
    export("hard_negative", "now_kept", "KEEP")

    removed = reconcile_exports(training, audit)

    assert removed == {"positive": 2, "hard_negative": 0, "kept_negative": 1}
    assert sorted(p.stem for p in (training / "positive" / "images").glob("*.jpg")) == ["kept"]
    assert sorted(p.stem for p in (training / "hard_negative" / "images").glob("*.jpg")) == [
        "true_negative"
    ]
    assert not (training / "positive" / "labels" / "rejected.txt").exists()
    assert [json.loads(l)["sample_id"] for l in
            (training / "positive" / "provenance.jsonl").read_text().splitlines()] == ["kept"]


def test_a_rejected_frame_is_not_made_a_negative_by_reconciliation(tmp_path):
    """Withdrawing a positive must not turn a presence-confirmed DROP into a negative.

    Most rejected samples are `presence_confirmed`: the crop holds something,
    just not what Frigate claimed. Emitting those as empty-label images would
    teach the detector that real objects are background.
    """
    from frigate_learn.audit.export import reconcile_exports

    training = tmp_path / "training"
    audit = tmp_path / "audit"
    (training / "positive" / "images").mkdir(parents=True)
    (training / "positive" / "labels").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(training / "positive" / "images" / "pc.jpg")
    (training / "positive" / "labels" / "pc.txt").write_text("0 .5 .5 .2 .2" + chr(10))
    (audit / "pc").mkdir(parents=True)
    (audit / "pc" / "decision.json").write_text(
        json.dumps({"decision": {"status": "DROP", "failing_conditions": ["presence_confirmed"]}})
    )

    reconcile_exports(training, audit)

    assert not (training / "positive" / "images" / "pc.jpg").exists()
    assert not (training / "hard_negative" / "images" / "pc.jpg").exists()
