"""Integration test: pre-NMS decoding must reproduce the model's own decode.

This is the test that proves the pre-NMS analysis in ``gt_matching`` is not a
reinvention that happens to look plausible. It runs a real (randomly
initialised, freshly built) ``yolov8n`` detection head, asks the model for its
own eval-mode output ``(pred, raw)``, and asserts that
``gt_matching.decode_boxes`` reconstructs ``pred[:, :4]`` and ``pred[:, 4:]``
exactly — to floating-point tolerance — from ``raw`` alone.

It also pins the two things that are easy to get wrong:

* the coordinate space (network input pixels, which ``candidates_from_raw``
  normalises);
* the population (one candidate per anchor before NMS, which is *not* what
  ``predict()`` returns).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from types import SimpleNamespace  # noqa: E402

from new_training.evaluation.gt_matching import (  # noqa: E402
    candidates_from_raw,
    decode_boxes,
    decode_spec,
)
from new_training.interfaces import Stage  # noqa: E402

IMGSZ = 160
TOL = 1e-4


def _tiny_model(nc: int = 3, names=None):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    base = YOLO("yolov8n.yaml")
    cfg = dict(base.model.yaml)
    cfg["nc"] = nc
    cfg["names"] = names or {i: f"c{i}" for i in range(nc)}
    model = DetectionModel(cfg=cfg, nc=nc, verbose=False)
    model.names = names or {i: f"c{i}" for i in range(nc)}
    model.args = SimpleNamespace(task="detect", mode="val")
    return model


def _forward(model, batch=1):
    model.eval()
    with torch.no_grad():
        pred, raw = model(torch.zeros(batch, 3, IMGSZ, IMGSZ))
    return pred, raw


def _xywh_to_xyxy(boxes):
    return torch.cat(
        [boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], dim=1
    )


class TestDecodeMatchesTheModel:
    def test_boxes_match_the_models_own_decode(self):
        model = _tiny_model(3)
        pred, raw = _forward(model)
        boxes, probabilities = decode_boxes(raw, model, imgsz=IMGSZ)
        assert boxes.shape == (1, 4, pred.shape[2])
        assert probabilities.shape == (1, 3, pred.shape[2])
        expected = _xywh_to_xyxy(pred[:, :4])
        assert torch.allclose(boxes, expected, atol=TOL)

    def test_scores_match_the_models_own_sigmoid(self):
        model = _tiny_model(3)
        pred, raw = _forward(model)
        _, probabilities = decode_boxes(raw, model, imgsz=IMGSZ)
        assert torch.allclose(probabilities, pred[:, 4:], atol=TOL)

    def test_matches_on_a_batch(self):
        model = _tiny_model(2)
        pred, raw = _forward(model, batch=2)
        boxes, _ = decode_boxes(raw, model, imgsz=IMGSZ)
        expected = _xywh_to_xyxy(pred[:, :4])
        assert boxes.shape[0] == 2
        assert torch.allclose(boxes, expected, atol=TOL)

    def test_decode_from_a_criterion_matches_decode_from_the_model(self):
        from ultralytics.utils.loss import v8DetectionLoss

        model = _tiny_model(2)
        model.args = SimpleNamespace(
            task="detect", mode="train", box=7.5, cls=0.5, dfl=1.5
        )
        criterion = v8DetectionLoss(model)
        _, raw = _forward(model)
        from_model, _ = decode_boxes(raw, model, imgsz=IMGSZ)
        from_criterion, _ = decode_boxes(raw, criterion, imgsz=IMGSZ)
        assert torch.allclose(from_model, from_criterion, atol=TOL)

    def test_decode_without_feats_matches_the_anchor_grid(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        with_feats, _ = decode_boxes(raw, model, imgsz=IMGSZ)
        without = {k: v for k, v in raw.items() if k != "feats"}
        no_feats, _ = decode_boxes(without, model, imgsz=IMGSZ)
        assert torch.allclose(with_feats, no_feats, atol=TOL)

    def test_decode_spec_reads_the_head(self):
        model = _tiny_model(2)
        spec = decode_spec(model)
        head = model.model[-1]
        assert spec.reg_max == head.reg_max == 16
        assert spec.nc == 2
        assert spec.stride == tuple(float(s) for s in head.stride)


class TestCandidates:
    def test_candidates_are_marked_pre_nms(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        candidates = candidates_from_raw(
            raw, model, imgsz=IMGSZ, conf_floor=0.0, top_k=16
        )
        assert candidates
        assert all(c.stage is Stage.PRE_NMS for c in candidates)

    def test_one_candidate_per_anchor_without_per_class(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        anchors = raw["scores"].shape[2]
        candidates = candidates_from_raw(raw, model, imgsz=IMGSZ, conf_floor=0.0)
        assert len(candidates) == anchors

    def test_per_class_emits_every_class_above_the_floor(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        anchors = raw["scores"].shape[2]
        candidates = candidates_from_raw(
            raw, model, imgsz=IMGSZ, conf_floor=0.0, per_class=True
        )
        assert len(candidates) == anchors * 2

    def test_boxes_are_normalized_to_the_input(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        candidates = candidates_from_raw(
            raw, model, imgsz=IMGSZ, conf_floor=0.0, top_k=32
        )
        assert len(candidates) == 32
        for candidate in candidates:
            x1, y1, x2, y2 = candidate.box
            assert 0.0 <= x1 <= 1.0
            assert 0.0 <= y1 <= 1.0
            assert 0.0 <= x2 <= 1.0
            assert 0.0 <= y2 <= 1.0

    def test_best_class_candidate_matches_the_decoded_argmax(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        boxes, probabilities = decode_boxes(raw, model, imgsz=IMGSZ)
        scores, classes = probabilities[0].max(0)
        candidates = candidates_from_raw(
            raw,
            model,
            imgsz=IMGSZ,
            conf_floor=0.0,
            top_k=5,
            names={0: "person", 1: "cat"},
        )
        expected_order = scores.argsort(descending=True)[:5]
        label_of = {0: "person", 1: "cat"}
        for candidate, anchor in zip(candidates, expected_order.tolist()):
            assert candidate.label == label_of[int(classes[anchor].item())]
            assert candidate.confidence == pytest.approx(scores[anchor].item())
            expected_box = boxes[0, :, anchor].tolist()
            clamped = [min(1.0, max(0.0, value / IMGSZ)) for value in expected_box]
            assert candidate.box == pytest.approx(clamped)

    def test_image_ids_are_attached_per_batch_entry(self):
        model = _tiny_model(2)
        _, raw = _forward(model, batch=2)
        candidates = candidates_from_raw(
            raw,
            model,
            imgsz=IMGSZ,
            image_ids=["img-a", "img-b"],
            conf_floor=0.0,
            top_k=4,
        )
        assert {c.image_id for c in candidates} == {"img-a", "img-b"}

    def test_letterbox_is_undone_when_ratio_pads_are_given(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        candidates = candidates_from_raw(
            raw,
            model,
            imgsz=IMGSZ,
            conf_floor=0.0,
            top_k=8,
            ratio_pads=[(1.0, 0.0, 0.0)],
            ori_shapes=[(IMGSZ, IMGSZ)],
        )
        plain = candidates_from_raw(
            raw, model, imgsz=IMGSZ, conf_floor=0.0, top_k=8
        )
        for padded, original in zip(candidates, plain):
            assert padded.box == pytest.approx(original.box)

    def test_wrong_image_id_count_is_refused(self):
        model = _tiny_model(2)
        _, raw = _forward(model)
        with pytest.raises(ValueError, match="image_ids"):
            candidates_from_raw(
                raw,
                model,
                imgsz=IMGSZ,
                image_ids=["one", "two"],
                conf_floor=0.0,
            )

    def test_a_train_mode_dict_is_refused(self):
        with pytest.raises(KeyError, match="raw head dict"):
            candidates_from_raw({}, _tiny_model(2), imgsz=IMGSZ)


class TestPopulationsDiffer:
    def test_post_nms_and_pre_nms_are_different_populations(self):
        from ultralytics.utils.nms import non_max_suppression

        model = _tiny_model(2)
        pred, raw = _forward(model)
        candidates = candidates_from_raw(
            raw, model, imgsz=IMGSZ, conf_floor=0.25, per_class=True
        )
        post = non_max_suppression(
            pred, conf_thres=0.25, iou_thres=0.7, max_det=300, nc=2
        )[0]
        anchors = raw["scores"].shape[2]
        pre_above_floor = int((raw["scores"].sigmoid() >= 0.25).sum().item())
        assert pre_above_floor <= anchors * 2
        assert len(candidates) == pre_above_floor
        assert post.shape[0] <= len(candidates)
