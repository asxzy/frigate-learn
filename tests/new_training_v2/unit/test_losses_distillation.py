"""Unit tests: the KD≈0 invariant across the student/teacher BatchNorm regimes.

The invariant under test is that a distillation term must score ~0 when the
student and the teacher are the same function. It is easy to satisfy on paper and
easy to break in practice, because the student runs in ``train()`` mode and a
teacher that stays in ``eval()`` normalises with *running* statistics while the
student normalises with *batch* statistics. With bit-identical weights that alone
produces a non-zero ``kd_obj`` of ~3.3e-03 on ``yolov8n``, which is why
:class:`~new_training.models.teacher.Teacher` forwards in the student's regime and
why ``test_eval_regime_teacher_would_break_the_invariant`` pins that a teacher
left in eval mode still fails this test.

``test_identical_student_and_teacher_gives_zero_kd_synthetic`` covers the same
invariant with a hand-built module, so the property is tested even when the
``yolov8n.pt`` checkpoint is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from new_training.config import DistillationConfig  # noqa: E402
from new_training.losses.detection import NativeDetectionLoss  # noqa: E402
from new_training.losses.distillation import (  # noqa: E402
    DEFAULT_BOX_THRESHOLD,
    DEFAULT_SCORE_THRESHOLD,
    DistillationLoss,
    DistillationShapeError,
)
from new_training.models import Teacher, build_student, cfg_namespace  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT = REPO_ROOT / "yolov8n.pt"
ZERO = 1e-5
BATCH = 2

_models: dict[int, object] = {}


def _require_checkpoint() -> Path:
    if not CHECKPOINT.is_file():
        pytest.skip(f"checkpoint {CHECKPOINT.name} is not present in this checkout")
    return CHECKPOINT


def _student(imgsz: int):
    """A real ``yolov8n`` student at ``imgsz``, cached across tests in this module."""
    if imgsz not in _models:
        from ultralytics import YOLO

        names = {int(key): str(value) for key, value in YOLO(str(_require_checkpoint())).names.items()}
        model, student = build_student(
            str(_require_checkpoint()),
            nc=len(names),
            names=names,
            imgsz=imgsz,
            overrides={"imgsz": imgsz},
        )
        _models[imgsz] = (model, student, NativeDetectionLoss(model))
    return _models[imgsz]


def _raw(preds):
    return {key: preds[key] for key in ("boxes", "scores", "feats")}


def _image_batch(imgsz: int):
    """Two copies of a real photograph, resized to ``imgsz``.

    A real image rather than noise because the anchor masks are confidence
    thresholds: at ``imgsz=160`` a real photo of a bus fires no anchor above 0.5,
    which would make the ``kd_cls``/``kd_box`` assertions vacuous. At
    ``imgsz=320`` it fires 20, which is what makes the test mean something.
    """
    import ultralytics
    from PIL import Image

    source = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    image = Image.open(source).convert("RGB").resize((imgsz, imgsz))
    array = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = array.view(imgsz, imgsz, 3).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0).repeat(BATCH, 1, 1, 1)


def _kd(loss: DistillationLoss, student_preds, teacher_preds, criterion):
    total, components = loss.compute(student_preds, teacher_preds, criterion=criterion)
    return float(total.detach()), {key: float(value) for key, value in components.items()}


@pytest.mark.slow
class TestRealCheckpointKDIsZero:
    """The invariant on the real checkpoint, at both a small and a firing size."""

    @pytest.mark.parametrize(
        "imgsz,source,expect_anchors",
        [
            (160, "random", False),
            (320, "photo", True),
        ],
        ids=["imgsz160-random", "imgsz320-photo"],
    )
    def test_identical_student_and_teacher_gives_zero_kd(
        self, imgsz, source, expect_anchors
    ):
        """Identical weights and one forward each through the same batch => KD ~0.

        The ``imgsz320-photo`` case additionally asserts that the masks actually
        selected anchors, so the test cannot pass by selecting nothing.
        """
        model, student, criterion = _student(imgsz)
        teacher = Teacher(model, nc=student.nc)
        loss = DistillationLoss(DistillationConfig())

        images = (
            _image_batch(imgsz)
            if source == "photo"
            else torch.rand(BATCH, 3, imgsz, imgsz, generator=torch.Generator().manual_seed(0))
        )
        student.set_train_mode()
        student_preds = _raw(student.raw_forward(images))
        teacher_preds = teacher.raw_forward(images)

        _, components = _kd(loss, student_preds, teacher_preds, criterion)

        assert abs(components["kd_cls"]) < ZERO
        assert abs(components["kd_obj"]) < ZERO
        assert abs(components["kd_box"]) < ZERO
        assert abs(components["kd_total"]) < ZERO
        if expect_anchors:
            assert components["kd_cls_anchors"] > 0
            assert components["kd_box_anchors"] > 0
        teacher.assert_frozen()

    @pytest.mark.parametrize("imgsz", [160, 320])
    def test_teacher_buffers_unchanged_by_kd_forward(self, imgsz):
        """Every teacher buffer, counters included, is bit-identical afterwards.

        This is the test that catches a naive implementation which reaches batch
        statistics by putting the BatchNorms into train mode and letting them
        write: the output would be right and the teacher would silently drift.
        """
        model, _, _ = _student(imgsz)
        teacher = Teacher(model, nc=80)
        images = _image_batch(imgsz)

        before = {
            name: value.detach().clone()
            for name, value in teacher.model.named_buffers()
        }
        counters_before = {
            name: int(value)
            for name, value in teacher.model.named_buffers()
            if name.endswith("num_batches_tracked")
        }
        assert counters_before, "the checkpoint has no BatchNorm counters to check"

        teacher.raw_forward(images)
        teacher.raw_forward(images)

        after = dict(teacher.model.named_buffers())
        changed = [name for name, value in before.items() if not torch.equal(after[name], value)]
        assert not changed, f"teacher buffers drifted: {changed[:5]}"
        counters_after = {
            name: int(value)
            for name, value in after.items()
            if name.endswith("num_batches_tracked")
        }
        assert counters_after == counters_before
        teacher.assert_frozen()

    def test_eval_regime_teacher_would_break_the_invariant(self):
        """A teacher left in eval mode produces a large, spurious KD signal.

        This pins the reason the default regime exists. If someone flips
        ``raw_forward`` back to running statistics, this test fails loudly instead
        of the term quietly distilling a BatchNorm artefact.
        """
        model, student, criterion = _student(320)
        teacher = Teacher(model, nc=student.nc)
        loss = DistillationLoss(DistillationConfig())
        images = _image_batch(320)

        student.set_train_mode()
        student_preds = _raw(student.raw_forward(images))
        eval_preds = teacher.raw_forward(images, train_bn=False)

        _, components = _kd(loss, student_preds, eval_preds, criterion)
        assert abs(components["kd_obj"]) > 1e-3
        assert components["kd_cls_anchors"] > 0

    def test_kd_gradients_reach_student_only(self):
        """KD alone gives the student non-zero gradients and the teacher none."""
        model, student, criterion = _student(320)
        teacher = Teacher(model, nc=student.nc)
        loss = DistillationLoss(DistillationConfig())
        images = _image_batch(320)

        model.zero_grad(set_to_none=True)
        student.set_train_mode()
        student_preds = _raw(student.raw_forward(images))
        teacher_preds = teacher.raw_forward(images)

        total, _ = loss.compute(student_preds, teacher_preds, criterion=criterion)
        total.backward()

        student_grads = [
            name
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and bool(parameter.grad.abs().sum())
        ]
        assert student_grads, "the student received no gradient from the KD term"

        teacher_grads = [
            name
            for name, parameter in teacher.model.named_parameters()
            if parameter.grad is not None
        ]
        assert not teacher_grads, f"teacher parameters received gradients: {teacher_grads[:5]}"
        teacher.assert_frozen()

    def test_anchor_count_mismatch_raises(self):
        """Different ``imgsz`` => different anchor grid => a clear error, both shapes."""
        model_320, student_320, _ = _student(320)
        model_160, _, _ = _student(160)
        teacher = Teacher(model_320, nc=student_320.nc)
        loss = DistillationLoss(DistillationConfig())

        student_320.set_train_mode()
        student_preds = _raw(student_320.raw_forward(_image_batch(320)))
        teacher_160 = Teacher(model_160, nc=student_320.nc)
        teacher_preds = teacher_160.raw_forward(_image_batch(160))

        with pytest.raises(DistillationShapeError, match="anchor grid") as excinfo:
            loss.compute(student_preds, teacher_preds, criterion=None)
        message = str(excinfo.value)
        assert str(tuple(student_preds["boxes"].shape)) in message
        assert str(tuple(teacher_preds["boxes"].shape)) in message
        assert teacher.state_digest() == teacher.state_digest()


class _TinyDetectHead(nn.Module):
    """A miniature stand-in for ``Detect``: one BatchNorm per level, box and class branches.

    The BatchNorm lives *inside* the head, which is where the real 8.4.220
    ``Detect`` keeps its 12 of them, so the regime difference is exercised rather
    than assumed. Three levels at strides 8/16/32 reproduce the anchor grid the
    native criterion expects for a 160px input.
    """

    def __init__(self, channels: int, nc: int, reg_max: int = 16) -> None:
        super().__init__()
        self.nc = nc
        self.reg_max = reg_max
        self.branches = nn.ModuleList(
            nn.ModuleList(
                [
                    nn.BatchNorm2d(channels),
                    nn.Conv2d(channels, 4 * reg_max, 1),
                    nn.Conv2d(channels, nc, 1),
                ]
            )
            for _ in range(3)
        )

    def forward(self, feats):
        boxes, scores = [], []
        for feat, (norm, box, cls) in zip(feats, self.branches):
            activated = F.silu(norm(feat))
            boxes.append(box(activated).flatten(2))
            scores.append(cls(activated).flatten(2))
        raw = {
            "boxes": torch.cat(boxes, dim=2),
            "scores": torch.cat(scores, dim=2),
            "feats": list(feats),
        }
        if self.training:
            return raw
        prediction = torch.cat([raw["boxes"], raw["scores"].sigmoid()], dim=1)
        return prediction, raw


class _TinyDetector(nn.Module):
    """Backbone plus :class:`_TinyDetectHead`, shaped like ``DetectionModel``."""

    def __init__(self, channels: int = 8, nc: int = 3) -> None:
        super().__init__()
        self.model = nn.ModuleList(
            [
                nn.Conv2d(3, channels, 3, stride=8, padding=1),
                nn.SiLU(),
                nn.Conv2d(channels, channels, 3, stride=2, padding=1),
                nn.Conv2d(channels, channels, 3, stride=2, padding=1),
                _TinyDetectHead(channels, nc),
            ]
        )

    def forward(self, images):
        first = self.model[1](self.model[0](images))
        second = self.model[2](first)
        third = self.model[3](second)
        return self.model[4]([first, second, third])


def _tiny_criterion():
    """A real criterion with no download, used to make the box term non-vacuous."""
    from ultralytics import YOLO

    model = YOLO("yolov8n.yaml").model.float()
    model.args = cfg_namespace(model, {"imgsz": 160})
    return model.init_criterion()


class TestSyntheticKDIsZero:
    """The same invariant with no checkpoint, so it holds even offline."""

    def test_identical_student_and_teacher_gives_zero_kd_synthetic(self):
        model = _TinyDetector()
        teacher = Teacher(model, nc=3)
        criterion = _tiny_criterion()
        loss = DistillationLoss(
            DistillationConfig(), score_threshold=0.0, box_threshold=1e-9
        )
        images = torch.rand(
            BATCH, 3, 160, 160, generator=torch.Generator().manual_seed(0)
        )

        model.train()
        student_preds = _raw(model(images))
        teacher_preds = teacher.raw_forward(images)

        _, components = _kd(loss, student_preds, teacher_preds, criterion)
        assert components["kd_cls_anchors"] > 0
        assert components["kd_box_anchors"] > 0
        assert abs(components["kd_cls"]) < ZERO
        assert abs(components["kd_obj"]) < ZERO
        assert abs(components["kd_box"]) < ZERO
        assert abs(components["kd_total"]) < ZERO
        teacher.assert_frozen()

    def test_synthetic_buffers_unchanged_by_kd_forward(self):
        model = _TinyDetector()
        teacher = Teacher(model, nc=3)
        images = torch.rand(
            BATCH, 3, 160, 160, generator=torch.Generator().manual_seed(1)
        )
        before = {name: value.detach().clone() for name, value in teacher.model.named_buffers()}
        teacher.raw_forward(images)
        after = dict(teacher.model.named_buffers())
        assert before
        for name, value in before.items():
            assert torch.equal(after[name], value), name
        teacher.assert_frozen()

    def test_synthetic_eval_regime_breaks_the_invariant(self):
        """The hand-built head shows the artefact too, not just the real model."""
        model = _TinyDetector()
        teacher = Teacher(model, nc=3)
        criterion = _tiny_criterion()
        loss = DistillationLoss(
            DistillationConfig(), score_threshold=0.0, box_threshold=1e-9
        )
        images = torch.rand(
            BATCH, 3, 160, 160, generator=torch.Generator().manual_seed(2)
        )
        model.train()
        student_preds = _raw(model(images))
        eval_preds = teacher.raw_forward(images, train_bn=False)
        _, components = _kd(loss, student_preds, eval_preds, criterion)
        assert abs(components["kd_obj"]) > ZERO
        assert abs(components["kd_box"]) > ZERO

    def test_synthetic_anchor_count_mismatch_raises(self):
        model = _TinyDetector()
        teacher = Teacher(model, nc=3)
        loss = DistillationLoss(DistillationConfig())
        model.train()
        student_preds = _raw(model(torch.rand(BATCH, 3, 160, 160)))
        teacher_preds = teacher.raw_forward(torch.rand(BATCH, 3, 128, 128))
        with pytest.raises(DistillationShapeError, match="anchor grid") as excinfo:
            loss.compute(student_preds, teacher_preds, criterion=None)
        assert str(tuple(student_preds["boxes"].shape)) in str(excinfo.value)
        assert str(tuple(teacher_preds["boxes"].shape)) in str(excinfo.value)


class TestTheObjectnessProxyIsFiniteAtEveryLogit:
    """`objectness_proxy_logit` must not return `-inf` or a `nan` gradient.

    The formula is `log(-expm1(-S)) + S` with `S = sum_c softplus(z_c)`. That is
    algebraically right for every finite `S`, but `softplus` rounds to exactly
    `0.0` below roughly `-120`, so `S` underflows, `expm1(-0) = -0.0`,
    `log(-0.0) = -inf`, and the backward pass produces `nan` for every input.

    Measured before the floor: logits of `-130`, `-150` and `-200` each returned
    `out=-inf` and `grad=nan`. `yolov8n` never reaches that region (minimum
    observed `-15.7`), so this was latent — but a diverged or adversarially
    initialised run can, and a single `nan` gradient destroys every parameter from
    that step onward (EXP-027).
    """

    @pytest.mark.parametrize("logit", [-15.0, -50.0, -120.0, -130.0, -200.0, -10_000.0])
    def test_the_logit_stays_finite_including_extreme_negatives(self, logit):
        from new_training.losses.distillation import objectness_proxy_logit

        x = torch.tensor([[[logit, logit, logit]]], requires_grad=True)
        out = objectness_proxy_logit(x)
        assert torch.isfinite(out.detach()).all(), (
            f"objectness_proxy_logit returned {out.detach()!r} for logits of {logit}"
        )
        out.sum().backward()
        assert torch.isfinite(x.grad).all(), (
            f"the gradient was {x.grad!r} for logits of {logit}; a nan here poisons "
            "every parameter on the next optimizer step"
        )

    @pytest.mark.parametrize("logit", [-15.0, 0.0, 30.0, 100.0])
    def test_the_ordinary_range_is_unchanged(self, logit):
        """The floor must not alter anything in the region that actually occurs."""
        import torch.nn.functional as F

        from new_training.losses.distillation import objectness_proxy_logit

        x = torch.tensor([[[logit, logit, logit]]])
        s = F.softplus(x).sum(dim=1)
        expected = torch.log(-torch.expm1(-s)) + s
        assert torch.allclose(
            objectness_proxy_logit(x), expected, rtol=1e-6, atol=1e-6
        ), f"the floor changed the value at logit={logit}"

    def test_the_saturated_limit_is_a_finite_zero_gradient(self):
        """The correct limit: an anchor that confident gets no objectness push."""
        from new_training.losses.distillation import objectness_proxy_logit

        x = torch.tensor([[[-1000.0, -1000.0, -1000.0]]], requires_grad=True)
        out = objectness_proxy_logit(x)
        out.sum().backward()
        assert float(x.grad.abs().sum()) == 0.0, (
            "the saturated case should contribute no gradient, not a small one: "
            f"got {x.grad!r}"
        )
class TestKDBoxTermIsInImageUnits:
    """The KD box term must be commensurate with the native box loss.

    ``_box_term`` decodes anchors to *pixel* coordinates via ``stride_tensor``
    and sums a per-coordinate ``smooth_l1``. Ultralytics' native ``box_loss`` is
    CIoU on boxes normalized to the image, so a term left in pixels scales with
    ``imgsz``: on a real 9,609-image run at ``imgsz=320`` the measurement was
    ``kd_total 33.2`` against a native loss of ``8.4``, making distillation 4x
    the primary objective and the "L_det is primary" contract false.
    """

    class _Criterion:
        use_dfl = False

        def __init__(self, stride):
            self.stride = stride

        def bbox_decode(self, points, dist):
            import torch as _t

            cx = points[..., 0:1] + (dist[..., 0:1] - dist[..., 2:3]) * 0.5
            cy = points[..., 1:2] + (dist[..., 1:2] - dist[..., 3:4]) * 0.5
            w = dist[..., 0:1] + dist[..., 2:3]
            h = dist[..., 1:2] + dist[..., 3:4]
            return _t.cat([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

    def _setup(self, imgsz: float):
        import torch as _t

        from ultralytics.utils.tal import make_anchors

        feats = [
            _t.zeros(1, 64, 4, 4),
            _t.zeros(1, 64, 2, 2),
            _t.zeros(1, 64, 1, 1),
        ]
        stride = _t.tensor([8.0, 16.0, 32.0])
        _, stride_tensor = make_anchors(feats, stride, 0.5)
        return feats, stride, stride_tensor

    def _value(self, imgsz: float, displacement) -> tuple[float, int]:
        """Score a teacher whose per-anchor displacement is ``displacement(stride_tensor)``."""
        import torch as _t

        from ultralytics.utils.tal import make_anchors

        loss = DistillationLoss(DistillationConfig(enabled=True))
        loss._imgsz = float(imgsz)

        feats, stride, stride_tensor = self._setup(imgsz)
        n = stride_tensor.shape[0]
        offset = displacement(stride_tensor).reshape(1, 1, n)

        student = _t.zeros(1, 4, n)
        teacher = offset.repeat(1, 4, 1).contiguous()
        scores = _t.ones(1, 2, n)
        value, count = loss._box_term(
            student, teacher, scores, {"feats": feats}, self._Criterion(stride)
        )
        return float(value), count

    def test_a_normalized_displacement_scores_like_the_native_box_loss(self):
        """0.1 of the image per coordinate must cost ~0.4, not ~40."""
        d = 0.1
        expected = 4 * (d - 0.01 / 2)
        for imgsz in (160, 320, 640):
            value, count = self._value(imgsz, lambda s: d * imgsz / s.reshape(-1))
            assert count > 0
            assert value == pytest.approx(expected, rel=1e-3), (
                f"kd_box={value} at imgsz={imgsz} for a {d} image-relative "
                "displacement; the term is not on the native box-loss scale"
            )

    def test_the_term_grows_with_displacement(self):
        small, _ = self._value(320, lambda s: 0.01 * 320 / s.reshape(-1))
        large, _ = self._value(320, lambda s: 0.10 * 320 / s.reshape(-1))
        assert small < large


class TestConfiguredKDThresholdsReachTheLoss:
    """`distillation.score_threshold` must actually reach `DistillationLoss`.

    `CompositeLoss.build` already accepted `score_threshold`/`box_threshold`, but
    nothing ever passed them: the trainer built the loss without them, so the
    documented YAML escape hatch for the starved-anchor warning did not exist.
    Every run distilled only objectness while looking configured.

    At the default 0.5 gate, pre-NMS teacher scores on a mixed batch leave ~0.2%
    of anchors selected (70 of 33600 measured at imgsz=320 in the KD train-BN
    regime), and a batch can select none at all -- which is the warning the
    operator then cannot act on. This pins the plumbing rather than the number.
    """

    def test_composite_forwards_configured_thresholds(self):
        from new_training.losses.composite import CompositeLoss

        _, student, detection = _student(160)
        loss = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(
                score_threshold=0.0, box_threshold=1e-9
            ),
            teacher_available=True,
        )
        assert loss.distillation.config.score_threshold == 0.0
        assert loss.distillation.config.box_threshold == 1e-9

    def test_defaults_stay_at_the_documented_gate(self):
        from new_training.losses.composite import CompositeLoss

        _, student, detection = _student(160)
        loss = CompositeLoss.build(
            detection,
            student=student,
            distillation_config=DistillationConfig(),
            teacher_available=True,
        )
        assert loss.distillation.config.score_threshold == DEFAULT_SCORE_THRESHOLD
        assert loss.distillation.config.box_threshold == DEFAULT_BOX_THRESHOLD
