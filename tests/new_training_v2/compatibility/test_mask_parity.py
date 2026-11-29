"""`coco80` class-space masking must match the legacy implementation exactly.

The deployment default keeps an 80-class head and freezes the columns the
operator did not configure. That freeze is what stops a fine-tune from teaching
the model that a bus is not a bus, and it is re-implemented here rather than
imported (D-001/D-005), so it needs proof rather than assertion.

Two kinds of proof, and both matter:

**Numerical parity.** The legacy ``MaskedDetectionLoss`` is the definition of
correct behaviour — it is what the previous pipeline deployed. The new masked
loss must produce the same class loss *and* the same gradient, bit for bit. A
close-but-not-equal result would mean the mask semantics differ subtly, which is
the failure mode that would only surface as a mysteriously degraded COCO class
months later.

**The leak itself.** Parity with legacy is only meaningful if unmasked training
actually leaks. These tests measure the leak, so the mask cannot pass them by
being a no-op: unmasked must put gradient into frozen columns, masked must put
exactly zero into the final class-logit convolutions.

A note on which parameters are checked. Only the *final* class-logit conv
(``cv3.<level>.2``) is expected to be exactly zero on frozen columns. The hidden
layers inside the class branch legitimately receive gradient from the trainable
columns — they are shared feature extractors, and zeroing their frozen output
rows would be correct but their inputs still matter. Asserting zero on those
would be asserting something false.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from new_training.losses.class_space import (
    MaskError,
    build_mask,
    describe,
    mask_cls_loss,
    mask_from_names,
    spec_for,
    to_indices,
)

NC = 80
TRAINABLE = [0, 1]


def _model():
    from new_training.models.model_factory import build_student

    torch.manual_seed(0)
    names = {index: f"c{index}" for index in range(NC)}
    model, student = build_student("yolov8n", nc=NC, names=names, imgsz=160)
    model.train()
    return model, student


def _batch():
    images = torch.rand(2, 3, 160, 160)
    return {
        "img": images,
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.4, 0.3, 0.3]]),
        "batch_idx": torch.tensor([0.0, 1.0]),
    }


def _final_cls_grads(model):
    return {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and name.endswith(".2.weight") and "cv3" in name
    }


class TestIndices:
    def test_boolean_mask_is_expanded(self):
        assert to_indices([True, False, False, True]) == [0, 3]

    def test_index_list_is_preserved_and_sorted(self):
        assert to_indices([3, 0, 1]) == [0, 1, 3]

    def test_empty_is_an_error_not_a_silent_no_op(self):
        with pytest.raises(MaskError, match="empty"):
            to_indices([])

    def test_all_false_boolean_mask_is_an_error(self):
        with pytest.raises(MaskError, match="every class would be frozen"):
            to_indices([False, False])

    def test_duplicates_are_refused(self):
        with pytest.raises(MaskError, match="duplicate"):
            to_indices([0, 1, 1])


class TestMaskConstruction:
    def test_mask_shape_and_values(self):
        mask = build_mask(TRAINABLE, NC)
        assert tuple(mask.shape) == (1, 1, NC)
        assert float(mask.sum()) == 2.0
        assert float(mask[0, 0, 0]) == 1.0
        assert float(mask[0, 0, 2]) == 0.0

    def test_out_of_range_is_refused(self):
        with pytest.raises(MaskError, match="out of range"):
            build_mask([0, NC], NC)

    def test_mask_from_names_matches_by_name(self):
        names = [f"c{index}" for index in range(NC)]
        mask = build_mask([3, 7], NC)
        by_name = mask_from_names(["c3", "c7"], names)
        assert torch.equal(mask, by_name)

    def test_unknown_name_is_an_error_not_a_skip(self):
        names = [f"c{index}" for index in range(NC)]
        with pytest.raises(MaskError, match="not present"):
            mask_from_names(["c3", "bus"], names)

    def test_describe_counts_both_sides(self):
        payload = describe(build_mask(TRAINABLE, NC))
        assert payload["trainable_classes"] == 2
        assert payload["frozen_classes"] == NC - 2
        assert payload["all_trainable"] is False


class TestSpecFor:
    def test_subset_needs_no_mask(self):
        spec = spec_for("subset", ["a", "b"], ["a", "b"])
        assert spec.enabled is False
        assert spec.as_dict()["enabled"] is False

    def test_coco80_enables_the_mask(self):
        names = [f"c{index}" for index in range(NC)]
        spec = spec_for("coco80", ["c5"], names)
        assert spec.enabled is True
        assert spec.indices == (5,)

    def test_coco80_rejects_a_class_the_head_lacks(self):
        names = [f"c{index}" for index in range(NC)]
        with pytest.raises(MaskError, match="COCO list"):
            spec_for("coco80", ["bus"], names)

    def test_unknown_label_space_is_refused(self):
        with pytest.raises(MaskError, match="unknown label_space"):
            spec_for("imagenet", ["a"], ["a"])


class TestDenominator:
    """The denominator must count trainable targets only."""

    def test_frozen_columns_do_not_shrink_the_loss(self):
        bce = torch.ones(1, 2, 4)
        targets = torch.zeros(1, 2, 4)
        targets[0, 0, 0] = 1.0
        wide = build_mask([0], 4)
        narrow_targets = targets.clone()
        narrow_targets[0, 0, 3] = 1.0
        a = mask_cls_loss(bce, targets, wide)
        b = mask_cls_loss(bce, narrow_targets, wide)
        assert torch.equal(a, b), (
            "a target on a frozen column must not change the loss at all; if it "
            "does, the denominator is counting masked-out targets"
        )

    def test_empty_targets_do_not_divide_by_zero(self):
        bce = torch.rand(1, 2, 4)
        targets = torch.zeros(1, 2, 4)
        value = mask_cls_loss(bce, targets, build_mask([0], 4))
        assert torch.isfinite(value)


class TestLegacyParity:
    """Bit-identical to ``frigate_learn.training.masked``."""

    def _grads(self, model, student, batch, kind):
        """Total loss, class term, and class-logit gradients for one path.

        Both sides go through their **public** ``__call__``. An earlier version of
        this test used ``get_assigned_targets_and_loss`` for the legacy side, which
        is the unscaled core, so a missing ``* batch_size`` in the new masked path
        cancelled on both sides and the comparison was blind to it (EXP-019).
        Comparing public paths compares what the optimiser actually sees.
        """
        from new_training.losses.detection import NativeDetectionLoss

        model.zero_grad(set_to_none=True)
        preds = student.raw_forward(batch["img"])
        if kind == "legacy":
            from frigate_learn.training.masked import MaskedDetectionLoss

            criterion = MaskedDetectionLoss(model, trainable=TRAINABLE)
            total, items = criterion(preds, batch)
            value = float(items["cls_loss"])
            total.sum().backward()
        else:
            criterion = NativeDetectionLoss(model, class_mask=build_mask(TRAINABLE, NC))
            total, items = criterion(preds, batch)
            value = float(items["cls_loss"])
            total.backward()
        return value, _final_cls_grads(model)

    def test_class_loss_matches_legacy_bit_for_bit(self):
        model, student = _model()
        batch = _batch()
        legacy_value, _ = self._grads(model, student, batch, "legacy")
        ours_value, _ = self._grads(model, student, batch, "ours")
        assert legacy_value == pytest.approx(ours_value, abs=0.0), (
            "the masked class loss must match the legacy implementation exactly "
            f"({legacy_value!r} vs {ours_value!r})"
        )

    def test_total_loss_matches_legacy_including_batch_scaling(self):
        """The total, not just the class term: this is where the * B lives."""
        from new_training.losses.detection import NativeDetectionLoss
        from frigate_learn.training.masked import MaskedDetectionLoss

        model, student = _model()
        batch = _batch()
        model.zero_grad(set_to_none=True)
        legacy, _ = MaskedDetectionLoss(model, trainable=TRAINABLE)(
            student.raw_forward(batch["img"]), batch
        )
        model.zero_grad(set_to_none=True)
        ours, _ = NativeDetectionLoss(model, class_mask=build_mask(TRAINABLE, NC))(
            student.raw_forward(batch["img"]), batch
        )
        legacy_total = float(legacy.detach().sum())
        ours_total = float(ours.detach().sum())
        assert legacy_total == pytest.approx(ours_total, rel=1e-6), (
            f"total loss differs from legacy: {legacy_total!r} vs {ours_total!r}. "
            "The native public path multiplies by batch size; the masked path must too."
        )

    def test_class_gradient_matches_legacy_bit_for_bit(self):
        model, student = _model()
        batch = _batch()
        _, legacy = self._grads(model, student, batch, "legacy")
        _, ours = self._grads(model, student, batch, "ours")
        assert legacy, "the probe found no class-logit gradients to compare"
        assert set(legacy) == set(ours)
        for name in legacy:
            assert torch.equal(legacy[name], ours[name]), (
                f"{name}: masked gradient differs from legacy by "
                f"{float((legacy[name] - ours[name]).abs().max())}"
            )


class TestTheLeakIsReal:
    """Unmasked must leak; masked must not. Otherwise the mask proves nothing."""

    def _frozen_grad(self, model, student, batch, mask):
        from new_training.losses.detection import NativeDetectionLoss

        model.zero_grad(set_to_none=True)
        criterion = NativeDetectionLoss(model, class_mask=mask)
        total, _ = criterion(student.raw_forward(batch["img"]), batch)
        total.backward()
        grads = _final_cls_grads(model)
        assert grads, "no final class-logit gradients found"
        frozen = 0.0
        for name, grad in grads.items():
            per_class = grad.abs().sum(dim=tuple(range(1, grad.dim())))
            frozen += float(per_class[2:].sum())
        return frozen

    def test_unmasked_training_leaks_into_frozen_columns(self):
        model, student = _model()
        batch = _batch()
        leaked = self._frozen_grad(model, student, batch, None)
        assert leaked > 0.0, (
            "unmasked training put no gradient into unconfigured columns, so the "
            "mask has nothing to prevent and these tests prove nothing"
        )

    def test_masked_training_puts_exactly_zero_into_frozen_columns(self):
        model, student = _model()
        batch = _batch()
        leaked = self._frozen_grad(model, student, batch, build_mask(TRAINABLE, NC))
        assert leaked == 0.0, (
            f"masked training still put {leaked} of gradient into frozen class "
            "columns; a fine-tune would degrade the COCO classes it never saw"
        )

    def test_masking_does_not_zero_the_trainable_columns(self):
        model, student = _model()
        batch = _batch()
        from new_training.losses.detection import NativeDetectionLoss

        model.zero_grad(set_to_none=True)
        criterion = NativeDetectionLoss(model, class_mask=build_mask(TRAINABLE, NC))
        total, _ = criterion(student.raw_forward(batch["img"]), batch)
        total.backward()
        for name, grad in _final_cls_grads(model).items():
            per_class = grad.abs().sum(dim=tuple(range(1, grad.dim())))
            assert float(per_class[:2].sum()) > 0.0, (
                f"{name}: masking also killed the configured classes' gradient"
            )


class TestDistillationRespectsTheMask:
    """KD must not reopen the hole the detection mask closes.

    The detection loss masks frozen class columns, but distillation has two terms
    that touch the whole class axis: ``kd_cls`` is a softmax over all ``nc``
    columns and ``kd_obj`` sums ``softplus`` over all of them. Neither is masked by
    the detection loss, and distillation is on by default, so an unmasked KD term
    silently defeats the mask in every ``coco80`` run.

    Measured before the fix, one epoch on a two-class ``coco80`` dataset: frozen
    columns drifted by ``1.065e-03`` with KD on and exactly ``0.000e+00`` with it
    off. The detection mask was correct the whole time; KD was the leak.
    """

    def _kd(self, mask, nc=NC):
        from new_training.config import DistillationConfig
        from new_training.losses.distillation import DistillationLoss

        return DistillationLoss(DistillationConfig(enabled=True), class_mask=mask)

    def _frozen_grad(self, model, student, term, mask, imgsz=320):
        torch.manual_seed(0)
        model.zero_grad(set_to_none=True)
        images = torch.rand(2, 3, imgsz, imgsz)
        preds = student.raw_forward(images)
        teacher_scores = preds["scores"].detach()
        teacher_boxes = preds["boxes"].detach()
        kd = self._kd(mask)
        if term == "cls":
            value = kd._cls_term(preds["scores"], teacher_scores)[0]
        elif term == "obj":
            value = kd._obj_term(preds["scores"], teacher_scores)
        else:
            from new_training.losses.detection import NativeDetectionLoss

            criterion = NativeDetectionLoss(model).criterion
            value = kd._box_term(
                preds["boxes"], teacher_boxes, teacher_scores, preds, criterion
            )[0]
        value.backward()
        frozen = 0.0
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if grad is None or "cv3" not in name or not name.endswith(".2.weight"):
                continue
            per_class = grad.abs().sum(dim=tuple(range(1, grad.dim())))
            frozen += float(per_class[2:].sum())
        return frozen, float(value.detach())

    def test_kd_cls_puts_zero_gradient_into_frozen_columns(self):
        model, student = _model()
        frozen, _ = self._frozen_grad(model, student, "cls", build_mask(TRAINABLE, NC))
        assert frozen == 0.0, (
            f"kd_cls put {frozen} of gradient into frozen class columns; "
            "distillation is on by default, so this defeats the detection mask"
        )

    def test_kd_obj_puts_zero_gradient_into_frozen_columns(self):
        model, student = _model()
        frozen, _ = self._frozen_grad(model, student, "obj", build_mask(TRAINABLE, NC))
        assert frozen == 0.0, (
            f"kd_obj put {frozen} of gradient into frozen class columns; the "
            "objectness proxy sums softplus over every column, including frozen ones"
        )

    def test_unmasked_kd_does_leak(self):
        """Without a mask, KD must leak — otherwise the tests above prove nothing."""
        model, student = _model()
        frozen, _ = self._frozen_grad(model, student, "cls", None)
        assert frozen > 0.0, (
            "unmasked kd_cls put no gradient into unconfigured columns, so the "
            "masked variants cannot be shown to be doing anything"
        )

    def test_kd_still_reaches_trainable_columns(self):
        """The mask must not disable KD outright."""
        model, student = _model()
        torch.manual_seed(0)
        model.zero_grad(set_to_none=True)
        images = torch.rand(2, 3, 320, 320)
        preds = student.raw_forward(images)
        kd = self._kd(build_mask(TRAINABLE, NC))
        value = kd._cls_term(preds["scores"], preds["scores"].detach())[0]
        value.backward()
        kept = 0.0
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if grad is None or "cv3" not in name or not name.endswith(".2.weight"):
                continue
            per_class = grad.abs().sum(dim=tuple(range(1, grad.dim())))
            kept += float(per_class[:2].sum())
        assert kept > 0.0, "masking also removed the trainable columns' KD gradient"


class TestAnAllOnesMaskIsABitExactNoOp:
    """The strongest available invariant: masking nothing must change nothing.

    Comparing the masked path against ``get_assigned_targets_and_loss`` is *not*
    enough, and that gap was a real shipped bug (EXP-019). That helper is the
    unscaled core; the native public path is ``v8DetectionLoss.loss``, which
    multiplies it by the batch size. Comparing helper-to-helper let a missing
    ``* batch_size`` cancel on both sides, so masked ``coco80`` runs optimised
    ``L_det / B`` while every regulariser stayed at full scale — a gradient ratio
    of exactly ``4.00`` at ``B=4`` and ``16.00`` at ``B=16``.

    An all-ones mask has nothing to freeze, so it must reproduce the native public
    ``__call__`` exactly, at every batch size. Any scaling, gain, or denominator
    error in the masked path shows up here immediately.
    """

    def _pair(self, batch_size: int):
        model, student = _model()
        images = torch.rand(batch_size, 3, 160, 160)
        batch = {
            "img": images,
            "cls": torch.zeros(batch_size, 1),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * batch_size),
            "batch_idx": torch.arange(batch_size).float(),
        }
        from new_training.losses.detection import NativeDetectionLoss

        native, _ = NativeDetectionLoss(model)(student.raw_forward(images), batch)
        masked, _ = NativeDetectionLoss(model, class_mask=build_mask(list(range(NC)), NC))(
            student.raw_forward(images), batch
        )
        return native, masked

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_matches_the_native_public_path(self, batch_size):
        native, masked = self._pair(batch_size)
        assert torch.allclose(native, masked, rtol=1e-6, atol=1e-6), (
            f"an all-ones mask changed the loss at B={batch_size}: "
            f"native={float(native)!r} masked={float(masked)!r}. The masked path "
            "must reproduce v8DetectionLoss.__call__, including its * batch_size."
        )

    @pytest.mark.parametrize("batch_size", [2, 4])
    def test_scales_with_batch_size_like_the_native_path(self, batch_size):
        native, masked = self._pair(batch_size)
        ratio = float(native) / float(masked)
        assert abs(ratio - 1.0) < 1e-5, (
            f"at B={batch_size} the masked loss is {ratio:.4f}x the native loss; a "
            "ratio that tracks B means the * batch_size was dropped, which "
            "re-balances every regulariser by that factor"
        )


class TestMaskFollowsTheDevice:
    """The mask must live where the model lives, or `coco80` cannot run off-CPU.

    `build_mask` defaults to CPU. The trainer builds the mask after moving the
    model to the resolved device, so a CPU mask met an MPS/CUDA model at the first
    forward and raised a device mismatch — the *default* label space could not
    start on the only accelerator this host has, while every integration test
    pinned `device: "cpu"` and stayed green (EXP-020).

    These tests assert device agreement directly rather than by running a full
    training loop, so they cost milliseconds and run on whatever device is
    present.
    """

    def _device(self):
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        pytest.skip("no accelerator on this host")

    def test_build_mask_honours_its_device_argument(self):
        device = self._device()
        mask = build_mask(TRAINABLE, NC, device=device)
        assert mask.device.type == device.type, (
            f"build_mask put the mask on {mask.device} when asked for {device}"
        )

    def test_masked_detection_loss_runs_off_cpu(self):
        from new_training.losses.detection import NativeDetectionLoss
        from new_training.models.model_factory import build_student

        device = self._device()
        torch.manual_seed(0)
        names = {index: f"c{index}" for index in range(NC)}
        model, student = build_student("yolov8n", nc=NC, names=names, imgsz=160)
        model.to(device)
        model.train()
        mask = build_mask(TRAINABLE, NC, device=device)
        images = torch.rand(2, 3, 160, 160, device=device)
        batch = {
            "img": images,
            "cls": torch.zeros(2, 1, device=device),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * 2, device=device),
            "batch_idx": torch.arange(2, dtype=torch.float32, device=device),
        }
        loss, _ = NativeDetectionLoss(model, class_mask=mask)(
            student.raw_forward(images), batch
        )
        assert torch.isfinite(loss.detach()), "the masked loss was not finite off-CPU"

    def test_kd_mask_moves_to_the_scores_device(self):
        """A CPU mask with off-CPU scores must work, not raise a device mismatch."""
        from new_training.config import DistillationConfig
        from new_training.losses.distillation import DistillationLoss

        device = self._device()
        scores = torch.randn(1, NC, 8, device=device)
        cpu_mask = build_mask(TRAINABLE, NC)
        loss = DistillationLoss(DistillationConfig(enabled=True), class_mask=cpu_mask)
        value, _ = loss._cls_term(scores, scores.detach())
        assert torch.isfinite(value.detach()), "the KD class term was not finite"
        assert abs(float(value.detach())) < 1e-6, (
            "identical student and teacher scores must give ~zero KD loss regardless "
            f"of mask device; got {float(value.detach())!r}"
        )


class TestPositiveOnlyIsAnOptInThatChangesNothingByDefault:
    """``positive_only=False`` must be bit-identical to the pre-existing path.

    The flag narrows the classification term to the classes a sample contains.
    That is a real semantic change, so it is opt-in; a run that does not ask for
    it must be unaffected down to the last bit, or every existing comparison in
    the experiment log silently refers to a different loss.
    """

    def _pair(self, batch_size: int):
        from new_training.losses.detection import NativeDetectionLoss

        model, student = _model()
        images = torch.rand(batch_size, 3, 160, 160)
        batch = {
            "img": images,
            "cls": torch.tensor([[0.0]] * batch_size),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * batch_size),
            "batch_idx": torch.arange(batch_size).float(),
        }
        mask = build_mask(list(range(NC)), NC)
        default, _ = NativeDetectionLoss(model, class_mask=mask)(
            student.raw_forward(images), batch
        )
        explicit_off, _ = NativeDetectionLoss(
            model, class_mask=mask, positive_only=False
        )(student.raw_forward(images), batch)
        return default, explicit_off

    @pytest.mark.parametrize("batch_size", [1, 2, 4])
    def test_explicit_false_matches_the_default(self, batch_size):
        default, explicit_off = self._pair(batch_size)
        assert torch.equal(default, explicit_off), (
            f"positive_only=False changed the loss at B={batch_size}: "
            f"default={float(default)!r} explicit={float(explicit_off)!r}"
        )

    def test_turning_it_on_changes_the_loss(self):
        from new_training.losses.detection import NativeDetectionLoss

        model, student = _model()
        images = torch.rand(2, 3, 160, 160)
        batch = {
            "img": images,
            "cls": torch.tensor([[0.0], [1.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * 2),
            "batch_idx": torch.arange(2).float(),
        }
        mask = build_mask(list(range(NC)), NC)
        off, _ = NativeDetectionLoss(model, class_mask=mask)(
            student.raw_forward(images), batch
        )
        on, _ = NativeDetectionLoss(model, class_mask=mask, positive_only=True)(
            student.raw_forward(images), batch
        )
        assert not torch.equal(off, on), (
            "positive_only had no effect; the support flags are not reaching the "
            "class term"
        )
