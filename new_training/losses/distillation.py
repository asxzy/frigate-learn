"""Knowledge distillation on raw detection-head outputs.

Three terms, all defined on the anchor grid so that no post-NMS quantity is ever
involved:

``L_KD_cls``
    Temperature-softened KL divergence between the student's and the teacher's
    class distributions, **masked to anchors the teacher actually fires on**.

``L_KD_obj``
    Binary cross-entropy between student and teacher *objectness proxies*, in
    logit space, because the Detect head has no objectness channel.

``L_KD_box``
    Smooth L1 between teacher and student decoded box distances, on the anchors
    where the teacher is confident. Box coordinates are regressed, never
    KL-diverged: a KL divergence over a real-valued coordinate has no meaning.

Why KL over the class logits is the right formulation
----------------------------------------------------
The Detect head emits ``nc`` independent sigmoid logits per anchor and no
background logit (``scores`` is exactly ``nc`` wide — verified). A KL divergence
therefore has to be taken over a distribution *built from* those logits. This
implementation applies ``log_softmax``/``softmax`` across the ``nc`` class
dimension and treats that as the anchor's class-conditional distribution.

The assumption this encodes is explicit: **given that an anchor is positive, its
class is one of the ``nc`` classes**, so the conditional distribution is a proper
simplex over those classes. What it deliberately discards is the per-class
*independence* that the sigmoid parametrisation allows (an anchor may have two
high sigmoids and be perfectly representable). Two consequences follow, and both
are acceptable here:

* Anchors where nothing fires are excluded by the mask, so the discarded
  "all classes are near zero" information is not being asked for. That
  information is exactly what ``L_KD_obj`` carries.
* Multi-label ambiguity is rare in this dataset's label space and, when it
  happens, a softmax still ranks the classes the teacher prefers above the
  others, which is the signal worth transferring.

An alternative — ``nc`` independent binary KLs against the teacher's sigmoids —
was rejected because it makes every background anchor contribute ``nc`` terms
whose teacher target is ``0``, which drowns the few informative anchors and
needs its own per-class normalisation to be stable. The mask plus softmax
formulation has one normaliser and one threshold to reason about.

Masking rule
------------
An anchor is *eligible* when ``max_c sigmoid(teacher_scores_c) > threshold``
(default ``0.5``, i.e. "the teacher would call this anchor positive at the
deployment confidence"). ``L_KD_cls`` is the mean KL over eligible anchors, so it
is invariant to image content density: an image with one confident object and an
image with twenty produce comparable magnitudes. If no anchor is eligible the
term is exactly ``0.0`` and is reported as such, not as ``nan``.

The ``T^2`` factor
------------------
Softening by temperature ``T`` divides every logit by ``T``, which divides the
gradient of the KL by ``T^2``. Multiplying the KL by ``T^2`` restores the
gradient magnitude to what it would have been at ``T=1``, so changing ``T``
changes *what* is distilled without silently changing *how hard* it is pushed.
This is the standard Hinton scaling and is asserted by
``test_distillation.py::test_temperature_squared_scaling``.

The invariant this module depends on: one normalisation regime
--------------------------------------------------------------
Every term here compares raw head outputs anchor-for-anchor, which is only
meaningful if the two forwards normalised their activations the same way. They do
not do that by default. The ``Detect`` head of 8.4.220 contains 12
``BatchNorm2d`` modules (six in ``cv2``, six in ``cv3``) and the backbone 45 more,
and a BN normalises with **batch** statistics in ``train()`` mode but with
**running** statistics in ``eval()``. The student is in ``train()`` mode when
these terms run, because that is the regime its gradient is defined in.

With a teacher that stayed in eval, identical weights therefore produce
different activations, and the loss reports disagreement where there is none.
Measured on ``yolov8n.pt``, bit-identical weights, batch of 2 at ``imgsz=160``:

```console
both eval                        max|dscore|=0.000e+00  max|dbox|=0.000e+00
student train / teacher eval     max|dscore|=1.483e+01  max|dbox|=9.545e+00
both train                       max|dscore|=0.000e+00  max|dbox|=0.000e+00
```

and the consequence through this class, with a student and teacher that are the
same function (the first block is the reported probe, the second the range over
six random batches at ``imgsz=160``, ``criterion=None``):

```console
identical student/teacher KD total: 0.0016463587526232004
  kd_cls -0.0
  kd_obj 0.003292717505246401
  kd_box 0.0

kd_obj over seeds 0..5: 3.84e-03  5.51e-03  7.72e-03  7.92e-03  8.21e-03  6.49e-03
```

``kd_obj`` there is a pure BatchNorm-regime artefact. Its size scales with how far
the current batch's statistics sit from the teacher's stored running means — which
is exactly why the six seeds disagree — so it is largest early in training
(smallest batches, KD at its most influential) and cannot be absorbed into a
constant tolerance.

The fix lives in :class:`~new_training.models.teacher.Teacher`, not here: the
teacher runs its KD forward with batch statistics while leaving every buffer
untouched (``track_running_stats=False``, so there is nothing to write), so
``kd_cls``, ``kd_obj`` and ``kd_box`` are all ``< 1e-5`` for identical weights.
This class does not and cannot detect a regime mismatch from the tensors alone —
both sides are just ``(B, nc, A)`` floats — so it is the caller's obligation to
supply teacher predictions from that regime. :meth:`Teacher.raw_forward` is the
only supported source; ``raw_forward(..., train_bn=False)`` exists for
diagnostics and its output must never reach this loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .detection import resolve_criterion

DEFAULT_SCORE_THRESHOLD = 0.5
DEFAULT_BOX_THRESHOLD = 0.5
OBJECTNESS_S_FLOOR = 1e-30
PROB_EPS = 1e-6
LOGIT_CLAMP = 30.0


class DistillationShapeError(ValueError):
    """Student and teacher raw outputs are not comparable."""


def _check_anchor_match(student: dict[str, Any], teacher: dict[str, Any]) -> None:
    s_boxes, t_boxes = student["boxes"], teacher["boxes"]
    s_scores, t_scores = student["scores"], teacher["scores"]
    if s_boxes.shape != t_boxes.shape:
        raise DistillationShapeError(
            f"student and teacher box tensors differ: student {tuple(s_boxes.shape)} "
            f"vs teacher {tuple(t_boxes.shape)}. The anchor grid is a function of "
            f"imgsz and of the model's strides, so teacher and student must run at "
            f"the same imgsz and produce the same feature-map pyramid."
        )
    if s_scores.shape != t_scores.shape:
        raise DistillationShapeError(
            f"student and teacher score tensors differ: student "
            f"{tuple(s_scores.shape)} vs teacher {tuple(t_scores.shape)}. A "
            f"different nc means the two models do not share a label space."
        )
    s_feats = [tuple(feature.shape) for feature in student["feats"]]
    t_feats = [tuple(feature.shape) for feature in teacher["feats"]]
    s_grid = [(shape[-2], shape[-1]) for shape in s_feats]
    t_grid = [(shape[-2], shape[-1]) for shape in t_feats]
    if s_grid != t_grid:
        raise DistillationShapeError(
            f"student feature grid {s_grid} differs from teacher {t_grid}; the "
            f"anchor grid would not correspond anchor-for-anchor. Only the spatial "
            f"dims matter: the channels are never read, because ``feats`` exist "
            f"solely so ``make_anchors`` can recover the stride pyramid."
        )


def objectness_proxy_logit(scores: torch.Tensor) -> torch.Tensor:
    """Exact logit of ``p_any = 1 - prod_c (1 - sigmoid(z_c))``.

    Computing ``1 - prod(1 - sigmoid(z))`` in probability space saturates: with
    ``nc=80`` and logits near ``-30`` the product rounds to ``1.0`` and the
    probability to ``0.0``, whose log is ``-inf``. The identity

        ``1 - sigmoid(z) = sigmoid(-z) = exp(-softplus(z))``

    turns the product into ``exp(-sum_c softplus(z_c))``, so with
    ``S = sum_c softplus(z_c)``,

        ``p_any = 1 - exp(-S)``

    and, since ``1 - p_any = exp(-S)``,

        ``logit(p_any) = log(p_any) - log(1 - p_any)
                       = log(-expm1(-S)) + S``.

    Both branches are evaluated with numerically stable primitives
    (``softplus``, ``expm1``, ``log1p``) and the whole expression is finite for
    every finite input, including ``S -> 0`` and ``S -> inf``. Probed against the
    naive probability-space form on logits from ``-40`` to ``+30``: identical to
    ``1e-7`` where the naive form is finite, and finite where the naive form
    returns ``inf`` or rounds to ``1.0``.

    Interpretation: ``p_any`` is the probability that *at least one* class fires
    at this anchor. It is a proxy for objectness, not objectness itself — the
    head has no channel that means "an object is here" — but it is the best
    available derived quantity and it is monotone in every class logit, so
    pushing it toward the teacher pushes the whole score field toward the
    teacher.

    ``S`` is floored at ``OBJECTNESS_S_FLOOR`` because the expression still has a
    finite domain with a hard edge: once ``S`` underflows to ``0.0`` (every class
    logit below about ``-120``, where ``softplus`` rounds to zero),
    ``expm1(-S)`` is ``-0.0``, ``log(0)`` is ``-inf``, and the backward pass
    returns ``nan`` for every input. Measured: logits of ``-130`` gave
    ``out=-inf`` and ``grad=nan``. ``yolov8n`` never produces logits that extreme
    (minimum observed ``-15.7``), so this was unreachable in practice — but the
    head is fine-tunable and a diverged run can reach it, and one ``nan`` gradient
    poisons every parameter from that step on. The floor turns the saturated case
    into a finite ``-69.08`` with zero gradient, which is the correct limit: a
    class configuration that confident should not receive an objectness push.
    """
    s = F.softplus(scores).sum(dim=1).clamp_min(OBJECTNESS_S_FLOOR)
    return torch.log(-torch.expm1(-s)) + s


def objectness_proxy(scores: torch.Tensor) -> torch.Tensor:
    """``p_any`` in probability space, clamped away from 0 and 1."""
    return torch.sigmoid(objectness_proxy_logit(scores)).clamp(PROB_EPS, 1.0 - PROB_EPS)


@dataclass
class DistillationConfigView:
    """The subset of ``DistillationConfig`` this loss reads."""

    cls_weight: float = 1.0
    obj_weight: float = 0.5
    box_weight: float = 0.5
    temperature: float = 2.0
    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    box_threshold: float = DEFAULT_BOX_THRESHOLD

    @classmethod
    def from_config(cls, config: Any, **extra: Any) -> "DistillationConfigView":
        return cls(
            cls_weight=float(getattr(config, "cls_weight", 1.0)),
            obj_weight=float(getattr(config, "obj_weight", 0.5)),
            box_weight=float(getattr(config, "box_weight", 0.5)),
            temperature=float(getattr(config, "temperature", 2.0)),
            **extra,
        )


class DistillationLoss:
    """KD-cls / KD-obj / KD-box over raw head outputs.

    The teacher output is detached before any arithmetic, and the class is
    constructed to be safe even if a caller passes a teacher whose parameters are
    (wrongly) trainable: ``teacher_scores``/``teacher_boxes`` are local detached
    tensors and nothing else from the teacher is retained.
    """

    name = "distillation"

    def __init__(
        self,
        config: Any,
        *,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        box_threshold: float = DEFAULT_BOX_THRESHOLD,
        criterion: Any | None = None,
        class_mask: Any | None = None,
    ) -> None:
        self._imgsz = 0.0
        self.config = DistillationConfigView.from_config(
            config, score_threshold=score_threshold, box_threshold=box_threshold
        )
        self.class_mask = class_mask
        if self.config.temperature <= 0:
            raise ValueError("distillation temperature must be > 0")
        if not 0.0 <= self.config.score_threshold < 1.0:
            raise ValueError("score_threshold must be in [0, 1)")
        if not 0.0 < self.config.box_threshold <= 1.0:
            raise ValueError("box_threshold must be in (0, 1]")
        self.criterion = criterion
        self.enabled = True

    @property
    def temperature(self) -> float:
        return self.config.temperature

    def __call__(self, ctx: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        teacher_preds = getattr(ctx, "teacher_preds", None)
        if teacher_preds is None:
            raise DistillationShapeError(
                "distillation is enabled but no teacher predictions were supplied; "
                "the trainer must run the teacher forward and put it in "
                "LossContext.teacher_preds"
            )
        self._imgsz = float(getattr(ctx, "imgsz", 0) or 0)
        return self.compute(ctx.preds, teacher_preds, getattr(ctx, "criterion", None))

    def compute(
        self,
        student_preds: dict[str, Any],
        teacher_preds: dict[str, Any],
        criterion: Any | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``(weighted_total, components)``.

        ``components`` holds the *unweighted* per-term values, detached, so the
        trainer can log both the raw term and the weight applied to it.
        """
        _check_anchor_match(student_preds, teacher_preds)
        effective_criterion = criterion if criterion is not None else self.criterion

        teacher_scores = teacher_preds["scores"].detach()
        teacher_boxes = teacher_preds["boxes"].detach()
        student_scores = student_preds["scores"]
        student_boxes = student_preds["boxes"]

        cls_value, cls_anchors = self._cls_term(
            student_scores, teacher_scores
        )
        obj_value = self._obj_term(student_scores, teacher_scores)
        box_value, box_anchors = self._box_term(
            student_boxes, teacher_boxes, teacher_scores, student_preds, effective_criterion
        )

        total = (
            self.config.cls_weight * cls_value
            + self.config.obj_weight * obj_value
            + self.config.box_weight * box_value
        )
        components = {
            "kd_cls": cls_value.detach(),
            "kd_obj": obj_value.detach(),
            "kd_box": box_value.detach(),
            "kd_total": total.detach(),
            "kd_cls_anchors": torch.as_tensor(float(cls_anchors), device=total.device),
            "kd_box_anchors": torch.as_tensor(float(box_anchors), device=total.device),
        }
        self._warn_if_starved(cls_anchors, box_anchors)
        return total, components

    def _warn_if_starved(self, cls_anchors: int, box_anchors: int) -> None:
        """Warn once when the confidence gate selects no anchors at all.

        ``_cls_term`` and ``_box_term`` only score anchors whose teacher
        confidence clears ``score_threshold``/``box_threshold`` (0.5 by default).
        On raw *pre-NMS* head outputs that gate is not the confidence an operator
        sees at inference: after NMS a detection at 0.5 is common, but the same
        object's pre-NMS anchors sit well below it. Measured on ``yolov8n`` with
        real images in ``train()`` mode (batch-statistics BN):

        ```console
        imgsz=160  max pre-NMS score 0.33   anchors > 0.5: 0 of 8400
        imgsz=320  max pre-NMS score 0.66   anchors > 0.5: 64 of 33600
        imgsz=640  max pre-NMS score 0.87   anchors > 0.5: 116 of 67200
        ```

        So a low-``imgsz`` run can train with the class and box KD terms
        *structurally* silent while ``kd_obj`` (which is unmasked) keeps
        reporting a non-zero value — a run that looks like it is distilling but
        is only distilling objectness. This is a warning rather than an error
        because the correct gate depends on the dataset, and a small number of
        selected anchors is a legitimate outcome; zero is the case that means the
        term is not doing anything and the operator should know.
        """
        if cls_anchors > 0 and box_anchors > 0:
            return
        if getattr(self, "_starved_warned", False):
            return
        self._starved_warned = True
        from frigate_learn.logutil import warning

        warning(
            "distillation selected no anchors; class/box KD terms are inactive",
            kd_cls_anchors=cls_anchors,
            kd_box_anchors=box_anchors,
            score_threshold=self.config.score_threshold,
            box_threshold=self.config.box_threshold,
            hint="raise imgsz, lower score_threshold/box_threshold, or accept "
            "that only the objectness term is distilling",
        )


    def _cls_term(
        self, student_scores: torch.Tensor, teacher_scores: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        temperature = self.config.temperature
        mask = teacher_scores.sigmoid().max(dim=1).values > self.config.score_threshold
        count = int(mask.sum())
        if count == 0:
            return student_scores.sum() * 0.0, 0

        student_log_probs = F.log_softmax(self._masked(student_scores) / temperature, dim=1)
        teacher_soft = F.softmax(self._masked(teacher_scores) / temperature, dim=1)
        kl = F.kl_div(student_log_probs, teacher_soft, reduction="none").sum(dim=1)
        value = (kl * mask.to(kl.dtype)).sum() / count
        return value * (temperature**2), count

    def _masked(self, scores: torch.Tensor) -> torch.Tensor:
        """Set frozen class columns to ``-1.0e4`` so softmax gives them zero mass.

        The detection loss freezes unconfigured columns (``class_space``), but the
        KD class term is a softmax over the whole class axis. Without this, the
        distillation term would reintroduce exactly the gradient the mask removes:
        measured on a two-class ``coco80`` run, frozen columns drifted by
        ``1.065e-03`` with KD on and exactly ``0.000e+00`` with it off.

        A large finite negative value rather than ``-inf``: ``-inf`` makes the KL
        element ``0 * (-inf)``, which is ``nan`` and poisons the whole loss (the
        probe returned ``kd_cls = nan``). ``-1e4`` drives the softmax mass of a
        frozen column to below float32 epsilon while keeping every product finite.

        The mask is moved to the scores' device rather than assumed to match. The
        trainer builds it on the resolved device, but a caller that constructs the
        loss separately can hand over a CPU mask for an MPS or CUDA model, and the
        resulting failure is a device mismatch at the first forward rather than at
        construction.
        """
        if self.class_mask is None:
            return scores
        mask = self.class_mask
        if mask.device != scores.device:
            mask = mask.to(scores.device)
        return scores.masked_fill(mask.view(1, -1, 1) == 0, -1.0e4)

    def _obj_term(
        self, student_scores: torch.Tensor, teacher_scores: torch.Tensor
    ) -> torch.Tensor:
        """Binary KL between the two objectness proxies, in logit space.

        ``BCEWithLogits(logit(p_s), p_t)`` equals ``H(p_t) + KL(p_t || p_s)``, so
        subtracting the (constant, detached) teacher entropy leaves the KL. This
        is what makes identical student and teacher outputs score exactly zero;
        plain BCE would report the teacher's own entropy, which is a large
        number for confident anchors and would be a false floor under the term.

        Under a class mask the proxy is computed over the *trainable* classes only,
        which changes what "objectness" means here: it becomes the probability that
        one of the configured classes fires, not that any COCO class does. That is
        the right target for a masked fine-tune — distilling towards an anchor
        firing for "bus" when the head is forbidden to learn "bus" would push the
        student in a direction it cannot represent — but it is a real semantic
        change, and it is why masked and unmasked runs report different `kd_obj`
        values on identical weights (measured: 0.0004 vs 0.0008).
        """
        teacher_prob = objectness_proxy(self._masked(teacher_scores))
        student_logit = objectness_proxy_logit(self._masked(student_scores)).clamp(
            -LOGIT_CLAMP, LOGIT_CLAMP
        )
        bce = F.binary_cross_entropy_with_logits(
            student_logit, teacher_prob, reduction="mean"
        )
        entropy = -(
            teacher_prob * torch.log(teacher_prob)
            + (1.0 - teacher_prob) * torch.log1p(-teacher_prob)
        ).mean()
        return bce - entropy.detach()

    def _box_term(
        self,
        student_boxes: torch.Tensor,
        teacher_boxes: torch.Tensor,
        teacher_scores: torch.Tensor,
        student_preds: dict[str, Any],
        criterion: Any | None,
    ) -> tuple[torch.Tensor, int]:
        if criterion is None:
            return student_boxes.sum() * 0.0, 0
        from ultralytics.utils.tal import make_anchors

        criterion = resolve_criterion(criterion)

        anchor_points, stride_tensor = make_anchors(
            student_preds["feats"], criterion.stride, 0.5
        )
        stride_tensor = stride_tensor.to(student_boxes.device)
        anchor_points = anchor_points.to(student_boxes.device)

        student_distri = student_boxes.permute(0, 2, 1).contiguous()
        teacher_distri = teacher_boxes.permute(0, 2, 1).contiguous()
        imgsz = float(self._imgsz) or 1.0
        student_decoded = (
            criterion.bbox_decode(anchor_points, student_distri) * stride_tensor / imgsz
        )
        teacher_decoded = (
            criterion.bbox_decode(anchor_points, teacher_distri) * stride_tensor / imgsz
        )

        mask = teacher_scores.sigmoid().max(dim=1).values > self.config.box_threshold
        count = int(mask.sum())
        if count == 0:
            return student_boxes.sum() * 0.0, 0

        elementwise = F.smooth_l1_loss(
            student_decoded, teacher_decoded, reduction="none", beta=0.01
        )
        value = (elementwise * mask.unsqueeze(-1).to(elementwise.dtype)).sum() / count
        return value, count

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cls_weight": self.config.cls_weight,
            "obj_weight": self.config.obj_weight,
            "box_weight": self.config.box_weight,
            "temperature": self.config.temperature,
            "score_threshold": self.config.score_threshold,
            "box_threshold": self.config.box_threshold,
        }


__all__ = [
    "DEFAULT_BOX_THRESHOLD",
    "DEFAULT_SCORE_THRESHOLD",
    "DistillationConfigView",
    "DistillationLoss",
    "DistillationShapeError",
    "objectness_proxy",
    "objectness_proxy_logit",
]
