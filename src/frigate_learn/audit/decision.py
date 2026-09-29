"""Decision engine: the two-stage auditor agreement rule.

The rule is centralized in :func:`decide_sample`. For every Frigate object
the pipeline collects two independent auditors — the SAM teacher (grounds
the Frigate label inside the box; valid result above threshold = agrees)
and the blind reader VLM/decider (answers the stage-1 verification
questions). The decision:

Stage 1 (verification)
  * SAM agrees: valid result whose class canonicalizes to the Frigate label
  * VLM agrees: ``label_agrees`` and ``box_covers_object`` both true

  KEEP requires ALL auditors to agree AND the optional deterministic
  geometry gates to pass. A KEEP is labeled with the Frigate label and the
  SAM-refined box/mask.

Stage 2 (presence fallback), only when the stage-1 auditors do NOT all
agree (and neither reader failed environmentally): the reader is asked the
label-free presence question.

  * reader says NO object AND SAM did not agree  => confirmed false
    positive: DROP ``verified_false_positive`` with failing condition
    ``object_present`` — this feeds the hard-negative exports and the
    dataset builder's background samples.
  * reader says NO object but SAM had agreed      => contradictory
    evidence: DROP ``verification_failed``, never a hard negative.
  * reader says an object IS present              => unresolved
    disagreement: DROP ``verification_failed``.

Environmental failures are never content decisions: a VLM transport
failure at either stage is PENDING (retried by ``--resume``); a SAM
backend failure (``sam_failure``) stays final only when the backend was
really missing (the pipeline refreshes those on ``--resume`` once it is
back). There is no UNCERTAIN bucket.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import Decision, GeometryMetrics, PresenceVerdict, SamResult, VlmResult

REASON_SAM_FAILURE = "sam_failure"
REASON_SAM_GEOMETRY = "sam_geometry"
REASON_VLM_FAILURE = "vlm_failure"
REASON_VLM_MALFORMED = "vlm_malformed"
REASON_VERIFICATION_FAILED = "verification_failed"
REASON_VERIFIED_FALSE_POSITIVE = "verified_false_positive"

_CLASS_SYNONYMS: dict[str, frozenset[str]] = {
    "person": frozenset({"person", "people", "human", "man", "woman", "pedestrian"}),
    "car": frozenset({"car", "sedan", "automobile", "suv", "pickup"}),
    "bicycle": frozenset({"bicycle", "bike", "cycle"}),
    "motorcycle": frozenset({"motorcycle", "motorbike", "motor bike"}),
    "bird": frozenset({"bird"}),
    "cat": frozenset({"cat", "kitty"}),
    "dog": frozenset({"dog", "puppy"}),
    "suitcase": frozenset({"suitcase", "luggage"}),
}


def canonical_label(label: str, ontology: list[str] | None) -> str:
    """Map a label to a canonical vocabulary member ("" when unmatched).

    Without a vocabulary the raw normalized label is returned so plain
    equality still holds; with a vocabulary, synonyms are resolved and
    out-of-vocabulary labels collapse to "".
    """
    text = (label or "").strip().lower()
    if not text:
        return ""
    if ontology is None:
        return text
    for cls in ontology:
        norm = cls.strip().lower()
        if not norm:
            continue
        members = _CLASS_SYNONYMS.get(norm, frozenset({norm}))
        if text in members:
            return norm
    return ""


@dataclass
class GeometryThresholds:
    """Deterministic geometry gates for the acceptance rule.

    All gates are opt-in: the defaults do not reject anything (they only
    *record* geometry). Set real values in configuration once you have
    validated them against a sample of your dataset. Documented example
    values are given next to each field.
    """

    min_mask_area: int = 0
    min_bbox_iou: float = 0.0
    mask_bbox_ratio_min: float = 0.0
    mask_bbox_ratio_max: float = math.inf
    min_mask_frigate_containment: float = 0.0

    def violations(self, geometry: GeometryMetrics) -> list[str]:
        """Names of the geometry gates that fail (empty when all pass)."""
        failed: list[str] = []
        if geometry.mask_area < self.min_mask_area:
            failed.append("mask_area")
        if geometry.bbox_iou < self.min_bbox_iou:
            failed.append("bbox_iou")
        if geometry.mask_bbox_ratio < self.mask_bbox_ratio_min:
            failed.append("mask_bbox_ratio_min")
        if geometry.mask_bbox_ratio > self.mask_bbox_ratio_max:
            failed.append("mask_bbox_ratio_max")
        if geometry.mask_frigate_containment < self.min_mask_frigate_containment:
            failed.append("mask_frigate_containment")
        return failed

    def as_dict(self) -> dict:
        return {
            "min_mask_area": self.min_mask_area,
            "min_bbox_iou": self.min_bbox_iou,
            "mask_bbox_ratio_min": self.mask_bbox_ratio_min,
            "mask_bbox_ratio_max": self.mask_bbox_ratio_max,
            "min_mask_frigate_containment": self.min_mask_frigate_containment,
        }


def sam_result_is_valid(sam_result: SamResult | None) -> bool:
    """SAM produced a usable result (teacher guarantees non-empty mask)."""
    return sam_result is not None and sam_result.is_valid()


def sam_agrees(sam_result: SamResult | None, frigate_label: str) -> bool:
    """Auditor 1 agreement: SAM's class canonicalizes to the Frigate label.

    With the default candidate set (the Frigate class only) this is
    "SAM found an object of that class in the box"; with extra configured
    candidates a different SAM pick is a disagreement.
    """
    if not sam_result_is_valid(sam_result):
        return False
    target = canonical_label(frigate_label, [frigate_label])
    return canonical_label(sam_result.class_name, [frigate_label]) == target


def is_valid_training_sample(
    sam_result: SamResult | None,
    vlm_result: VlmResult | None,
    frigate_label: str,
    *,
    geometry: GeometryMetrics | None = None,
    gates: GeometryThresholds | None = None,
) -> bool:
    """The stage-1 acceptance condition: every auditor agrees (+ gates)."""
    if not sam_agrees(sam_result, frigate_label):
        return False
    if vlm_result is None or not vlm_result.all_conditions_met:
        return False
    return gates is None or geometry is None or not gates.violations(geometry)


def decide_sample(
    sam_result: SamResult | None,
    vlm_result: VlmResult | None,
    presence_result: PresenceVerdict | None,
    geometry: GeometryMetrics | None,
    frigate_label: str,
    *,
    gates: GeometryThresholds | None = None,
    vlm_error: str | None = None,
    presence_error: str | None = None,
) -> Decision:
    """Produce the final per-sample decision with a stable reason code.

    * ``KEEP`` is the only accepted status (all auditors agree + gates).
    * ``DROP`` carries a reason: ``sam_failure``, ``sam_geometry``,
      ``vlm_failure``/``vlm_malformed``, ``verified_false_positive``
      (confirmed empty crop -> hard negative) or ``verification_failed``
      (unresolved disagreement).
    * ``PENDING`` means a VLM transport failure at either stage; `--resume`
      retries it. It is never a decision about content.
    """
    if not sam_result_is_valid(sam_result):
        if presence_result is None:
            if presence_error == "transport":
                return Decision(
                    status="PENDING",
                    reason=REASON_VLM_FAILURE,
                    frigate_label=frigate_label,
                )
            if presence_error == "malformed":
                return Decision(
                    status="DROP",
                    reason=REASON_VLM_MALFORMED,
                    frigate_label=frigate_label,
                )
            return Decision(
                status="DROP",
                reason=REASON_SAM_FAILURE,
                frigate_label=frigate_label,
            )
        return _presence_outcome(
            presence_result,
            frigate_label,
            sam_agree=False,
            presence_error=presence_error,
            sam_result=None,
        )

    if vlm_result is None:
        if vlm_error == "transport":
            return Decision(
                status="PENDING",
                reason=REASON_VLM_FAILURE,
                frigate_label=frigate_label,
                sam_class=sam_result.class_name,
            )
        reason = REASON_VLM_MALFORMED if vlm_error == "malformed" else REASON_VLM_FAILURE
        return Decision(
            status="DROP",
            reason=reason,
            frigate_label=frigate_label,
            sam_class=sam_result.class_name,
        )

    gates = gates if gates is not None else GeometryThresholds()
    agree = sam_agrees(sam_result, frigate_label) and vlm_result.all_conditions_met
    if agree:
        geometry_violations = gates.violations(geometry) if geometry is not None else []
        if geometry_violations:
            return Decision(
                status="DROP",
                reason=REASON_SAM_GEOMETRY,
                frigate_label=frigate_label,
                sam_class=sam_result.class_name,
                failing_conditions=[f"geometry:{v}" for v in geometry_violations],
            )
        return Decision(
            status="KEEP",
            reason=None,
            frigate_label=frigate_label,
            sam_class=sam_result.class_name,
            training_label=frigate_label,
            bbox_source="sam",
            mask_source="sam",
        )

    if presence_result is None:
        if presence_error == "transport":
            return Decision(
                status="PENDING",
                reason=REASON_VLM_FAILURE,
                frigate_label=frigate_label,
                sam_class=sam_result.class_name,
            )
        if presence_error == "malformed":
            return Decision(
                status="DROP",
                reason=REASON_VLM_MALFORMED,
                frigate_label=frigate_label,
                sam_class=sam_result.class_name,
            )
        return Decision(
            status="DROP",
            reason=REASON_VLM_FAILURE,
            frigate_label=frigate_label,
            sam_class=sam_result.class_name,
        )
    return _presence_outcome(
        presence_result,
        frigate_label,
        sam_agree=sam_agrees(sam_result, frigate_label),
        presence_error=presence_error,
        sam_result=sam_result,
    )


def _presence_outcome(
    presence_result: PresenceVerdict,
    frigate_label: str,
    *,
    sam_agree: bool,
    presence_error: str | None,
    sam_result: SamResult | None,
) -> Decision:
    """Stage-2 resolution for a disagreement (SAM failed or auditors split)."""
    sam_class = sam_result.class_name if sam_result is not None else None
    if presence_error == "transport":
        return Decision(
            status="PENDING",
            reason=REASON_VLM_FAILURE,
            frigate_label=frigate_label,
            sam_class=sam_class,
        )
    if presence_error == "malformed":
        return Decision(
            status="DROP",
            reason=REASON_VLM_MALFORMED,
            frigate_label=frigate_label,
            sam_class=sam_class,
        )
    if not presence_result.object_present:
        if sam_agree:
            return Decision(
                status="DROP",
                reason=REASON_VERIFICATION_FAILED,
                frigate_label=frigate_label,
                sam_class=sam_class,
                failing_conditions=["ambiguous_presence"],
            )
        return Decision(
            status="DROP",
            reason=REASON_VERIFIED_FALSE_POSITIVE,
            frigate_label=frigate_label,
            sam_class=sam_class,
            failing_conditions=["object_present"],
        )
    return Decision(
        status="DROP",
        reason=REASON_VERIFICATION_FAILED,
        frigate_label=frigate_label,
        sam_class=sam_class,
        failing_conditions=["presence_confirmed"],
    )


__all__ = [
    "REASON_SAM_FAILURE",
    "REASON_SAM_GEOMETRY",
    "REASON_VERIFICATION_FAILED",
    "REASON_VERIFIED_FALSE_POSITIVE",
    "REASON_VLM_FAILURE",
    "REASON_VLM_MALFORMED",
    "GeometryThresholds",
    "canonical_label",
    "decide_sample",
    "is_valid_training_sample",
    "sam_agrees",
    "sam_result_is_valid",
]