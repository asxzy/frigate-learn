"""Decision engine tests: the two-stage auditor agreement rule.

KEEP only when SAM agrees AND the stage-1 reader agrees (label_agrees +
box_covers_object) AND the optional geometry gates pass, or when the reader
agrees with the label and SAM grounds the object but the stored Frigate box
does not cover it -- the KEEP path relabels with the SAM box, so that box
cannot disprove the content. When the stage-1 auditors do not agree, stage 2
(presence) resolves: no object => hard negative (verified_false_positive)
unless SAM grounded the crop (sam_grounding_ratio), which stays an unresolved
verification_failed; object present => DROP; stage-2/reader transport
failures => PENDING. No auto-relabeling, no UNCERTAIN bucket.
"""

from __future__ import annotations

import numpy as np

from frigate_learn.audit.decision import (
    REASON_SAM_FAILURE,
    REASON_SAM_GEOMETRY,
    REASON_VERIFICATION_FAILED,
    REASON_VERIFIED_FALSE_POSITIVE,
    REASON_VLM_FAILURE,
    REASON_VLM_MALFORMED,
    GeometryThresholds,
    canonical_label,
    decide_sample,
    is_valid_training_sample,
)
from frigate_learn.audit.geometry import compute_geometry
from frigate_learn.audit.types import (
    BoundingBox,
    Mask,
    PresenceVerdict,
    SamResult,
    VlmResult,
)


def _mask(shape=(100, 100), block=(20, 20, 80, 80)) -> Mask:
    m = np.zeros(shape, dtype=bool)
    y1, x1, y2, x2 = block
    m[y1:y2, x1:x2] = True
    return Mask(m)


def _sam_result(**kw) -> SamResult:
    defaults = {
        "class_name": "person",
        "bbox": BoundingBox(10, 10, 90, 90),
        "mask": _mask(),
        "confidence": 0.9,
    }
    defaults.update(kw)
    return SamResult(**defaults)


def _vlm(**kw) -> VlmResult:
    defaults = {
        "label_agrees": True,
        "box_covers_object": True,
        "raw": {},
    }
    defaults.update(kw)
    return VlmResult(**defaults)


def _presence(**kw) -> PresenceVerdict:
    defaults = {"object_present": True, "raw": {}}
    defaults.update(kw)
    return PresenceVerdict(**defaults)


def _geometry():
    return compute_geometry(
        BoundingBox(0, 0, 100, 100),
        BoundingBox(10, 10, 90, 90),
        _mask(),
    )


def _call(sam=None, vlm=None, presence=None, label="person", **kw):
    return decide_sample(
        sam if sam is not None else _sam_result(),
        vlm,
        presence,
        _geometry() if sam is not None else None,
        label,
        **kw,
    )


def test_all_agree_keeps():
    sam = _sam_result()
    vlm = _vlm()
    decision = decide_sample(sam, vlm, None, _geometry(), "person")
    assert decision.status == "KEEP"
    assert decision.training_label == "person"
    assert decision.frigate_label == "person"
    assert decision.bbox_source == "sam"
    assert decision.mask_source == "sam"
    assert is_valid_training_sample(sam, vlm, "person") is True
    assert is_valid_training_sample(sam, vlm, "person",
                                    geometry=_geometry(), gates=GeometryThresholds()) is True


def test_all_agree_is_final_without_stage2():
    decision = decide_sample(_sam_result(), _vlm(), None, _geometry(), "person")
    assert decision.status == "KEEP"
    assert decision.failing_conditions == []


def test_sam_failure_without_stage2_drops():
    decision = decide_sample(None, None, None, None, "person")
    assert decision.status == "DROP"
    assert decision.reason == REASON_SAM_FAILURE
    assert is_valid_training_sample(None, _vlm(), "person") is False
    bad_sam = _sam_result(mask=Mask(np.zeros((10, 10), dtype=bool)))
    assert decide_sample(bad_sam, None, None, None, "person").status == "DROP"


def test_sam_failure_stage2_no_object_is_hard_negative():
    decision = decide_sample(
        None, None, _presence(object_present=False), None, "person"
    )
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFIED_FALSE_POSITIVE
    assert "object_present" in decision.failing_conditions


def test_sam_failure_stage2_object_present_drops():
    decision = decide_sample(None, None, _presence(), None, "person")
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFICATION_FAILED
    assert "object_present" not in decision.failing_conditions


def test_sam_failure_stage2_transport_pending():
    decision = decide_sample(
        None, None, None, None, "person", presence_error="transport"
    )
    assert decision.status == "PENDING"
    assert decision.reason == REASON_VLM_FAILURE


def test_sam_failure_stage2_malformed_drops():
    decision = decide_sample(
        None, None, None, None, "person", presence_error="malformed"
    )
    assert decision.status == "DROP"
    assert decision.reason == REASON_VLM_MALFORMED


def test_vlm_stage1_transport_pending():
    decision = _call(vlm=None, vlm_error="transport")
    assert decision.status == "PENDING"
    assert decision.reason == REASON_VLM_FAILURE
    assert is_valid_training_sample(_sam_result(), None, "person") is False


def test_vlm_stage1_malformed_drops():
    decision = _call(vlm=None, vlm_error="malformed")
    assert decision.status == "DROP"
    assert decision.reason == REASON_VLM_MALFORMED


def test_vlm_label_disagree_stage2_no_object_is_hard_negative():
    """VLM disagrees with the label AND SAM disagreed too; stage 2 finds
    nothing => confirmed false positive (hard negative)."""
    sam = _sam_result(class_name="cat")
    vlm = _vlm(label_agrees=False)
    decision = decide_sample(
        sam, vlm, _presence(object_present=False), _geometry(), "person"
    )
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFIED_FALSE_POSITIVE
    assert "object_present" in decision.failing_conditions


def test_vlm_label_disagree_stage2_object_present_drops():
    vlm = _vlm(label_agrees=False)
    decision = decide_sample(
        _sam_result(), vlm, _presence(), _geometry(), "person"
    )
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFICATION_FAILED
    assert "presence_confirmed" in decision.failing_conditions


def test_bbox_not_covering_drops_when_sam_does_not_ground():
    """An ungrounded mask cannot rescue a failed box-coverage check.

    ``box_covers_object`` false used to DROP unconditionally. It now keeps the
    sample when SAM actually grounded the object, because the KEEP path
    relabels with the SAM box and the stored Frigate box is replaced anyway.
    What must not change: a prompt-following sliver from SAM is no evidence the
    object is there, so this crop stays a DROP.
    """
    sam = _sam_result(mask=_mask(block=(0, 0, 1, 1)))
    vlm = _vlm(box_covers_object=False)
    decision = decide_sample(sam, vlm, _presence(), _geometry(), "person")
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFICATION_FAILED
    assert "presence_confirmed" in decision.failing_conditions
    assert is_valid_training_sample(sam, vlm, "person") is False


def test_ungrounded_sam_agree_stage2_no_object_is_hard_negative():
    """SAM agrees with the label but its mask covers a sliver of the crop.
    Prompted with the expected class SAM segments something on any crop, so an
    ungrounded agreement does not veto the negative — only records it."""
    sam = _sam_result(mask=_mask(block=(0, 0, 1, 1)))
    vlm = _vlm(label_agrees=False)
    decision = decide_sample(
        sam, vlm, _presence(object_present=False), _geometry(), "person"
    )
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFIED_FALSE_POSITIVE
    assert "object_present" in decision.failing_conditions
    assert "ambiguous_presence" in decision.failing_conditions


def test_grounded_sam_agree_stage2_no_object_is_not_hard_negative():
    """SAM agrees AND grounds a real region of the crop while the reader says
    the box is empty: a genuine contradiction, which must never be trained as
    background."""
    sam = _sam_result()
    vlm = _vlm(label_agrees=False)
    decision = decide_sample(
        sam, vlm, _presence(object_present=False), _geometry(), "person"
    )
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFICATION_FAILED
    assert "ambiguous_presence" in decision.failing_conditions
    assert "object_present" not in decision.failing_conditions


def test_sam_class_mismatch_triggers_stage2():
    sam = _sam_result(class_name="cat")
    decision = decide_sample(sam, _vlm(), _presence(), _geometry(), "person")
    assert decision.status == "DROP"
    assert decision.reason == REASON_VERIFICATION_FAILED


def test_synonym_sam_label_agrees():
    sam = _sam_result(class_name="pedestrian")
    decision = decide_sample(sam, _vlm(), None, _geometry(), "person")
    assert decision.status == "KEEP"
    assert canonical_label("human", ["person"]) == "person"


def test_stage2_missing_in_disagreement_is_drop_not_keep():
    decision = _call(vlm=_vlm(label_agrees=False), presence=None)
    assert decision.status == "DROP"
    assert decision.reason == REASON_VLM_FAILURE


def test_geometry_gate_drops():
    sam = _sam_result()
    vlm = _vlm()
    gates = GeometryThresholds(min_mask_area=999999)
    decision = decide_sample(sam, vlm, None, _geometry(), "person", gates=gates)
    assert decision.status == "DROP"
    assert decision.reason == REASON_SAM_GEOMETRY
    assert "geometry:mask_area" in decision.failing_conditions
    assert is_valid_training_sample(sam, vlm, "person",
                                    geometry=_geometry(), gates=gates) is False


def test_default_gates_do_not_reject():
    sam = _sam_result()
    gates = GeometryThresholds()
    assert gates.violations(_geometry()) == []
    assert decide_sample(sam, _vlm(), None, _geometry(), "person", gates=gates).status == "KEEP"


def test_keep_training_label_never_changes():
    for label in ["person", "cat", "dog"]:
        decision = decide_sample(
            _sam_result(class_name=label), _vlm(), None, _geometry(), label
        )
        assert decision.status == "KEEP"
        assert decision.training_label == label
        assert decision.frigate_label == label


def test_decision_as_dict_serializable():
    decision = _call(vlm=_vlm())
    d = decision.as_dict()
    assert d["status"] == "KEEP"
    assert d["training_label"] == "person"
    assert d["bbox_source"] == "sam"
    import json

    json.dumps(d)

def test_confirmed_object_with_a_sliver_frigate_box_is_kept():
    """Frigate's stored box is not evidence about what is in the crop.

    When the reader agrees with the label and SAM grounds the object above the
    grounding ratio, the object is really there -- the only failed condition is
    that the *stored box* does not cover it. Frigate records the whole region
    when its own detection fills the region, so these crops arrive with sliver
    or whole-frame boxes on a perfectly good cat/person. The KEEP path already
    relabels with the SAM-refined box (`bbox_source: "sam"`), so the stored box
    is replaced either way and has no reason to veto the sample.

    Dropping instead lost real cats: 40 of the 119 such samples in the audited
    store were `cat`, and all four inspected by eye were cats at bowls. Because
    the same crop then re-entered `v023ss` as an audit-DROP label, the poison
    reached training as a fully-labelled false positive.
    """
    sam = _sam_result()
    vlm = _vlm(label_agrees=True, box_covers_object=False)
    decision = decide_sample(
        sam, vlm, _presence(object_present=True), _geometry(), "person"
    )
    assert decision.status == "KEEP"
    assert decision.training_label == "person"
    assert decision.bbox_source == "sam"


def test_confirmed_object_with_an_ungrounded_mask_still_drops():
    """The grounding ratio still has to pass.

    A sliver-sized SAM mask is what a prompted SAM returns on a plain
    background crop, so it is no evidence that an object is there. Only a
    grounded mask may turn a failed box-coverage check into a KEEP.
    """
    sam = _sam_result(mask=_mask(block=(0, 0, 1, 1)))
    vlm = _vlm(label_agrees=True, box_covers_object=False)
    decision = decide_sample(
        sam, vlm, _presence(object_present=True), _geometry(), "person"
    )
    assert decision.status == "DROP"
    assert "presence_confirmed" in decision.failing_conditions
