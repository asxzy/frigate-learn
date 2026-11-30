"""Background-only false-positive scoring (detections on empty camera crops).

The golden set is built from detection crops, so every image in it contains an
object: a detector can score perfectly on golden and still hallucinate on the
plain background of the same camera, and no golden metric can see that. This
module scores a set of *background-only* images — tiles cut by
``collection.background`` from the same cameras, in the same detector-shaped
geometry — and reports:

* how many detections each class fires per image (the thing to drive down),
* the confidence distribution of those detections (they are low, or the model
  is not fixable by a threshold),
* the per-class ``min_confidence`` that zeroes background detections while
  losing at most ``max_recall_drop`` recall on the golden set.

The calibration pass over the golden set runs at ``conf_floor`` (well below the
benchmark's 0.25) and matches detections to ground truth greedily in descending
confidence order. Because the match order is confidence order, the matches at
any threshold ``t`` are exactly the prefix of matches with ``conf >= t``, so
recall at a threshold is read off a single pass instead of one pass per
threshold.

Nothing here is detector-specific: it only needs something with
``predict(image_path, confidence) -> list[Prediction]``.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..logutil import info
from .metrics import GroundTruth, iou

DEFAULT_CONF_FLOOR = 0.05
DEFAULT_RECALL_BUDGET = 0.02
THRESHOLD_GRID = tuple(round(0.05 * step, 2) for step in range(1, 20))
MATCH_IOU = 0.5


# --- background set --------------------------------------------------------


@dataclass(frozen=True)
class BackgroundImage:
    sample_id: str
    image_path: Path
    camera: str


class BackgroundSet:
    """A manifest-backed set of object-free images (one row per mined tile).

    ``<root>/manifest.jsonl`` holds one JSON object per tile with at least
    ``sample_id``, ``image`` and ``camera``; ``image`` is resolved relative to
    the manifest root, so a hand-built set can use ``images/…`` beside its
    manifest. An absolute ``image`` is accepted as-is — the miner stores one,
    because its tiles live in the shared image tree rather than under the set
    directory. Rows whose image is missing on disk are skipped, not fatal.
    """

    def __init__(self, root: Path, images: Sequence[BackgroundImage], version: str = "") -> None:
        self.root = Path(root)
        self.images = list(images)
        self.version = version or self.root.name

    @classmethod
    def load(cls, root: Path | str) -> "BackgroundSet":
        root = Path(root)
        manifest = root / "manifest.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(f"background set missing manifest: {manifest}")
        images: list[BackgroundImage] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            raw = record.get("image") or record.get("image_path") or ""
            if not raw:
                continue
            candidate = Path(raw)
            path = candidate if candidate.is_absolute() else root / candidate
            if not path.is_file():
                continue
            images.append(
                BackgroundImage(
                    sample_id=str(record.get("sample_id") or path.stem),
                    image_path=path,
                    camera=str(record.get("camera") or ""),
                )
            )
        return cls(root, images, version=str(root.name))

    def paths(self) -> list[Path]:
        return [img.image_path for img in self.images]

    def cameras(self) -> list[str]:
        return sorted({img.camera for img in self.images if img.camera})

    def __len__(self) -> int:
        return len(self.images)


# --- results ---------------------------------------------------------------


@dataclass
class ThresholdAdvice:
    """Per-class ``min_confidence`` recommendation."""

    label: str
    recommended_min_confidence: float | None
    background_false_positives: int
    golden_recall_at_floor: float | None
    golden_recall_at_threshold: float | None
    recall_cost: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "recommended_min_confidence": self.recommended_min_confidence,
            "background_false_positives": self.background_false_positives,
            "golden_recall_at_floor": self.golden_recall_at_floor,
            "golden_recall_at_threshold": self.golden_recall_at_threshold,
            "recall_cost": round(self.recall_cost, 4),
            "within_budget": self.within_budget,
        }

    @property
    def verdict(self) -> str:
        """``"nothing"``, ``"retrain"`` or ``"threshold"``.

        A class can lack a recommendation for two unrelated reasons, and the
        remedy differs: no background hit above the floor means the class is
        already quiet, while a recommendation the recall budget rejected means
        only more training negatives will silence it. Every field is optional —
        a class absent from golden has no recall at all to trade.
        """
        if self.recommended_min_confidence is None:
            return "nothing"
        return "threshold" if self.within_budget else "retrain"

    def describe(self, budget: float) -> str:
        """One human-readable line, safe for every combination of ``None``."""
        if self.verdict == "nothing":
            return (
                f"no background hit above the floor; nothing to calibrate "
                f"({self.background_false_positives} fp)"
            )
        if self.verdict == "retrain":
            return (
                f"no threshold within recall budget {budget:.3f}; "
                f"retrain on mined background ({self.background_false_positives} fp)"
            )
        floor = self.golden_recall_at_floor
        at = self.golden_recall_at_threshold
        recall = "recall n/a (no golden images)"
        if floor is not None and at is not None:
            recall = f"recall {floor:.3f}->{at:.3f}"
        return (
            f"min_confidence={self.recommended_min_confidence:.2f} "
            f"(fp {self.background_false_positives}->0, {recall})"
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThresholdAdvice":
        return cls(
            label=str(data.get("label", "")),
            recommended_min_confidence=data.get("recommended_min_confidence"),
            background_false_positives=int(data.get("background_false_positives", 0)),
            golden_recall_at_floor=data.get("golden_recall_at_floor"),
            golden_recall_at_threshold=data.get("golden_recall_at_threshold"),
            recall_cost=float(data.get("recall_cost", 0.0)),
            within_budget=bool(data.get("within_budget", True)),
        )


@dataclass
class BackgroundMetrics:
    name: str
    version: str
    images: int
    conf_floor: float
    total_detections: int
    per_class: dict[str, int] = field(default_factory=dict)
    per_camera: dict[str, dict[str, int]] = field(default_factory=dict)
    conf_quantiles: dict[str, list[float]] = field(default_factory=dict)
    thresholds: dict[str, ThresholdAdvice] = field(default_factory=dict)
    latency_ms: float | None = None
    # Every background detection's confidence, by class. The counts above are
    # measured at ``conf_floor`` so that low-confidence hallucinations stay
    # visible; this is what lets a consumer re-score them at the threshold the
    # model is actually deployed with (see ``detections_above_floor``).
    confidences: dict[str, list[float]] = field(default_factory=dict)

    @property
    def fp_per_image(self) -> float:
        return (self.total_detections / self.images) if self.images else 0.0

    def detections_for(self, label: str) -> int:
        return int(self.per_class.get(label, 0))

    def deployed_floor(self, label: str, budget: float | None = None) -> float | None:
        """The ``min_confidence`` this class ships with, or None if it has none.

        Only a floor the calibration cleared counts: a recommendation that costs
        more golden recall than the budget is not a threshold anyone deploys, so
        it must not be used to excuse a detection.

        ``budget`` re-decides that from the stored ``recall_cost``. The
        ``within_budget`` flag is frozen at benchmark time, so without this a
        deployment-policy change (``evaluation.background_recall_budget``) would
        be silently ignored until the next benchmark -- the gate would keep
        judging a class by a budget that is no longer configured. ``None`` keeps
        the stored verdict.
        """
        advice = self.thresholds.get(label)
        if advice is None:
            return None
        if budget is None:
            if not advice.within_budget:
                return None
        elif advice.recall_cost > budget + 1e-9:
            return None
        return advice.recommended_min_confidence

    def detections_above_floor(
        self,
        label: str,
        floors: dict[str, float] | None = None,
        *,
        budget: float | None = None,
    ) -> int:
        """Hits of ``label`` that survive the class's deployed floor.

        ``floors`` overrides the calibrated advice (the deploy step merges
        ``hailo.class_min_confidence`` on top of it, so the gate must too).
        Falls back to the raw count when per-detection confidences were not
        recorded (an older results file), because a stored count is the only
        evidence there is and dropping it would turn "unmeasured" into "clean".

        ``budget`` re-decides whether the calibrated advice is deployable; see
        :meth:`deployed_floor`.
        """
        if floors is not None and label in floors:
            floor: float | None = floors[label]
        else:
            floor = self.deployed_floor(label, budget)
        confs = self.confidences.get(label)
        if floor is None or not confs:
            return self.detections_for(label)
        return sum(1 for conf in confs if conf >= floor)

    def detections_at_operating_point(self, floors: dict[str, float] | None = None) -> int:
        """Total background detections that survive their per-class floors."""
        labels = set(self.per_class) | set(self.confidences)
        return sum(self.detections_above_floor(label, floors) for label in labels)

    def fp_per_image_at(self, floors: dict[str, float] | None = None) -> float:
        if not self.images:
            return 0.0
        return self.detections_at_operating_point(floors) / self.images

    @property
    def fp_per_image_at_operating_point(self) -> float:
        return self.fp_per_image_at()

    def suppressed_by_floor(self, floors: dict[str, float] | None = None) -> dict[str, int]:
        """Per class, how many hits the deployed floor removes."""
        return {
            label: self.detections_for(label) - self.detections_above_floor(label, floors)
            for label in sorted(self.per_class)
            if self.detections_for(label) - self.detections_above_floor(label, floors) > 0
        }

    def recommended_min_confidence(self, budget: float | None = None) -> dict[str, float]:
        """Per-class threshold for the classes that fire on background.

        Only thresholds the calibration cleared are returned: a recommendation
        that costs more golden recall than ``recall_budget`` is not a threshold,
        it is a training problem, and the deploy snippet must not suggest it.

        ``budget`` re-decides deployability from the stored ``recall_cost`` so a
        policy change applies without re-benchmarking; ``None`` uses the stored
        verdict.
        """
        out: dict[str, float] = {}
        for label, advice in self.thresholds.items():
            if advice.recommended_min_confidence is None:
                continue
            if self.per_class.get(label, 0) <= 0:
                continue
            within = (
                advice.within_budget
                if budget is None
                else advice.recall_cost <= budget + 1e-9
            )
            if within:
                out[label] = advice.recommended_min_confidence
        return out

    def to_dict(self, floors: dict[str, float] | None = None) -> dict[str, Any]:
        at_point = self.fp_per_image_at(floors)
        return {
            "name": self.name,
            "version": self.version,
            "kind": "background",
            "images": self.images,
            "conf_floor": self.conf_floor,
            "total_detections": self.total_detections,
            "fp_per_image": round(self.fp_per_image, 6),
            "per_class": dict(sorted(self.per_class.items())),
            "per_camera": {
                cam: dict(sorted(counts.items()))
                for cam, counts in sorted(self.per_camera.items())
            },
            "conf_quantiles": {k: [round(v, 4) for v in vals] for k, vals in sorted(self.conf_quantiles.items())},
            "confidences": {k: [round(v, 4) for v in vals] for k, vals in sorted(self.confidences.items())},
            "thresholds": {k: v.to_dict() for k, v in sorted(self.thresholds.items())},
            "latency_ms": round(self.latency_ms, 3) if self.latency_ms else None,
            "fp_per_image_at_operating_point": round(at_point, 6),
            "detections_at_operating_point": self.detections_at_operating_point(floors),
            "suppressed_by_floor": self.suppressed_by_floor(floors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BackgroundMetrics":
        return cls(
            name=str(data.get("name", "background")),
            version=str(data.get("version", "")),
            images=int(data.get("images", 0)),
            conf_floor=float(data.get("conf_floor", DEFAULT_CONF_FLOOR)),
            total_detections=int(data.get("total_detections", 0)),
            per_class=dict(data.get("per_class") or {}),
            per_camera={k: dict(v) for k, v in (data.get("per_camera") or {}).items()},
            conf_quantiles={k: list(v) for k, v in (data.get("conf_quantiles") or {}).items()},
            confidences={k: list(v) for k, v in (data.get("confidences") or {}).items()},
            thresholds={
                k: ThresholdAdvice.from_dict(v)
                for k, v in (data.get("thresholds") or {}).items()
            },
            latency_ms=data.get("latency_ms"),
        )


# --- scoring ---------------------------------------------------------------


def _quantiles(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)

    def pick(q: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]

    return [pick(0.5), pick(0.9), pick(0.99), ordered[-1]]


def _recall_at(sorted_confs: Sequence[float], matched: int, total_gt: int, threshold: float) -> float:
    """Recall at ``threshold`` from a single confidence-ordered match pass."""
    if total_gt <= 0:
        return 0.0
    kept = sum(1 for conf in sorted_confs if conf >= threshold)
    return min(kept, matched) / total_gt


def _golden_pass(backend, examples: Iterable[Any], conf_floor: float) -> dict[str, list[float]]:
    """Per-class confidences of greedy matches, in descending confidence order."""
    matched_confs: dict[str, list[float]] = {}
    for example in examples:
        preds = list(backend.predict(example.image_path, confidence=conf_floor))
        truths: Sequence[GroundTruth] = example.ground_truth
        labels = {g.label for g in truths} | {p.label for p in preds}
        for label in labels:
            label_preds = sorted(
                (p for p in preds if p.label == label),
                key=lambda p: p.confidence,
                reverse=True,
            )
            label_truths = [g for g in truths if g.label == label]
            taken: set[int] = set()
            for pred in label_preds:
                best, best_iou = -1, MATCH_IOU
                for idx, truth in enumerate(label_truths):
                    if idx in taken:
                        continue
                    score = iou(pred.box, truth.box)
                    if score > best_iou:
                        best, best_iou = idx, score
                if best >= 0:
                    taken.add(best)
                    matched_confs.setdefault(label, []).append(pred.confidence)
    for confs in matched_confs.values():
        confs.sort(reverse=True)
    return matched_confs


def _matched_recall(matched_confs: Sequence[float], total_gt: int) -> float:
    return (len(matched_confs) / total_gt) if total_gt else 0.0


def _advise(
    label: str,
    background_confs: Sequence[float],
    golden_confs: Sequence[float],
    golden_total: int,
    recall_budget: float,
) -> ThresholdAdvice:
    """Smallest grid threshold that silences the class on background."""
    recall_floor = _matched_recall(golden_confs, golden_total) if golden_total else None
    if not background_confs:
        return ThresholdAdvice(
            label=label,
            recommended_min_confidence=None,
            background_false_positives=0,
            golden_recall_at_floor=recall_floor,
            golden_recall_at_threshold=None,
            recall_cost=0.0,
            within_budget=True,
        )
    for threshold in THRESHOLD_GRID:
        if any(conf >= threshold for conf in background_confs):
            continue
        recall_at = (
            _recall_at(golden_confs, len(golden_confs), golden_total, threshold)
            if golden_total
            else None
        )
        cost = (recall_floor - recall_at) if (recall_floor is not None and recall_at is not None) else 0.0
        return ThresholdAdvice(
            label=label,
            recommended_min_confidence=threshold,
            background_false_positives=len(background_confs),
            golden_recall_at_floor=recall_floor,
            golden_recall_at_threshold=recall_at,
            recall_cost=cost,
            within_budget=cost <= recall_budget + 1e-9,
        )
    return ThresholdAdvice(
        label=label,
        recommended_min_confidence=1.0,
        background_false_positives=len(background_confs),
        golden_recall_at_floor=recall_floor,
        golden_recall_at_threshold=0.0 if golden_total else None,
        recall_cost=recall_floor or 0.0,
        within_budget=False,
    )


def evaluate_background(
    backend,
    bg_set: BackgroundSet,
    *,
    conf_floor: float = DEFAULT_CONF_FLOOR,
    golden: Any | None = None,
    classes: Sequence[str] | None = None,
    recall_budget: float = DEFAULT_RECALL_BUDGET,
) -> BackgroundMetrics:
    """Score ``backend`` on background images; optionally calibrate thresholds.

    ``golden`` is an optional :class:`~frigate_learn.evaluation.golden.GoldenDataset`
    used only for the threshold recommendation (recall at the recommended
    threshold). Without it the recommendation reports the background counts and
    no recall cost.
    """
    images = bg_set.images
    info("background benchmark started", candidate=backend.name, images=len(images))

    per_class_conf: dict[str, list[float]] = {}
    per_class_count: dict[str, int] = {}
    per_camera: dict[str, dict[str, int]] = {}
    latencies: list[float] = []
    total = 0

    for index, image in enumerate(images, start=1):
        start = time.perf_counter()
        preds = list(backend.predict(image.image_path, confidence=conf_floor))
        latencies.append((time.perf_counter() - start) * 1000.0)
        for pred in preds:
            per_class_conf.setdefault(pred.label, []).append(float(pred.confidence))
            per_class_count[pred.label] = per_class_count.get(pred.label, 0) + 1
            counts = per_camera.setdefault(image.camera or "unknown", {})
            counts[pred.label] = counts.get(pred.label, 0) + 1
            total += 1
        if index % max(1, len(images) // 10) == 0:
            info(
                "background benchmark progress",
                candidate=backend.name,
                processed=index,
                total=len(images),
                detections=total,
            )

    matched_confs: dict[str, list[float]] = {}
    golden_total: dict[str, int] = {}
    if golden is not None:
        from .benchmark import golden_to_examples

        class_names = list(classes) if classes else list(golden.classes)
        examples = golden_to_examples(golden, class_names)
        matched_confs = _golden_pass(backend, examples, conf_floor)
        for example in examples:
            for truth in example.ground_truth:
                golden_total[truth.label] = golden_total.get(truth.label, 0) + 1

    thresholds: dict[str, ThresholdAdvice] = {}
    for label in sorted(set(per_class_count) | set(matched_confs)):
        confs = per_class_conf.get(label, [])
        gt = golden_total.get(label, 0)
        thresholds[label] = _advise(
            label,
            confs,
            matched_confs.get(label, []),
            gt,
            recall_budget,
        )

    metrics = BackgroundMetrics(
        name=backend.name,
        version=bg_set.version,
        images=len(images),
        conf_floor=conf_floor,
        total_detections=total,
        per_class=per_class_count,
        per_camera=per_camera,
        conf_quantiles={label: _quantiles(confs) for label, confs in per_class_conf.items()},
        thresholds=thresholds,
        latency_ms=statistics.mean(latencies) if latencies else None,
        confidences={label: sorted(confs) for label, confs in per_class_conf.items()},
    )
    info(
        "background benchmark finished",
        candidate=backend.name,
        images=metrics.images,
        detections=metrics.total_detections,
        fp_per_image=round(metrics.fp_per_image, 4),
        classes=",".join(
            f"{k}={v}" for k, v in sorted(per_class_count.items(), key=lambda kv: -kv[1])[:5]
        ) or "none",
    )
    return metrics


# --- JSON helpers ----------------------------------------------------------


def results_to_json(results: Sequence[BackgroundMetrics], path: Path) -> None:
    payload = {"schema": 1, "results": [r.to_dict() for r in results]}
    Path(path).write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def results_from_json(path: Path | str) -> list[BackgroundMetrics]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [BackgroundMetrics.from_dict(r) for r in data.get("results", [])]


def best_result(results: Sequence[BackgroundMetrics]) -> BackgroundMetrics | None:
    """Fewest background detections per image; ties broken by fewer detections."""
    if not results:
        return None
    return min(results, key=lambda r: (round(r.fp_per_image, 6), r.total_detections))


__all__ = [
    "DEFAULT_CONF_FLOOR",
    "DEFAULT_RECALL_BUDGET",
    "THRESHOLD_GRID",
    "BackgroundImage",
    "BackgroundSet",
    "BackgroundMetrics",
    "ThresholdAdvice",
    "evaluate_background",
    "results_to_json",
    "results_from_json",
    "best_result",
]
