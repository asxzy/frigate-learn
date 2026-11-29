"""Resume: a killed run continues instead of restarting.

The reliability module's unit tests prove the pieces (validation, restoration,
atomic writes). This file proves the *integration*: a real run that stops after
epoch 0, a real resume from its sidecar, and the two properties that make the
word "resume" honest —

1. the resumed run continues at epoch 1, it does not redo epoch 0;
2. it does not silently reset the optimizer or the schedule (the failure mode
   that produces a run claiming continuity while optimising from scratch).

The second property is asserted by *refusing* to resume, not by trusting it:
changing an unsafe knob must raise. A test that only checked "it ran again"
would pass on a pipeline that quietly started over.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

pytestmark = pytest.mark.slow


def _build_dataset(base: Path) -> Path:
    from PIL import Image
    import yaml

    root = base / "datasets" / "v001"
    for split_index, (split, count) in enumerate((("train", 8), ("val", 4))):
        for index in range(count):
            image = root / "images" / split / f"{split}{index}.jpg"
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (320, 240), (20 + index * 5, 50 + split_index * 50, 90)).save(image)
            label = root / "labels" / split / f"{split}{index}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(f"{index % 2} {0.3 + 0.04 * index:.4f} 0.5 0.2 0.2\n", encoding="utf-8")
    (root / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "person", 1: "cat"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return root


def _config(root: Path, dataset: Path, *, epochs: int, tag: str = "run", overrides=None):
    from frigate_learn.config import build_config
    from new_training.config import resolve_training_config

    app = build_config(
        {
            "classes": ["person", "cat"],
            "data": {"root": str(root)},
            "training": {
                "model": "yolov8n",
                "epochs": epochs,
                "image_size": 160,
                "batch": 2,
                "label_space": (overrides or {}).get("label_space", "subset"),
                "device": "cpu",
                **{
                    key: value
                    for key, value in (overrides or {}).items()
                    if key in {"lr0", "lrf", "seed", "label_space", "freeze"}
                },
            },
        },
        root,
    )
    extra = dict(overrides or {})
    config = resolve_training_config(
        app,
        model="yolov8n",
        dataset_version=dataset.name,
        epochs=epochs,
        imgsz=extra.pop("imgsz", None) or 160,
        batch=extra.pop("batch", None) or 2,
        device="cpu",
        tag=tag,
    )
    for name, value in extra.items():
        setattr(config, name, value)
    config.run_dir = root / "runs" / tag
    config.project = root / "runs"
    return config


def _dataset_yaml(dataset: Path) -> dict:
    import yaml

    return yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))


def _run(config, dataset, *, resume=None):
    from new_training.engine.pipeline import train_run

    return train_run(config, dataset_yaml=_dataset_yaml(dataset), resume=resume)


def _epochs_in_csv(run_dir: Path) -> list[int]:
    rows = list(
        csv.DictReader((run_dir / "results.csv").read_text(encoding="utf-8").splitlines())
    )
    return [int(row["epoch"]) for row in rows]


@pytest.fixture(scope="module")
def resumed(tmp_path_factory):
    base = tmp_path_factory.mktemp("resume")
    dataset = _build_dataset(base)

    first = _config(base, dataset, epochs=1)
    _run(first, dataset)
    run_dir = Path(first.run_dir)
    sidecar = run_dir / "checkpoints" / "resume_state.pt"
    assert sidecar.is_file(), "the first run must leave a resume sidecar"

    second = _config(base, dataset, epochs=2, tag="run")
    result = _run(second, dataset, resume=sidecar)
    return {"base": base, "dataset": dataset, "run_dir": run_dir, "result": result}


def test_resume_continues_at_the_next_epoch(resumed):
    epochs = _epochs_in_csv(resumed["run_dir"])
    assert epochs == [0, 1], (
        "a resume must append epoch 1 after the recorded epoch 0; "
        f"results.csv shows {epochs}"
    )


def test_resume_does_not_restart_the_run_directory(resumed):
    payload = json.loads((resumed["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert int(payload.get("resume_count", 0)) >= 1


def test_resume_keeps_the_same_run_id(resumed):
    manifest = json.loads(
        (resumed["run_dir"] / "manifest.json").read_text(encoding="utf-8")
    )
    run_json = json.loads((resumed["run_dir"] / "run.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == run_json["run_id"]


def test_resume_logs_the_resume_event(resumed):
    events = [
        json.loads(line)
        for line in (resumed["run_dir"] / "logs" / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    kinds = [event.get("kind") or event.get("event") for event in events]
    assert "resume" in kinds, f"no resume event recorded; kinds seen: {sorted(set(kinds))}"


def test_resume_refuses_a_changed_dataset(tmp_path, resumed):
    """A resume into different data is a new experiment wearing an old identity."""
    base = tmp_path / "changed"
    other = _build_dataset(base)
    (other / "labels" / "train" / "train0.txt").write_text(
        "0 0.5000 0.5000 0.1000 0.1000\n", encoding="utf-8"
    )
    from new_training.data.metadata import build_sample_index

    assert build_sample_index(other).signature() != build_sample_index(
        resumed["dataset"]
    ).signature(), "the fixture failed to produce a different dataset"

    config = _config(base, other, epochs=2, tag="run")
    sidecar = resumed["run_dir"] / "checkpoints" / "resume_state.pt"
    with pytest.raises(Exception) as excinfo:
        _run(config, other, resume=sidecar)
    message = str(excinfo.value).lower()
    assert "dataset" in message or "signature" in message, (
        f"a changed dataset must be refused by name, got: {excinfo.value}"
    )


def test_resume_records_a_real_arch_hash(resumed):
    """An empty ``arch_hash`` silently disables the architecture resume check."""
    from new_training.engine.resume import read_resume_state

    payload = read_resume_state(resumed["run_dir"] / "checkpoints" / "resume_state.pt")
    arch = payload["meta"].get("arch_hash")
    assert arch, (
        "the resume sidecar recorded no arch_hash, so a resume into a different "
        "architecture would be accepted"
    )
    assert len(str(arch)) == 64


def test_resume_refuses_a_missing_sidecar(tmp_path, resumed):
    config = _config(resumed["base"], resumed["dataset"], epochs=2, tag="run")
    missing = tmp_path / "nope.pt"
    with pytest.raises(Exception) as excinfo:
        _run(config, resumed["dataset"], resume=missing)
    assert "nope.pt" in str(excinfo.value) or "does not exist" in str(excinfo.value)


UNSAFE_TRAINER_CHANGES = [
    pytest.param({"imgsz": 320}, "imgsz", id="imgsz"),
    pytest.param({"batch": 8}, "batch", id="batch"),
    pytest.param({"lr0": 0.5}, "lr0", id="lr0"),
    pytest.param({"lrf": 0.5}, "lrf", id="lrf"),
    pytest.param({"seed": 999}, "seed", id="seed"),
    pytest.param({"freeze": 10}, "freeze", id="freeze"),
    pytest.param({"label_space": "coco80"}, "label_space", id="label_space"),
]


@pytest.mark.parametrize(("change", "knob"), UNSAFE_TRAINER_CHANGES)
def test_resume_refuses_an_unsafe_training_knob(resumed, change, knob):
    """Every unsafe knob must be refused *through the trainer's own call shape*.

    The unit tests elsewhere prove ``validate_resume`` refuses when it is handed
    per-knob values. That is not the property that matters here: the trainer used
    to hand it only ``{"epochs": ...}``, and ``validate_resume`` compares exactly
    the knobs it is given — so ``imgsz``, ``batch``, ``lr0``, ``seed`` and even a
    ``label_space: coco80 -> subset`` change (which rebuilds the head and trains
    *unmasked*) were all accepted on resume (EXP-021).

    These tests go through ``train_run`` so the wiring is what is exercised. The
    assertion names the knob because a refusal for an unrelated reason would
    otherwise satisfy a bare ``pytest.raises``.
    """
    base = resumed["base"]
    config = _config(
        base, resumed["dataset"], epochs=2, tag="run", overrides=change
    )
    sidecar = resumed["run_dir"] / "checkpoints" / "resume_state.pt"
    with pytest.raises(Exception) as excinfo:
        _run(config, resumed["dataset"], resume=sidecar)
    message = str(excinfo.value)
    if knob in message and "changed" in message.lower():
        return
    assert knob == "label_space" and "class space" in message, (
        f"the resume was refused but not for {knob!r}, so this proves nothing "
        f"about that knob: {message}"
    )


def test_the_label_space_refusal_is_specific_to_the_head_not_the_resume():
    """`coco80 -> subset` is refused, but by a different guard than resume.

    That distinction matters for the next agent: the resume machinery does *not*
    protect a label-space change, and the reason this parametrised case still
    passes is that head reconstruction refuses first — with a message about class
    counts, not about a changed knob. Relying on the resume check alone would mean
    that any future change letting the head rebuild succeed (a checkpoint whose
    head already matches) would resume into a run with a different, unmasked
    objective.
    """
    from new_training.engine.resume import meta_from_config, validate_resume

    import copy
    import tempfile

    scratch = Path(tempfile.mkdtemp())
    dataset = _build_dataset(scratch)
    base = _config(scratch, dataset, epochs=1, tag="probe")
    recorded = meta_from_config(base, dataset_signature="s", arch_hash="a")
    assert base.label_space == "subset", (
        f"the fixture must start from subset, otherwise the change is a no-op: {base.label_space}"
    )
    current = copy.deepcopy(base)
    current.label_space = "coco80"
    behaviour = dict(
        meta_from_config(current, dataset_signature="s", arch_hash="a")["behaviour"]
    )
    with pytest.raises(Exception) as excinfo:
        validate_resume(
            {"meta": recorded, "state": {}},
            current_config_hash=current.config_hash(),
            current_dataset_signature="s",
            current_arch_hash="a",
            safe_overrides=behaviour,
        )
    assert "label_space" in str(excinfo.value), (
        "resume must refuse a label_space change on its own terms, not rely on a "
        f"downstream head-rebuild guard: {excinfo.value}"
    )


def test_resume_accepts_an_unchanged_config(resumed):
    """The refusals above must come from the knobs, not from resume being broken.

    Without this, a pipeline that refused every resume would pass all seven
    parametrised cases while never resuming anything.
    """
    config = _config(resumed["base"], resumed["dataset"], epochs=2, tag="run")
    sidecar = resumed["run_dir"] / "checkpoints" / "resume_state.pt"
    result = _run(config, resumed["dataset"], resume=sidecar)
    assert Path(result.weights_path).is_file()


def _truncate_to_epoch(run_dir: Path, epoch: int) -> None:
    """Simulate an interruption: keep results up to ``epoch`` and roll the sidecar back."""
    import torch

    rows = list(
        csv.DictReader((run_dir / "results.csv").read_text(encoding="utf-8").splitlines())
    )
    kept = [row for row in rows if int(row["epoch"]) <= epoch]
    header = (run_dir / "results.csv").read_text(encoding="utf-8").splitlines()[0]
    (run_dir / "results.csv").write_text(
        header
        + "\n"
        + "\n".join(",".join(row[key] for key in header.split(",")) for row in kept)
        + "\n",
        encoding="utf-8",
    )
    sidecar = run_dir / "checkpoints" / "resume_state.pt"
    payload = torch.load(sidecar, map_location="cpu", weights_only=False)
    payload["state"]["epoch"] = epoch + 1
    torch.save(payload, sidecar)


def _lrs(run_dir: Path) -> dict[int, float]:
    rows = list(
        csv.DictReader((run_dir / "results.csv").read_text(encoding="utf-8").splitlines())
    )
    return {int(row["epoch"]): float(row["lr/pg0"]) for row in rows}


def _schedule_events(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "logs" / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and "resume_schedule" in line
    ]


def test_continuing_a_run_keeps_the_original_lr_curve(tmp_path):
    """The case `epochs`-is-safe actually describes: finishing an interrupted run.

    The classification read "the scheduler has already been stepped to the current
    epoch, so the remaining schedule is unaffected". It was false as implemented —
    the schedule was rebuilt from the current `epochs`, so resuming a run that was
    cut short rescaled the curve it was launched with. Measured for 50 -> 100 at
    epoch 40: `0.002037` vs `0.006184`, a factor of `3.04` (EXP-026).

    Interrupt an 8-epoch run after epoch 2, resume it with a *larger* budget, and
    require the epochs that were already planned to keep their original LR.
    """
    from new_training.engine.resume import read_resume_state

    base = tmp_path / "continue"
    dataset = _build_dataset(base)
    first = _config(base, dataset, epochs=8, tag="run")
    _run(first, dataset)
    run_dir = Path(first.run_dir)
    original = _lrs(run_dir)
    _truncate_to_epoch(run_dir, 2)

    recorded = read_resume_state(run_dir / "checkpoints" / "resume_state.pt")["meta"]
    assert recorded["behaviour"]["epochs"] == 8, (
        f"the sidecar did not record the original budget: {recorded['behaviour']}"
    )

    resumed = _config(base, dataset, epochs=12, tag="run")
    _run(resumed, dataset, resume=run_dir / "checkpoints" / "resume_state.pt")
    after = _lrs(run_dir)

    for epoch in range(3, 8):
        assert after[epoch] == pytest.approx(original[epoch], rel=1e-6), (
            f"finishing the original budget at epoch {epoch} used lr={after[epoch]!r} "
            f"but the original curve had {original[epoch]!r}; a resume must not "
            "rewrite epochs the operator already planned"
        )
    event = _schedule_events(run_dir)[-1]
    assert event["schedule_epochs"] == 8, (
        f"the schedule span was not kept for a continuation: {event}"
    )
    assert event["completed"] is False, f"a continuation was classified as completed: {event}"

    tail = [after[epoch] for epoch in range(8, 12)]
    assert tail, "the requested budget was not honoured past the original one"
    assert max(tail) == pytest.approx(1e-05, rel=0.5), (
        "epochs past the original plan have no curve left to follow and must sit at "
        f"lrf, but they used {tail}; the run should also warn about this"
    )
    warnings = (run_dir / "logs" / "training.log").read_text(encoding="utf-8")
    assert "Start a new run if you want a fresh cycle" in warnings, (
        "the lrf tail was not warned about, so an operator extending a run would "
        "silently pay for epochs that barely move"
    )


def test_extending_a_completed_run_does_not_pin_the_lr_at_lrf(tmp_path):
    """A finished run has no curve left, so extending it must build a new one.

    Once a decay has reached `lrf` there is nothing left to continue: keeping the
    recorded span makes every added epoch train at `lrf`, which costs full time and
    moves almost nothing (observed before this test existed: epochs 2 and 3 both at
    `1e-05`). The span is therefore rescaled to the requested budget, and the
    discontinuity is recorded and warned about rather than hidden.
    """
    base = tmp_path / "extend"
    dataset = _build_dataset(base)
    first = _config(base, dataset, epochs=4, tag="run")
    _run(first, dataset)
    run_dir = Path(first.run_dir)
    before = _lrs(run_dir)
    assert before[3] == pytest.approx(1e-05, rel=0.5), (
        f"the fixture did not reach lrf by the end of its budget: {before}"
    )

    resumed = _config(base, dataset, epochs=12, tag="run")
    _run(resumed, dataset, resume=run_dir / "checkpoints" / "resume_state.pt")
    after = _lrs(run_dir)

    added = [after[epoch] for epoch in range(4, 12)]
    assert max(added) > 1e-4, (
        "every added epoch trained at lrf, so the extension cost full time and moved "
        f"almost nothing: added LRs were {added}"
    )
    assert added[-1] < added[0], f"the added tail did not decay: {added}"
    event = _schedule_events(run_dir)[-1]
    assert event["completed"] is True, f"an extension was not classified as such: {event}"
    assert event["recorded_epochs"] == 4 and event["schedule_epochs"] == 12, (
        f"the extension did not record both spans: {event}"
    )
    assert event["lr_before"] == pytest.approx(1e-05, rel=0.5), (
        "the event should report what freezing the recorded span would have cost; "
        f"it reported lr_before={event['lr_before']!r}, but the recorded 4-epoch "
        "curve is already at lrf"
    )
    assert event["lr_after"] > event["lr_before"] * 1.5, (
        "the fixture is vacuous: extending a completed run should raise the LR at "
        f"the resumed epoch, but it went {event['lr_before']} -> {event['lr_after']}"
    )


def test_a_continuation_keeps_the_recorded_warmup(tmp_path):
    """Warmup is clamped from `epochs`, so a longer budget must not rebuild it.

    `warmup_epochs` is clamped to `(epochs - 1) / 2` so a short run still has a
    decay phase (D-024). That makes the *effective* warmup a function of the
    budget: the default `3.0` is `1.5` for a 4-epoch run and `3.0` for a 10-epoch
    one. Rebuilding a continuation's schedule from the current config therefore
    moved warmup from `1.5` to `4.5` and rewrote the learning rate of epochs the
    original run had already planned — measured through the CLI as `0.001` where
    the recorded curve had `0.00067` then `1e-05`.

    This is D-030 a second time: the record carried the *configured* warmup while
    the run used the *clamped* one. Both are now recorded — the requested value as
    the knob resume compares, the effective value under `meta.derived` for the
    trainer to rebuild the curve with.
    """
    from new_training.engine.resume import read_resume_state

    base = tmp_path / "warmup"
    dataset = _build_dataset(base)
    first = _config(base, dataset, epochs=4, tag="run")
    _run(first, dataset)
    run_dir = Path(first.run_dir)
    original = _lrs(run_dir)

    meta = read_resume_state(run_dir / "checkpoints" / "resume_state.pt")["meta"]
    assert meta["derived"]["warmup_epochs_effective"] == pytest.approx(1.5), (
        "the sidecar did not record the clamped warmup the run actually used: "
        f"{meta['derived']}"
    )
    assert meta["behaviour"]["warmup_epochs"] == pytest.approx(3.0), (
        "the sidecar should record the requested warmup as the compared knob: "
        f"{meta['behaviour']['warmup_epochs']}"
    )

    _truncate_to_epoch(run_dir, 1)
    resumed = _config(base, dataset, epochs=10, tag="run")
    _run(resumed, dataset, resume=run_dir / "checkpoints" / "resume_state.pt")
    after = _lrs(run_dir)

    for epoch in (2, 3):
        assert after[epoch] == pytest.approx(original[epoch], rel=1e-6), (
            f"epoch {epoch} of the original plan used lr={after[epoch]!r} after the "
            f"resume, but the run was launched with {original[epoch]!r}. A longer "
            "budget re-clamps warmup, which must not reach the epochs that were "
            "already planned"
        )


def test_a_longer_budget_does_not_count_as_a_warmup_change(tmp_path):
    """The compared knob is the requested warmup, which an extension does not alter.

    Recording the clamped value as the knob made every extension look like an
    operator change — a 4-epoch run clamps `3.0` to `1.5`, a 10-epoch run clamps it
    to `3.0` — so resume refused with "warmup_epochs changed" for a config nobody
    had touched. The knob is what the operator sets; the clamp is derived from it.
    """
    base = tmp_path / "knob"
    dataset = _build_dataset(base)
    first = _config(base, dataset, epochs=4, tag="run")
    _run(first, dataset)
    run_dir = Path(first.run_dir)

    resumed = _config(base, dataset, epochs=10, tag="run")
    outcome = _run(resumed, dataset, resume=run_dir / "checkpoints" / "resume_state.pt")
    assert outcome is not None, "resume refused a pure budget extension"
    assert not any(
        "warmup_epochs changed" in json.dumps(event)
        for event in _schedule_events(run_dir)
    ), "a budget extension was reported as a warmup change"
