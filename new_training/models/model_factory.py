"""Student model construction from a candidate name, a YAML file or a checkpoint.

Three Ultralytics behaviours in this build (8.4.220) drive the implementation and
were each verified with a probe before being relied on:

1. ``get_cfg`` has two positional forms and they are *not* equivalent. The first
   positional argument is the **whole** configuration, so ``get_cfg({"imgsz": 160})``
   replaces the default namespace instead of extending it and yields a namespace
   with no ``box``/``cls``/``dfl`` gains. ``v8DetectionLoss`` then raises
   ``AttributeError: no attribute 'box'`` on its first call. Only
   ``get_cfg(overrides={...})`` merges into the defaults, which is what
   :func:`cfg_namespace` uses.
2. A model loaded from ``*.pt`` arrives with ``requires_grad=False`` on every
   parameter (``load_checkpoint`` ends with ``.eval()`` and the checkpoint dict
   carries no grad flags). A student therefore has to be explicitly unfrozen;
   a teacher keeps the flag off.
3. Rebuilding the detection head for a different ``nc`` copies 319 of 355 state
   entries of ``yolov8n`` unchanged (backbone plus the entire box branch
   ``cv2``, including the DFL projection) and re-initialises exactly the 36
   class-branch (``cv3``) entries. That asymmetry is what makes
   ``allow_head_rebuild=True`` dangerous: the new model keeps its localisation
   ability and loses every bit of learned class evidence.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from frigate_learn.logutil import warning

from ..compat import require_ml
from .student import Student

WEIGHT_SUFFIXES = frozenset({".pt", ".pth", ".yaml", ".yml"})


class HeadSpaceError(ValueError):
    """The checkpoint's class space cannot be used for this dataset."""


class ModelBuildError(RuntimeError):
    """The requested model source could not be turned into a usable student."""


def resolve_source(weights: str) -> tuple[str, str]:
    """Map a candidate name or path to ``(kind, source)``.

    ``kind`` is ``"weights"`` or ``"yaml"``. A path that exists on disk is used
    verbatim and never downloaded. A bare candidate name such as ``yolov8n`` is
    expanded to ``yolov8n.pt``, which makes Ultralytics fetch the official
    checkpoint on first use — the same behaviour the legacy trainer has.
    """
    text = str(weights).strip()
    if not text:
        raise ModelBuildError("model source is empty")
    path = Path(text)
    if path.exists():
        suffix = path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            return "yaml", str(path)
        if suffix in {".pt", ".pth"}:
            return "weights", str(path)
        raise ModelBuildError(
            f"{text!r} exists but is not a supported model source "
            f"(expected .pt, .pth or .yaml)"
        )
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        return "yaml", text
    if suffix in {".pt", ".pth"}:
        return "weights", text
    return "weights", f"{text}.pt"


def cfg_namespace(
    model: Any, overrides: Mapping[str, Any] | None = None, *, imgsz: int | None = None
) -> Any:
    """Build the configuration namespace ``v8DetectionLoss`` requires.

    Checkpoints carry ``model.args`` as a plain dict holding only the handful of
    training arguments that were recorded (``data``, ``imgsz``, ``model``,
    ``single_cls``, ``task`` for an official checkpoint), so it is merged *over*
    the full default configuration rather than used as one. Keys that are not
    part of the configuration are dropped with a warning instead of raising,
    because callers legitimately pass pipeline-only keys through the same dict.
    """
    from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg

    base = getattr(model, "args", None)
    if base is None:
        recorded: dict[str, Any] = {}
    elif isinstance(base, Mapping):
        recorded = dict(base)
    else:
        recorded = dict(vars(base))

    merged = {key: value for key, value in recorded.items() if key in DEFAULT_CFG_DICT}
    requested = dict(overrides or {})
    dropped = sorted(key for key in requested if key not in DEFAULT_CFG_DICT)
    if dropped:
        warning("ignoring model config overrides not in ultralytics defaults", keys=dropped)
    merged.update(
        {key: value for key, value in requested.items() if key in DEFAULT_CFG_DICT}
    )
    if imgsz is not None:
        merged["imgsz"] = int(imgsz)
    namespace = get_cfg(overrides=merged)
    missing = [key for key in ("box", "cls", "dfl") if not hasattr(namespace, key)]
    if missing:
        raise ModelBuildError(
            "the ultralytics configuration namespace is missing loss gains "
            f"{missing}; the installed default.yaml does not match the verified "
            "8.4.220 layout"
        )
    return namespace


def model_nc(model: Any) -> int:
    """Number of classes of a DetectionModel, whichever attribute carries it.

    A model built from a YAML file has no ``nc`` attribute at all; only a model
    round-tripped through a checkpoint does. The head always has one.
    """
    direct = getattr(model, "nc", None)
    if isinstance(direct, int):
        return direct
    return int(model.model[-1].nc)


def model_names(model: Any) -> dict[int, str]:
    names = getattr(model, "names", None)
    if isinstance(names, Mapping) and names:
        return {int(key): str(value) for key, value in names.items()}
    head = model.model[-1]
    return {index: str(index) for index in range(int(head.nc))}


def transfer_state(source: Any, target: Any) -> tuple[list[str], list[str]]:
    """Copy every state entry whose name *and* shape match, return both key lists.

    Shape matching rather than a head index is what makes this robust across
    architectures: the box branch (``cv2``) of a v8 head depends only on
    ``reg_max`` and is therefore identical for any ``nc``, while the class branch
    (``cv3``) depends on ``nc`` and is skipped.
    """
    source_state = source.state_dict()
    target_state = target.state_dict()
    transferable = {
        name: value
        for name, value in source_state.items()
        if name in target_state and target_state[name].shape == value.shape
    }
    result = target.load_state_dict(transferable, strict=False)
    if result.unexpected_keys:
        raise ModelBuildError(
            f"unexpected keys while transferring weights: {result.unexpected_keys[:5]}"
        )
    copied = sorted(transferable)
    reinitialised = sorted(result.missing_keys)
    return copied, reinitialised


def rebuild_head(
    source: Any, *, nc: int, names: Mapping[int, str]
) -> tuple[Any, list[str]]:
    """Rebuild ``source`` with a fresh detection head sized for ``nc``.

    Returns the new model and the list of re-initialised state keys. Everything
    the new head needs to learn from scratch is in that list, and the caller must
    surface it: those weights are randomly initialised, so a fine-tune starting
    here begins with a random classifier even though the backbone and the box
    regression branch are warm.
    """
    from ultralytics.nn.tasks import DetectionModel

    yaml_cfg = getattr(source, "yaml", None)
    if not isinstance(yaml_cfg, Mapping):
        raise ModelBuildError(
            "the checkpoint does not carry a model YAML, so its head cannot be "
            "rebuilt; use a checkpoint whose nc already matches the dataset"
        )
    config = dict(yaml_cfg)
    config["nc"] = int(nc)
    rebuilt = DetectionModel(config, ch=int(config.get("ch", 3)), nc=int(nc), verbose=False)
    copied, reinitialised = transfer_state(source, rebuilt)
    rebuilt.nc = int(nc)
    rebuilt.names = {int(key): str(value) for key, value in names.items()}
    rebuilt.yaml["nc"] = int(nc)
    warning(
        "rebuilt detection head for a different class space",
        nc=nc,
        copied_state_entries=len(copied),
        reinitialised_state_entries=len(reinitialised),
    )
    return rebuilt, reinitialised


def arch_hash(model: Any) -> str:
    """Stable digest of parameter names and shapes.

    Used for resume validation: two models with the same digest accept each
    other's ``state_dict`` for every parameter, which is the only property the
    loader needs. Values are deliberately excluded so a legitimate weight update
    does not invalidate a resume.
    """
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[0]):
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(tuple(int(dim) for dim in parameter.shape)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_student(
    weights: str,
    *,
    nc: int,
    names: Mapping[int, str],
    imgsz: int,
    overrides: Mapping[str, Any] | None = None,
    allow_head_rebuild: bool = False,
    unfreeze: bool = True,
) -> tuple[Any, Student]:
    """Build a trainable student, returning ``(model_module, student_wrapper)``.

    The first element is the ``DetectionModel`` itself (an ``nn.Module``) and the
    second is the thin :class:`~new_training.models.student.Student` wrapper that
    adds raw-head-output forwarding. Both refer to the same object.

    Class space handling is safe by default. A checkpoint whose ``nc`` already
    matches the dataset is used as-is. A mismatch raises :class:`HeadSpaceError`
    unless ``allow_head_rebuild=True``, because the rebuild re-initialises the
    whole class branch: the resulting model keeps the backbone and the box
    regression branch but has no learned class evidence whatsoever, so a
    fine-tune from it is a random-classifier warm start. That is acceptable when
    the dataset genuinely has a different label space, and wrong when the
    mismatch is a configuration accident — hence the explicit opt-in.
    """
    if int(nc) <= 0:
        raise ModelBuildError(f"nc must be positive, got {nc!r}")
    if int(imgsz) <= 0:
        raise ModelBuildError(f"imgsz must be positive, got {imgsz!r}")
    expected_names = {int(key) for key in names}
    if expected_names != set(range(int(nc))):
        raise ModelBuildError(
            f"names keys {sorted(expected_names)} are not the class indices "
            f"0..{int(nc) - 1}"
        )

    require_ml()
    from ultralytics import YOLO

    kind, source = resolve_source(weights)
    try:
        handle = YOLO(source)
    except Exception as exc:  # pragma: no cover - depends on download availability
        raise ModelBuildError(
            f"could not load model source {source!r} ({kind}): {exc}"
        ) from exc

    model = handle.model
    found_nc = model_nc(model)
    if kind == "yaml":
        if found_nc != int(nc):
            model, _ = rebuild_head(model, nc=int(nc), names=names)
        else:
            model.nc = int(nc)
            model.names = {int(key): str(value) for key, value in names.items()}
    elif found_nc != int(nc):
        if not allow_head_rebuild:
            raise HeadSpaceError(
                f"checkpoint class space nc={found_nc} does not match the dataset "
                f"nc={int(nc)}. Use a checkpoint whose head already has "
                f"{int(nc)} classes, or pass allow_head_rebuild=True to "
                f"re-initialise the detection head's class branch "
                f"(the backbone and the box branch are kept; every class-branch "
                f"weight becomes random, which discards all learned class "
                f"evidence and makes any distillation from a teacher with a "
                f"different label space invalid)."
            )
        model, _ = rebuild_head(model, nc=int(nc), names=names)
    else:
        model.nc = int(nc)
        model.names = {int(key): str(value) for key, value in names.items()}

    model.args = cfg_namespace(model, overrides, imgsz=int(imgsz))
    model = model.float()

    if unfreeze:
        for parameter in model.parameters():
            parameter.requires_grad_(True)

    student = Student(
        model,
        nc=int(nc),
        names={int(key): str(value) for key, value in names.items()},
    )
    student.set_train_mode()
    return model, student


__all__ = [
    "HeadSpaceError",
    "ModelBuildError",
    "arch_hash",
    "build_student",
    "cfg_namespace",
    "model_names",
    "model_nc",
    "rebuild_head",
    "resolve_source",
    "transfer_state",
]
