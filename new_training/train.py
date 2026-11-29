"""Independent training entrypoint.

Interface-compatible with ``frigate-learn train MODEL DATASET_VERSION`` but with
its own training lifecycle. Invoked either directly::

    python -m new_training.train yolov8n v001 --config config.yaml --real

or through the CLI bridge::

    frigate-learn train-v2 yolov8n v001 --real

Every flag mirrors the legacy command; the new knobs live in the
``new_training:`` config block, so an existing ``config.yaml`` keeps working
untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from . import compat


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="new_training.train",
        description=(
            "Train MODEL on DATASET_VERSION with the independent pipeline "
            "(native detection loss + knowledge distillation + L2-SP)."
        ),
    )
    parser.add_argument("model", help="candidate name (yolov8n) or a *.pt path")
    parser.add_argument("dataset_version", help="dataset version under data/datasets/")
    parser.add_argument("--config", default=None, help="YAML config (default: config.yaml)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="auto (default), mps, cuda, cuda:0, cpu",
    )
    parser.add_argument(
        "--mps",
        action="store_true",
        help="Train on Apple Metal (MPS); warns and falls back if unavailable.",
    )
    parser.add_argument("--freeze", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=True,
        help="Dry-run (default).",
    )
    parser.add_argument(
        "--real",
        dest="dry_run",
        action="store_false",
        help="Actually train (needs ultralytics).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        metavar="RUN_DIR",
        help="Resume from a run directory's checkpoints/resume_state.pt",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Run name suffix (legacy: nightly). Default is the dataset version.",
    )
    parser.add_argument(
        "--allow-untested-ultralytics",
        action="store_true",
        help="Proceed on an in-range but untested ultralytics version.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip training; validate --resume/--weights and write a report.",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Weights for --validate-only (default: the run's best.pt).",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="After training, run the original-vs-student evaluation report.",
    )
    parser.add_argument(
        "--holdout-cameras",
        default=None,
        help="Comma-separated cameras to hold out for generalization evaluation.",
    )
    parser.add_argument(
        "--low-resource",
        action="store_true",
        help="Limit torch threads and dataloader workers to keep the machine responsive.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _parse_cameras(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from frigate_learn.config import load_config
    from frigate_learn.logutil import configure_logging, error

    configure_logging(verbose=args.verbose)

    if args.mps and args.device:
        print(
            "--mps and --device are mutually exclusive; use one or the other",
            file=sys.stderr,
        )
        return 2
    device = "mps" if args.mps else args.device

    try:
        app = load_config(args.config)
    except Exception as exc:  # config errors are user errors, not crashes
        error("config load failed", reason=str(exc))
        return 2

    if args.low_resource:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    if not args.dry_run or args.validate_only or args.evaluate:
        try:
            compat.check_versions(allow_untested=args.allow_untested_ultralytics)
            compat.probe_apis()
        except compat.CompatError as exc:
            error("incompatible library stack", reason=str(exc))
            return 2

    from . import pipeline

    holdout = _parse_cameras(args.holdout_cameras) or list(
        app.training.__dict__.get("holdout_cameras", []) or []
    )

    try:
        result = pipeline.run(
            app,
            config_path=args.config,
            model=args.model,
            dataset_version=args.dataset_version,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            freeze=args.freeze,
            dry_run=args.dry_run,
            tag=args.tag,
            resume=Path(args.resume) if args.resume else None,
            validate_only=args.validate_only,
            weights=args.weights,
            evaluate=args.evaluate,
            holdout_cameras=holdout,
        )
    except Exception as exc:
        error("training failed", reason=f"{type(exc).__name__}: {exc}")
        if args.verbose:
            raise
        return 1

    print(f"model={result.model_name} version={result.dataset_version}")
    print(f"out={result.output_dir}")
    if result.weights_path:
        print(f"weights={result.weights_path}")
    else:
        print("dry-run (no weights; install '.[ml]' to train)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
