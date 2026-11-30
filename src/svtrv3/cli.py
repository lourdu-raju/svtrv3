"""Command-line workflows backed by the same services as the Python API."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .artifacts import json_value


def _training_overrides(args: argparse.Namespace) -> dict:
    keys = ("epochs", "batch", "lr", "workers", "device", "init_ckpt", "backbone_ckpt")
    values = {key: getattr(args, key, None) for key in keys}
    for key in ("finetune", "resume", "allow_busy_gpu", "trusted_legacy"):
        if getattr(args, key, False):
            values[key] = True
    if getattr(args, "no_compile", False):
        values["compile"] = False
    return {key: value for key, value in values.items() if value is not None}


def cmd_train(args: argparse.Namespace) -> int:
    from .api import SVTR

    best = SVTR().train(
        args.data, args.config, args.project, args.name, **_training_overrides(args)
    )
    print(f"best: {best}")
    return 0


def cmd_finetune(args: argparse.Namespace) -> int:
    from .api import SVTR

    if args.resume or args.init_ckpt or args.backbone_ckpt:
        raise ValueError("finetune uses --ckpt; use the resume command to continue an existing run")
    overrides = _training_overrides(args)
    overrides.pop("finetune", None)
    best = SVTR(args.ckpt, trusted_legacy=args.trusted_legacy).finetune(
        args.data, args.config, args.project, args.name, **overrides
    )
    print(f"best: {best}")
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    from .api import SVTR

    overrides = {
        key: getattr(args, key)
        for key in ("epochs", "workers", "device")
        if getattr(args, key) is not None
    }
    overrides.update(trusted_legacy=args.trusted_legacy, resume_reset_patience=args.reset_patience)
    best = SVTR().resume(args.run, data=args.data, **overrides)
    print(f"best: {best}")
    return 0


def cmd_val(args: argparse.Namespace) -> int:
    from .api import SVTR

    metrics = SVTR(args.ckpt, trusted_legacy=args.trusted_legacy).val(
        args.data, split=args.split, batch=args.batch, workers=args.workers, device=args.device
    )
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .api import SVTR
    from .artifacts import atomic_path

    started, count = time.perf_counter(), 0
    root = Path(args.src).expanduser()
    with (
        SVTR(args.ckpt, trusted_legacy=args.trusted_legacy) as model,
        atomic_path(args.out) as temporary,
    ):
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if args.format == "csv":
                writer.writerow(["filename", "pred", "conf", "bin", "agreement"])
            for result in model.stream(
                args.src,
                device=args.device,
                views=args.views,
                amp=not args.fp32,
                batch=args.batch,
                canvases=args.canvases,
                expected_sha256=args.expected_sha256,
                repair_margin=getattr(args, "repair_margin", None),
            ):
                if args.format == "jsonl":
                    handle.write(json.dumps(result, allow_nan=False) + "\n")
                else:
                    path = Path(result["path"])
                    filename = path.name if root.is_file() else str(path.relative_to(root))
                    writer.writerow(
                        [
                            filename,
                            result["text"],
                            f"{result['confidence']:.6f}",
                            result["bin"],
                            f"{result['agreement']:.3f}",
                        ]
                    )
                count += 1
    elapsed = max(time.perf_counter() - started, 1e-9)
    print(f"{count} crops in {elapsed:.1f}s ({count / elapsed:.1f}/s) -> {args.out}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from .api import SVTR

    format_name = getattr(args, "export_format", "checkpoint")
    output = args.out_dir if format_name == "onnx" and hasattr(args, "out_dir") else args.out
    options = {}
    if format_name == "onnx":
        options = {
            "opset": args.opset,
            "tol": args.tol,
            "device": args.device,
            "parity_dir": args.parity_dir,
            "parity_n": args.parity_n,
        }
    result = SVTR(args.ckpt, trusted_legacy=args.trusted_legacy).export(
        output, format=format_name, **options
    )
    print(json.dumps(json_value(result), indent=2, default=str, allow_nan=False))
    return 0


# Compatibility entry points for existing callers.
cmd_export_ckpt = cmd_export
cmd_export_onnx = cmd_export


def cmd_info(args: argparse.Namespace) -> int:
    import torch

    from .engine.checkpoints import load_checkpoint
    from .model import SVTRv3Config, SVTRv3Net

    if args.ckpt:
        net, checkpoint = load_checkpoint(
            args.ckpt, torch.device("cpu"), trusted_legacy=args.trusted_legacy
        )
    else:
        net, checkpoint = SVTRv3Net(SVTRv3Config(), train_heads=False), {}
    info = {
        "version": __version__,
        "checkpoint": args.ckpt,
        "epoch": checkpoint.get("epoch"),
        "metrics": checkpoint.get("metrics"),
        "inference_params": sum(p.numel() for p in net.parameters()),
        "gate_mix": net.gate_mix,
        "model_config": net.config.to_dict(),
    }
    print(json.dumps(json_value(info), indent=2, default=str, allow_nan=False))
    return 0


def _training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="Dataset with images/ and labels.txt")
    parser.add_argument("--config", help="YAML recipe")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="exp")
    for key, typ in (("epochs", int), ("batch", int), ("lr", float), ("workers", int)):
        parser.add_argument(f"--{key}", type=typ)
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--init-ckpt")
    parser.add_argument("--backbone-ckpt")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Compatibility alias; prefer the resume command"
    )
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--no-compile", action="store_true")


def _onnx_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--parity-dir", help="Real crops covering every canvas bin")
    parser.add_argument("--parity-n", type=int, default=64)
    parser.add_argument("--device", default="cpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svtrv3", description="Lamp reconstruction: train, fine-tune, resume, predict, export"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    train = sub.add_parser("train", help="Train lamp and clean-ink reconstruction")
    _training_arguments(train)
    train.set_defaults(fn=cmd_train)
    finetune = sub.add_parser("finetune", help="Start a new run from a checkpoint")
    _training_arguments(finetune)
    finetune.add_argument("--ckpt", required=True)
    finetune.set_defaults(fn=cmd_finetune, finetune=True)
    resume = sub.add_parser("resume", help="Restore last.pth and the saved recipe")
    resume.add_argument("--run", required=True, help="Existing run directory")
    resume.add_argument(
        "--data", help="Dataset path override; persisted split membership must match"
    )
    resume.add_argument("--epochs", type=int, help="Target total epochs, not additional epochs")
    resume.add_argument("--workers", type=int)
    resume.add_argument("--device")
    resume.add_argument("--reset-patience", action="store_true")
    resume.set_defaults(fn=cmd_resume)
    val = sub.add_parser("val", help="Evaluate a checkpoint")
    val.add_argument("--ckpt", required=True)
    val.add_argument("--data", required=True)
    val.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    val.add_argument("--batch", type=int, default=32)
    val.add_argument("--workers", type=int, default=4)
    val.add_argument("--device")
    val.set_defaults(fn=cmd_val)
    predict = sub.add_parser("predict", help="Read image crops")
    predict.add_argument("--ckpt", required=True)
    predict.add_argument("--src", required=True)
    predict.add_argument("--out", required=True)
    predict.add_argument(
        "--format",
        choices=["csv", "jsonl"],
        default="jsonl",
        help="JSONL preserves lamp probabilities and repair diagnostics (default)",
    )
    predict.add_argument("--views", choices=["cpu", "gpu"], default="gpu")
    predict.add_argument("--canvases", type=int, default=1)
    predict.add_argument("--batch", type=int, default=32)
    predict.add_argument("--device")
    predict.add_argument("--fp32", action="store_true")
    predict.add_argument("--expected-sha256", help="Verify checkpoint bytes before loading")
    predict.add_argument(
        "--repair-margin",
        type=float,
        help="Minimum independent lamp margin for digit repair; 0 restores legacy fusion",
    )
    predict.set_defaults(fn=cmd_predict)
    export = sub.add_parser("export", help="Publish an inference checkpoint or ONNX bundle")
    export.add_argument("--ckpt", required=True)
    export.add_argument("--out", required=True)
    export.add_argument(
        "--format", dest="export_format", choices=["checkpoint", "onnx"], default="checkpoint"
    )
    _onnx_arguments(export)
    export.set_defaults(fn=cmd_export)
    checkpoint_export = sub.add_parser(
        "export-ckpt", help="Compatibility alias for checkpoint export"
    )
    checkpoint_export.add_argument("--ckpt", required=True)
    checkpoint_export.add_argument("--out", required=True)
    checkpoint_export.set_defaults(fn=cmd_export, export_format="checkpoint")
    onnx_export = sub.add_parser("export-onnx", help="Compatibility alias for ONNX export")
    onnx_export.add_argument("--ckpt", required=True)
    onnx_export.add_argument("--out-dir", required=True)
    _onnx_arguments(onnx_export)
    onnx_export.set_defaults(fn=cmd_export, export_format="onnx")
    info = sub.add_parser("info", help="Inspect model/checkpoint metadata as JSON")
    info.add_argument("--ckpt")
    info.set_defaults(fn=cmd_info)
    for command in (
        train,
        finetune,
        resume,
        val,
        predict,
        export,
        checkpoint_export,
        onnx_export,
        info,
    ):
        command.add_argument(
            "--trusted-legacy",
            action="store_true",
            help="Allow unrestricted pickle for a verified legacy checkpoint; may execute code",
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.fn(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
