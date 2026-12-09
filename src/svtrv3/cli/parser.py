"""Argument parser: one sub-command per workflow, shared options spelled once."""

from __future__ import annotations

import argparse

from .. import __author__, __version__
from ..config import MODEL_NAMES
from ..engine.progress import MODES
from . import commands, manage

EXAMPLES = """\
examples:
  svtrv3 check --data DATA                         verify the machine and the dataset
  svtrv3 models                                    list the six model sizes
  svtrv3 train --data DATA --model small           train from scratch
  svtrv3 train --data DATA --dry-run               check the plan without training
  svtrv3 finetune --ckpt best.pth --data DATA      adapt trained weights
  svtrv3 resume --run latest                       continue the most recent run
  svtrv3 runs                                      list runs and their best results
  svtrv3 status --run exp --watch 60               follow a run while it trains
  svtrv3 test --run exp                            score a run's best.pth on its test split
  svtrv3 val --ckpt best.pth --data DATA           measure accuracy
  svtrv3 predict --ckpt best.pth --src CROPS --out readings.jsonl
  svtrv3 export --ckpt best.pth --out model.pth    strip training-only weights
  svtrv3 benchmark --model base --device cpu       measure speed
  svtrv3 config --model small --out my.yaml        write a full recipe to edit

A run can be given as a folder, as a name inside --project, or as "latest".
"""

RUN_HELP = "run folder, run name inside --project, or 'latest'"


class _Formatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _common(parser: argparse.ArgumentParser, *, device: bool = True) -> None:
    group = parser.add_argument_group("runtime")
    if device:
        group.add_argument(
            "--device",
            default=argparse.SUPPRESS,
            metavar="DEVICE",
            help="auto (CUDA when available, else CPU), cpu, cuda, or cuda:N",
        )
    group.add_argument(
        "--progress",
        choices=MODES,
        default=argparse.SUPPRESS,
        help="bar on a terminal, plain timed log lines, or off (default: auto)",
    )
    group.add_argument(
        "--trusted-legacy",
        action="store_true",
        help="allow unrestricted pickle for a verified legacy checkpoint; may execute code",
    )


def _project(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", default="runs", help="folder that holds run directories")


def _weights(parser: argparse.ArgumentParser, what: str, *, project: bool = True) -> None:
    """``--ckpt FILE`` or ``--run RUN`` (that run's best.pth); exactly one is required."""
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", help=what)
    source.add_argument("--run", help=f"use best.pth of this run: {RUN_HELP}")
    if project:
        _project(parser)


def _recipe(parser: argparse.ArgumentParser, *, scratch: bool, run: bool = True) -> None:
    if run:
        parser.add_argument(
            "--data", required=True, help="dataset folder with images/ and labels.txt"
        )
    parser.add_argument("--config", help="YAML recipe; command-line options override it")
    if run:
        _project(parser)
        parser.add_argument("--name", default="exp" if scratch else "finetune", help="run name")
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="check the recipe, dataset and splits and print the plan; train nothing",
        )
    group = parser.add_argument_group("recipe overrides")
    if scratch:
        group.add_argument(
            "--model", choices=MODEL_NAMES, help="model size (default: base, or the recipe's)"
        )
        group.add_argument("--init-ckpt", help="start a new run from these weights")
        group.add_argument("--backbone-ckpt", help="warm-start the backbone only")
    group.add_argument("--epochs", type=_positive_int, help="training epochs")
    group.add_argument("--batch", type=_positive_int, help="images per step")
    group.add_argument("--accum-steps", type=_positive_int, help="steps per optimizer update")
    group.add_argument("--lr", type=_positive_float, help="peak learning rate")
    group.add_argument("--workers", type=_non_negative_int, help="data-loading processes")
    group.add_argument("--seed", type=_non_negative_int, help="random seed")
    group.add_argument(
        "--patience", type=_positive_int, help="stop after this many epochs without a new best"
    )
    group.add_argument(
        "--min-epochs", type=_non_negative_int, help="never stop early before this epoch"
    )
    group.add_argument(
        "--splits",
        metavar="DIR",
        help="folder with train.txt, val.txt and test.txt (one image name per line)",
    )
    group.add_argument(
        "--balance",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="draw rare reading shapes more often during training",
    )
    group.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="mixed precision on CUDA (CPU always trains in fp32)",
    )
    group.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile the training forward pass (CUDA only)",
    )
    group.add_argument(
        "--allow-busy-gpu",
        action="store_true",
        help="train even when another process holds over 1 GiB on the GPU",
    )
    group.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set any recipe key, e.g. --set lamp_weight=0.2 --set patience=10 (repeatable)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svtrv3",
        description="SVTRv3 meter-reading engine: train, evaluate, read and export.",
        epilog=f"{EXAMPLES}\nResearch and development by {__author__}.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"svtrv3 {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")

    def command(name: str, fn, help_text: str, **kwargs) -> argparse.ArgumentParser:
        item = sub.add_parser(
            name, help=help_text, description=help_text, formatter_class=_Formatter, **kwargs
        )
        item.set_defaults(fn=fn)
        return item

    train = command("train", commands.train, "Train a new model")
    _recipe(train, scratch=True)
    _common(train)

    finetune = command("finetune", commands.finetune, "Start a new run from a trained checkpoint")
    _weights(finetune, "checkpoint to adapt", project=False)
    _recipe(finetune, scratch=False)
    _common(finetune)

    resume = command("resume", commands.resume, "Continue a run from its last.pth and saved recipe")
    resume.add_argument("--run", required=True, help=f"{RUN_HELP} (or a last.pth file)")
    _project(resume)
    resume.add_argument("--data", help="dataset path if it moved; split membership must match")
    resume.add_argument("--epochs", type=_positive_int, help="target total epochs, not extra ones")
    resume.add_argument("--workers", type=_non_negative_int, help="data-loading processes")
    resume.add_argument("--reset-patience", action="store_true", help="clear early-stop patience")
    resume.add_argument("--allow-busy-gpu", action="store_true", help="train on an occupied GPU")
    resume.add_argument(
        "--dry-run",
        action="store_true",
        help="check that the run can continue and print the plan; train nothing",
    )
    _common(resume)

    val = command(
        "val",
        commands.val,
        "Measure a checkpoint's accuracy on a dataset split",
        aliases=["test"],
    )
    _weights(val, "checkpoint to evaluate")
    val.add_argument(
        "--data", help="dataset folder with images/ and labels.txt (default with --run: its own)"
    )
    val.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test", "all"],
        help="saved split to score, or every labelled image",
    )
    val.add_argument("--batch", type=_positive_int, default=32, help="images per step")
    val.add_argument("--workers", type=_non_negative_int, default=4, help="data-loading processes")
    val.add_argument("--out", help="also write the metrics to this JSON file")
    val.add_argument("--json", action="store_true", help="print raw JSON instead of a table")
    _common(val)

    predict = command("predict", commands.predict, "Read meter crops")
    _weights(predict, "checkpoint file or exported ONNX folder")
    predict.add_argument("--src", required=True, help="image file or folder of crops")
    predict.add_argument("--out", required=True, help="output file")
    predict.add_argument(
        "--format",
        choices=["jsonl", "csv"],
        default="jsonl",
        help="jsonl keeps lamp probabilities and diagnostics; csv keeps the reading only",
    )
    predict.add_argument("--batch", type=_positive_int, default=32, help="crops per step")
    predict.add_argument(
        "--views",
        choices=["gpu", "cpu"],
        default="gpu",
        help="where the nine views are built; falls back to cpu without CUDA",
    )
    predict.add_argument(
        "--canvases", type=_positive_int, default=1, help="read on this many canvases and vote"
    )
    predict.add_argument("--fp32", action="store_true", help="disable mixed precision")
    predict.add_argument("--dot-bias", type=float, help="override the decimal-point decode bias")
    predict.add_argument(
        "--repair-margin",
        type=float,
        help="auxiliary-lamp checkpoints only: minimum lamp margin for a digit repair",
    )
    predict.add_argument("--expected-sha256", help="verify the checkpoint bytes before loading")
    predict.add_argument(
        "--strict",
        action="store_true",
        help="stop at the first unreadable image instead of recording it and continuing",
    )
    _common(predict)

    export = command("export", commands.export, "Write an inference checkpoint or ONNX bundle")
    _weights(export, "training checkpoint to export")
    export.add_argument("--out", required=True, help="output file (checkpoint) or folder (onnx)")
    export.add_argument(
        "--format", choices=["checkpoint", "onnx"], default="checkpoint", help="output format"
    )
    onnx = export.add_argument_group("onnx options")
    onnx.add_argument("--opset", type=int, default=18, help="ONNX opset, 18 or newer")
    onnx.add_argument("--tol", type=float, default=1e-3, help="largest allowed output difference")
    onnx.add_argument("--parity-dir", help="real crops, at least one per canvas, to compare on")
    onnx.add_argument("--parity-n", type=_positive_int, default=64, help="crops per canvas")
    _common(export)

    info = command("info", commands.info, "Describe a checkpoint or a model size")
    target = info.add_mutually_exclusive_group()
    target.add_argument("--ckpt", help="checkpoint to describe")
    target.add_argument("--run", help=f"describe best.pth of this run: {RUN_HELP}")
    target.add_argument("--model", choices=MODEL_NAMES, help="model size to describe")
    _project(info)
    info.add_argument("--json", action="store_true", help="print raw JSON")
    _common(info, device=False)

    runs = command("runs", manage.runs, "List the runs in a project folder")
    _project(runs)
    runs.add_argument("--json", action="store_true", help="print raw JSON")

    status = command("status", manage.status, "Show a run's progress, best result and time left")
    status.add_argument("--run", default="latest", help=RUN_HELP)
    _project(status)
    status.add_argument(
        "--last", type=_positive_int, default=8, help="how many recent epochs to list"
    )
    status.add_argument(
        "--watch",
        type=_positive_float,
        metavar="SECONDS",
        help="keep checking this often and print each new epoch until the run stops",
    )
    status.add_argument("--json", action="store_true", help="print raw JSON")

    config = command("config", manage.config, "Print the full recipe a training command would use")
    config.add_argument(
        "--finetune", action="store_true", help="start from the fine-tuning defaults"
    )
    config.add_argument("--out", help="write the recipe to this YAML file instead of printing")
    config.add_argument("--json", action="store_true", help="print raw JSON instead of YAML")
    _recipe(config, scratch=True, run=False)

    models = command("models", commands.models, "List the six model sizes")
    models.add_argument("--json", action="store_true", help="print raw JSON")

    check = command(
        "check", commands.check, "Verify the environment, and optionally a dataset or checkpoint"
    )
    check.add_argument("--data", help="dataset folder to audit")
    check.add_argument(
        "--deep",
        action="store_true",
        help="with --data: decode every image to find corrupt files (slower)",
    )
    check.add_argument("--ckpt", help="checkpoint to load and run once")
    check.add_argument(
        "--model", choices=MODEL_NAMES, default="base", help="size for the self-test"
    )
    check.add_argument("--json", action="store_true", help="print raw JSON")
    _common(check)

    benchmark = command("benchmark", commands.benchmark, "Measure reading speed on this machine")
    source = benchmark.add_mutually_exclusive_group()
    source.add_argument("--ckpt", help="benchmark this checkpoint")
    source.add_argument(
        "--model",
        choices=(*MODEL_NAMES, "all"),
        default="base",
        help="benchmark an untrained model of this size, or all six",
    )
    benchmark.add_argument("--batch", type=_positive_int, default=1, help="images per pass")
    benchmark.add_argument(
        "--runs", type=_positive_int, default=20, help="timed batches per canvas"
    )
    benchmark.add_argument("--fp32", action="store_true", help="disable mixed precision")
    benchmark.add_argument("--json", action="store_true", help="print raw JSON")
    _common(benchmark)
    return parser
