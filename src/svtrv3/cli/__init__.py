"""Command-line interface.  ``svtrv3 --help`` lists the commands."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from .parser import build_parser

__all__ = ["build_parser", "main"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "progress", None):
        from ..engine.progress import set_mode

        set_mode(args.progress)
    try:
        return int(args.fn(args))
    except KeyboardInterrupt:
        print(f"\n{parser.prog}: interrupted", file=sys.stderr)
        return 130
    except ModuleNotFoundError as error:
        if error.name in {"onnx", "onnxruntime"}:
            parser.exit(
                2, f'{parser.prog}: ONNX support is not installed; pip install "svtrv3[export]"\n'
            )
        raise
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
