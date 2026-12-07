"""Inspect source/configuration contracts without importing or running the model."""

from __future__ import annotations

import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "svtrv3"


def main() -> int:
    files = list(SOURCE.rglob("*.py"))
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level and node.module:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                target = base.joinpath(*node.module.split("."))
                if (
                    not target.with_suffix(".py").is_file()
                    and not (target / "__init__.py").is_file()
                ):
                    raise ValueError(f"Unresolved relative module in {path}: {node.module}")
            if isinstance(node, ast.ImportFrom) and node.module == "torch":
                if any(item.name == "load" for item in node.names):
                    raise ValueError(
                        f"Direct torch.load imports bypass the centralized policy: {path}"
                    )
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                    and node.func.attr == "load"
                ):
                    if path != SOURCE / "utils" / "security.py":
                        raise ValueError(f"Checkpoint loading outside utils/security.py: {path}")
                    keyword = next(
                        (value.value for value in node.keywords if value.arg == "weights_only"),
                        None,
                    )
                    if (
                        not isinstance(keyword, ast.UnaryOp)
                        or not isinstance(keyword.op, ast.Not)
                        or not isinstance(keyword.operand, ast.Name)
                        or keyword.operand.id != "trusted_legacy"
                    ):
                        raise ValueError(
                            "The checkpoint trust boundary changed; review the loading policy"
                        )
    config_tree = ast.parse((SOURCE / "config.py").read_text(encoding="utf-8"))
    recipe = next(
        node
        for node in config_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TrainingConfig"
    )
    fields = {node.target.id for node in recipe.body if isinstance(node, ast.AnnAssign)}
    recipes = list((ROOT / "configs").glob("*.yaml"))
    for path in recipes:
        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(values, dict) or values.keys() - fields:
            raise ValueError(f"Invalid recipe keys: {path}")
        if values.get("trusted_legacy"):
            raise ValueError(f"Legacy trust cannot be enabled in a recipe: {path}")
        for key in ("init_ckpt", "backbone_ckpt"):
            if values.get(key) and Path(values[key]).is_absolute():
                raise ValueError(f"Machine-specific checkpoint path in {path}: {key}")
    print(
        f"Static contracts: {len(files)} Python sources, {len(recipes)} recipes; no model code executed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
