# Contributing

## Scope and structure

This repository targets digit/decimal recognition from meter crops,
on one CPU or GPU. Keep backend-independent contracts in shared services:

- `api.py`, `cli/`: workflow entry points and presentation.
- `engine/`: training, evaluation, prediction, export, checkpoints, progress, checks.
- `data/`: manifest parsing, identity grouping, persisted splits, batching.
- `models/`: network, backbone, heads and the registry of six sizes.
- `imaging/`: the nine views, canvas fitting, augmentation, image loading.
- `decoding/`: CTC and Lamp-CTC decoders, seven-segment tables, label codec.
- `losses/`: recognition, lamp, ink and alignment losses.
- `utils/security.py`: the only permitted checkpoint-deserialization site.
- `utils/artifacts.py`: atomic publication and strict JSON.

The architecture is frozen. `tests/test_engine.py` holds a digest of every
tensor name and shape for each model size; a change that alters one breaks
every saved checkpoint of that size and must not be merged. Preserve
view ordering, charset/blank semantics, model-local canvas geometry, gate-floor
buffers, decoder metadata, and removal of training-only heads from inference.

## Local static checks

```bash
make quality
```

The quality dependency group avoids installing GPU runtimes solely to lint code.
`tools/check_contracts.py` parses source and recipes without importing the model.
Bandit suppression comments must be narrow and justified in SECURITY.md. Do not
scatter checkpoint loads or automatically retry restricted deserialization with
unrestricted pickle.

## Dependency changes

Edit `pyproject.toml`, run `uv lock`, review the lock diff, and audit dependencies
for the target platform. Commit the lock with manifest changes. CI checks the
lock, source contracts, formatting, source security, and pinned advisories. It
uses immutable action revisions and minimal permissions.

## Runtime validation

CI runs the static checks and the full test suite on CPU. The suite trains,
resumes, fine-tunes, validates, predicts and exports, including ONNX. Run it
locally before merging; on a machine with CUDA it also covers the GPU paths,
which CI cannot:

```bash
PYTHONPATH=src python -m pytest
```

ONNX tests are skipped unless `onnx` and `onnxruntime` are installed
(`pip install -e ".[export]"`).

## Change descriptions

Explain the triggering problem, resulting behavior, relevant contract changes,
and actual validation. State unexecuted checks explicitly. Use synthetic examples;
keep customer data, credentials, checkpoints, and machine-specific paths
out of commits and screenshots. Use the team's private channel for security issues.
