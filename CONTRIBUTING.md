# Contributing

## Scope and structure

This private/team repository targets digit/decimal recognition from meter crops,
on one CPU or GPU. Keep backend-independent contracts in shared services:

- `api.py` / `cli.py`: workflow entry points and presentation.
- `engine/`: train/fine-tune/resume orchestration, objectives, evaluation, exports.
- `data/`: manifest parsing, identity grouping, persisted splits, batching.
- `model.py`, `backbone.py`, `heads.py`: tensor operations.
- `reader.py`, `onnx_reader.py`, `decoding.py`: inference and postprocessing.
- `security.py`: the only permitted checkpoint-deserialization site.
- `artifacts.py`: atomic publication and strict JSON.

Keep recognition state-dict names stable or provide an explicit migration. Preserve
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

Training, functional tests, inference, and graph parity were intentionally not
executed during this upgrade. Existing tests were adjusted for renamed services,
supported lamp branches, and identity grouping, but have not been run. Before a
release, maintainers should explicitly validate supported modes, trusted fixtures,
checkpoint compatibility, CPU/GPU behavior, and exported graph parity. Golden
weights and datasets are private artifacts and are not downloaded automatically.
Do not represent static CI as a functional pass or security certification.

## Change descriptions

Explain the triggering problem, resulting behavior, relevant contract changes,
and actual validation. State unexecuted checks explicitly. Use synthetic examples;
keep customer data, credentials, private checkpoints, and machine-specific paths
out of commits and screenshots. Use the team's private channel for security issues.
