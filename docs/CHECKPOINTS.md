# Checkpoint and export contracts

## Training versus inference

New models and training recipes enable lamp and clean-ink reconstruction by
default. Old serialized configurations without head flags continue to mean
their original architecture. Loading or resuming them never adds random heads;
fine-tuning starts a new reconstruction run and initializes missing heads.
CLI prediction now defaults to JSONL to retain lamp diagnostics. Select
`--format csv` explicitly for the older compact reading format.

`decode_repair_margin` is saved with new model configurations and ONNX decoder
metadata. Missing fields in older architectures mean zero (legacy fusion), so
existing artifacts retain their behavior. An explicit prediction-time
`repair_margin` / `--repair-margin` overrides it without changing weights.
New exports persist the stored setting; a runtime override is not automatically
written back into an export. Conflicting ONNX decoder/config metadata is rejected.

Training saves contain model/EMA weights, model configuration, a plain-data
recipe, epoch/metrics, and gate metadata. `last.pth` additionally contains
optimizer, scheduler, scaler, early-stopping state, history, dataset path, and RNG
state. `best.pth` is for model selection/fine-tuning, not optimizer continuation.

High-level readers and exports honor `best_uses_ema` when selecting stored weights.

Selection compares exact match, then lower CER, then lower sample-weighted
validation CTC loss. `last.pth` records `best_metrics` so resume preserves this
ordering; older runs recover those metrics from `best.pth` when available.
Validation also reports `blank_rate`. A completed run or a valid export does not
establish useful recognition accuracy. ONNX manifests carry the source epoch and
saved validation metrics under `validation` for inspection.
The low-level loader can explicitly override that selection through `prefer_ema`.

The inference export retains the recognition weights, model/decoder configuration,
geometry, charset, provenance, and relevant split settings. Training-only SGM and
ink decoder tensors are removed; auxiliary or Lamp-CTC recognition tensors remain.
Inference exports may initialize a new fine-tuning run but cannot resume one.

Schema 1 describes plain models; schema 2 supports reconstruction-enabled models.
Legacy files without a schema marker remain supported if their plain-data/tensor
contents, declared view order, geometry, and model keys match. Gate alpha-floor
metadata remains mandatory. Missing recognition parameters or undeclared heads
fail; enabling fresh reconstruction heads is allowed during initialization from
a compatible plain checkpoint, not silently during ordinary inference loading.

## Mode semantics

| State | Scratch | Fine-tune | Resume |
| --- | --- | --- | --- |
| Recognition weights | Random | Loaded | Loaded |
| Geometry/view order | Recipe | Inherited | Restored |
| Optimizer/scheduler/scaler | New | New | Restored |
| EMA state/update count | New | New | Restored |
| Epoch/history/patience | New | New | Restored |
| Gate floor | Scratch schedule | Preserved unless explicitly changed | Saved schedule/state |
| RNG | Seeded | Seeded | Restored when present |
| Dataset split | New group split | New group split | Persisted membership required |

Fine-tuning does not prove cross-run test disjointness. Use independently held-out
evaluation data and record which datasets each initialization checkpoint saw.

Resume controls are deliberately limited. Changing total epochs changes the
remaining cosine schedule. Changing devices, software versions, compilation,
callbacks, or native nondeterministic kernels may change results. Per-sample,
per-epoch augmentation seeds make worker assignment independent; they are not a
claim of universal bitwise reproducibility.

## ONNX bundle

`manifest.json` is the publication marker. It records source SHA-256, model
configuration, view order/padding, output names, decoder settings, per-canvas
shapes/digests, and parity results. Unbounded `max_ar` values are JSON null and
are converted to infinity by model configuration parsing.

Graphs use dynamic batch, static height/width, float32 views, and inline weights:

| Model | Outputs |
| --- | --- |
| Plain | `log_probs`: B × T × 12 |
| Auxiliary lamps | `log_probs`, `lamp_probs`: B × T × 8 |
| Lamp-CTC | `log_probs`, `lampctc_logits`: B × T × 9 |

A manifest has one graph per MSR bin. Preprocessing and decoding are outside the
graph. The packaged ONNX reader selects the canvas, builds CPU views, verifies
checksums/I/O, runs ORT, and calls the same `PredictionDecoder` as the PyTorch
reader. CUDA ORT can execute graphs when the selected provider is available;
preprocessing remains CPU. The legacy trust option does not apply to ONNX.

The export workflow stages all files in a private sibling directory, checks every
output and decoded reading, writes the strict-JSON manifest, and then publishes
to a reserved empty destination. Existing destinations fail rather than being
replaced. Filesystems must support the required rename semantics.

A supplied parity crop folder must cover every bin. Without real crops,
deterministic synthetic tensors check conversion consistency only. A passing
parity report is neither a recognition benchmark nor proof of model authenticity.

Old standalone `.onnx` graphs without the new manifest are not automatically
migrated. Re-export from the source PyTorch checkpoint. TensorRT, OpenVINO,
TorchScript, quantization, and mobile targets are not implemented.
