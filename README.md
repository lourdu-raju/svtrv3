# SVTRv3 Lamp Reconstruction

**This repository trains lamp-state reconstruction and clean-ink reconstruction
from cropped meter displays.** Both branches are enabled by default in the Python
API, CLI, model configuration, and shipped training recipes.

Each digit cell has eight predicted lamps: `a, b, c, d, e, f, g, dp`. Digit labels
provide segment targets automatically. A nine-view SVTR backbone supplies shared
features; character CTC supplies alignment; the lamp head learns segment states
and contributes evidence to legal-pattern repair. A clean-ink decoder supplies
an additional reconstruction objective during training.

Private/team use · single CPU or GPU · Python 3.10+ · Python 3.12 recommended.
Inputs are meter crops, not full photographs requiring a detector.

[Architecture](docs/ARCHITECTURE.md) · [Lamp audit](docs/LAMP_RECONSTRUCTION.md)
· [Checkpoint contracts](docs/CHECKPOINTS.md) · [Security](SECURITY.md)
· [Validation](docs/VALIDATION.md) · [Research](docs/RESEARCH.md)

For the experimental independent-cell training path and ON/OFF balancing, see
[the lamp upgrade](docs/LAMP_RECONSTRUCTION.md#independent-cell-training-upgrade).
Its recipe is `configs/lampctc_balanced.yaml`; it is not yet validated as an
accuracy improvement over the default architecture.

## Primary architecture

```mermaid
flowchart TD
    RGB[RGB meter crop] --> Spatial[Shared spatial transforms]
    Spatial --> Clean[Aligned clean ink target]
    Spatial --> Appearance[Training appearance corruption]
    Appearance --> Views[Nine views and learned fusion]
    Views --> Backbone[SVTR backbone]
    Backbone --> FRM[Feature rearrangement]
    FRM --> Lamps[Eight lamp logits per timestep]
    FRM --> CTC[Character CTC alignment]
    Labels[Digit and decimal labels] --> Targets[Per-cell lamp targets]
    Labels --> CTC
    CTC --> Posterior[Detached label-constrained occupancies]
    Posterior --> LampLoss[Lamp reconstruction loss]
    Targets --> LampLoss
    Lamps --> LampLoss
    Lamps --> Repair[Legal-pattern evidence fusion]
    CTC --> Repair
    Repair --> Output[Cell lamps, repairs and reading]
    Backbone --> Ink[Clean-ink decoder: training only]
    Clean --> InkLoss[Ink reconstruction loss]
    Ink --> InkLoss
```

Lamp reconstruction is a core supervised branch. CTC and semantic guidance
support alignment and reading; they do not replace the lamp objective.
The ink decoder and semantic guidance are training-only. Inference retains lamp
probabilities and repair diagnostics. Pixel-level ink maps are not included in
the inference export.

## Installation

Install a PyTorch build for your hardware. Safe checkpoint loading requires
PyTorch 2.10 or newer. The lockfile records dependency versions and hashes.

```bash
uv sync --frozen                         # training and PyTorch inference
uv sync --frozen --extra export          # add CPU ONNX export/inference
# Alternative, when the platform supports its wheels:
uv sync --frozen --extra export-gpu
```

Use one ONNX Runtime profile per environment. GPU training does not require the
GPU ONNX Runtime package. With uv, prefix commands below with `uv run --frozen`
and retain your chosen extra. Editable pip installation is also supported:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[export]'
```

## Dataset

```text
meter-data/
  images/
    crop_001.jpg
    nested/crop_002.png
  labels.txt
```

`labels.txt` uses an actual tab between relative filename and reading:

```text
crop_001.jpg	001234.5
nested/crop_002.png	000078
```

Leading zeros remain text. Labels contain digits and decimal points attached to
a preceding digit; there are no separate segment annotations. A decimal sets the
preceding cell's `dp` target. Repeated digits remain separate cells.

Images must resolve inside `images/`. Escaping paths/symlinks and duplicate names
are rejected. Retained unreadable crops fail explicitly. Inputs are bounded to
64 MiB per file and 16 megapixels per crop. Python arrays must be `uint8` RGB.
Impossible CTC lengths fail instead of silently losing supervision.

Meter/upload identities join related crops into groups before splitting. Saved
split membership and manifest fingerprints protect resume from changed names,
labels or identity keys; they do not fingerprint image bytes. Keep a fresh final
benchmark out of every training and tuning stage. Filename grouping cannot prove
that an initialization checkpoint never saw an image.

## Train lamp reconstruction

No YAML is required to enable reconstruction:

```bash
svtrv3 train --data /path/to/meter-data --project /path/outside/repo/runs --name lamps
```

The primary explicit recipe is equivalent to the training defaults:

```bash
svtrv3 train --data /path/to/meter-data --config configs/reconstruction.yaml \
  --project /path/outside/repo/runs --name lamps
```

```python
from svtrv3 import SVTR

model = SVTR()
best = model.train(
    "/path/to/meter-data",
    config="configs/reconstruction.yaml",
    project="/path/outside/repo/runs",
    name="lamps",
)
```

Defaults enable `use_lamps` and `use_ink`, with positive lamp/ink weights and
both objectives starting at epoch one. Lamp loss ramps over eight epochs; ink
loss ramps over five. Alignment warmup lasts 60 epochs, while semantic guidance
starts later. Digital augmentation generates spatially aligned clean/corrupted
pairs. The default batch is 32 with one accumulation step and compilation off.
These are starting settings, not guaranteed optimal settings for your dataset.

| Recipe | Purpose |
| --- | --- |
| `configs/reconstruction.yaml` | Primary scratch lamp + clean-ink reconstruction |
| `configs/finetune.yaml` | Adapt reconstruction weights in a new run |
| `configs/scratch_reconstruction.yaml` | Recorded small-subset diagnostic, without image augmentation |
| `configs/scratch.yaml` | Compatibility name for the primary scratch recipe |

Other historical recipe filenames remain available with reconstruction enabled.
The factorized Lamp-CTC variant is experimental; auxiliary eight-lamp supervision
and repair are the primary workflow.

## Fine-tune and resume

```bash
svtrv3 finetune --ckpt /path/to/best.pth --data /path/to/new-data \
  --config configs/finetune.yaml --project /path/outside/repo/runs --name lamps-ft

svtrv3 resume --run /path/outside/repo/runs/lamps --epochs 150
```

```python
SVTR("/path/to/best.pth").finetune("/path/to/new-data", project="/path/to/runs")
SVTR().resume("/path/to/runs/lamps", epochs=150)
```

Fine-tuning creates fresh optimizer/scheduler/EMA state. Starting from an older
recognition checkpoint initializes missing lamp/ink heads while requiring shared
weights to match. Resume restores the saved architecture and recipe, model,
optimizer, scheduler, scaler, EMA, history and available RNG state. It does not
silently upgrade an old run to new reconstruction defaults. Use fine-tuning to
change the architecture. `--epochs` is the target total, not additional epochs;
changing it changes the remaining cosine schedule. Resume requires `last.pth`.

## Inspect lamp predictions

```bash
svtrv3 predict --ckpt /path/to/best.pth --src /path/to/crops \
  --out /path/to/predictions.jsonl --device cpu --views cpu
```

JSONL is the default so lamp probabilities, legal mass and repair decisions are
preserved. Use `--format csv` explicitly for the compact reading-only CSV format.

```python
from svtrv3 import SEGMENT_NAMES, SVTR, text_to_lamps

print(SEGMENT_NAMES)          # a, b, c, d, e, f, g, dp
print(text_to_lamps("12.3"))  # three cells; the second has dp lit

with SVTR("/path/to/best.pth") as model:
    for result in model.stream("/path/to/crops", device="cpu", views="cpu"):
        print(result["cell_lamps"], result["repairs"], result["text"])
```

Lamp values are predicted probabilities. Legal-pattern mass indicates how much
lamp evidence lies on valid digit patterns. Neither is a calibrated guarantee
of correctness. Repair can change a digit or insert a decimal when its evidence
passes the configured gates. `repair(..., min_margin=...)` rejects evidence below
the requested margin with `ValueError`.

New models use `decode_repair_margin: 0.5`. A digit repair requires the independent
lamp winner to agree with the fused winner, a sufficient lamp likelihood gap,
and a character confidence below 0.90. Weak or conflicting proposals retain the
character digit. Decimal insertion still has its separate confidence gates.
This prevents some bad repairs; it is not a guarantee that accepted repairs are
correct.

Older checkpoints preserve their original decoder unless explicitly overridden.
Enable the guard without retraining or rewriting those weights:

```bash
svtrv3 predict --ckpt /path/to/best.pth --src /path/to/crops \
  --out /path/to/predictions.jsonl --repair-margin 0.5
```

The Python equivalent is `model.predict(crops, repair_margin=0.5)`. This works
with PyTorch checkpoints and ONNX bundles. Zero requests legacy fusion.

## Validate

```bash
svtrv3 val --ckpt /path/to/best.pth --data /path/to/meter-data --split test
```

Validation uses the same decoder as inference. Track lamp/ink training losses,
exact reading accuracy, CER, and `blank_rate`. `exact_plain` is a diagnostic
comparison against character-only decoding. Best selection prioritizes exact
match, then lower CER, then lower sample-weighted validation CTC loss. History
records actual `lr` and scheduled `next_lr`. All-blank validation warns every
five epochs; decreasing loss alone is not successful reconstruction.

## Exports

```bash
svtrv3 export --ckpt /path/to/best.pth --out /path/to/lamps-inference.pth
svtrv3 export --ckpt /path/to/best.pth --format onnx --out /path/to/lamps-onnx \
  --parity-dir /path/to/real-crops --device cpu
```

Both formats retain the lamp head and its decoding settings. Training-only ink
and semantic-guidance weights are stripped. ONNX exposes `log_probs` and
`lamp_probs`, one fixed-spatial graph per canvas with dynamic batch. Supplied
parity crops must cover all canvas bins. Numerical and decoded-text parity must
pass before a bundle is published. Existing destinations are never overwritten.
Manifests include hashes, preprocessing, decoder settings and saved validation
metrics/source epoch. The same `SVTR(bundle)` interface predicts with ONNX.

## Safety and artifacts

Checkpoint loading is restricted by default. Only an explicit per-operation
`trusted_legacy=True` / `--trusted-legacy` permits unsafe legacy pickle loading;
never enable it for an untrusted file. YAML and checkpoint metadata cannot grant
this permission. `expected_sha256` / `--expected-sha256` verifies checkpoint bytes
or an ONNX manifest; graph hashes are then checked against the manifest. A hash
is not an authenticity signature. See [SECURITY.md](SECURITY.md).

Each run stores its effective configuration, environment/source fingerprints,
splits, history, best/last checkpoints, status and invocation attempts. Artifact
writes are atomic, run directories are locked against concurrent use, and new
names receive numeric suffixes. Use a project folder outside this repository for
private datasets, logs and checkpoints. The default relative `runs/` remains
available for callers that choose it.

## Evidence and limits

The existing checkpoint's lamp audit measured 73.7% complete eight-bit cell
accuracy using ground-truth-conditioned alignment. That is a head diagnostic,
not deployment localization accuracy. Lamp fusion did not improve exact match
on its 100-image test split. The earlier CTC-first run reached 24% exact reading
accuracy; that result does not establish quality for the new default recipe.
See [the lamp audit](docs/LAMP_RECONSTRUCTION.md) and dated
[validation record](docs/VALIDATION.md). Recovery of obscured segments and
production recognition quality still require fresh held-out evaluation.

A later matched 60-epoch A/B run kept lamps enabled in both arms and added ink
reconstruction only in B. On the same small test split, FP32 exact match improved
from 16% to 24% on clean crops and from 9% to 10% on synthetic corruptions. The
clean gain supports retaining reconstruction; robustness and reliable lamp repair
remain unproven. See the validation record for controls, defects and limitations.

On a subsequent frozen-model benchmark of 1,000 new crops, guarded exact match
was **16.5%**, with no aggregate accuracy gain over original fusion. Most failed
readings had missing or extra digit cells, which the current digit-only repair
step cannot fix. A separate 500-image final holdout remains unevaluated. The
failure audit prioritizes cell-count learning and balanced lamp on/off supervision
over further threshold tweaking; see the validation record for label/review limits.

```bash
make quality  # Ruff, source contracts and Bandit
pytest        # CPU/CUDA tests according to available hardware
```

The package retains its existing proprietary metadata and import/CLI names.
Old checkpoints remain loadable according to their recorded architecture.
