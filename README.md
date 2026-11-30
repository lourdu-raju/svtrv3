# SVTRv3 Lamp Reconstruction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Quality](https://github.com/lourdu-raju/svtrv3-paper/actions/workflows/quality.yml/badge.svg)](https://github.com/lourdu-raju/svtrv3-paper/actions/workflows/quality.yml)
[![Tests](https://img.shields.io/badge/tests-pytest%20suite-brightgreen)](https://github.com/lourdu-raju/svtrv3-paper/tree/main/tests)
[![License](https://img.shields.io/badge/license-Proprietary-6f42c1)](SECURITY.md)
[![Repo](https://img.shields.io/badge/repo-private-6c757d)](https://github.com/lourdu-raju/svtrv3-paper)

> **Production-ready training and operations codebase for reading meter displays
> with SVTRv3.** It combines nine view fusion, character CTC, seven-segment lamp
> reconstruction, clean-ink supervision, guarded repair, and audited exports.

`meter OCR` · `scene text recognition` · `seven-segment display` · `CTC` · `PyTorch` · `ONNX` · `model training` · `inference`

<p align="center">
  <img src="docs/assets/pipeline.gif" alt="Animated SVTRv3 pipeline: a meter crop becomes nine views, flows through a ViewGate and SVTR backbone, then branches into CTC, eight-lamp, and clean-ink heads before guarded repair, JSONL output, and ONNX export" width="960">
</p>

<p align="center">
  <em>End-to-end pipeline. Regenerate the animation with <code>make assets</code>.</em>
</p>

---

## Contents

- [Why this repository](#why-this-repository)
- [At a glance](#at-a-glance)
- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Dataset contract](#dataset-contract)
- [CLI reference](#cli-reference)
- [Python API](#python-api)
- [Training recipes](#training-recipes)
- [Inference output](#inference-output)
- [Exports and deployment](#exports-and-deployment)
- [Safety and compatibility](#safety-and-compatibility)
- [Evidence and limits](#evidence-and-limits)
- [Documentation map](#documentation-map)
- [Development](#development)

## Why this repository

Digit-only CTC reading can fail when a meter segment is obscured, washed out, or
misread. This codebase treats each digit cell as **eight observable lamps**
(`a, b, c, d, e, f, g, dp`) and learns them directly from digit/decimal labels.

- **Nine-view front end.** Complementary luminance, contrast, colour, ink,
  retinex, and saturation channels are fused by a learned `ViewGate`.
- **Segment supervision without extra annotations.** Digit labels are converted
  into per-cell lamp targets; a decimal lights the preceding cell's `dp`.
- **Three learning signals.** CTC supplies alignment, the lamp head reconstructs
  segment states, and a training-only decoder reconstructs aligned clean ink.
- **Guarded inference.** Lamp probabilities and legal-pattern mass are preserved;
  repair only changes a reading when independent gates agree.
- **Operational by design.** Safe checkpoint loading, hash verification, atomic
  artifacts, persisted splits, JSONL diagnostics, and ONNX parity gates.

This is the maintained **training + ops** repository for the current nine-view
SVTRv3 architecture. It is not a paper draft or a research-artifact dump.

## At a glance

| Item | Contract |
| --- | --- |
| Input | Bounded `uint8` RGB meter crops, not full photographs requiring a detector |
| Labels | `labels.txt`: relative path + reading (digits and attached decimals) |
| Core model | Nine-view `ViewGate` → SVTR backbone → feature rearrangement |
| Heads | Character CTC, eight-lamp segment head, training-only clean-ink decoder |
| Outputs | Text, confidence, cell lamps, legal mass, repair decisions, diagnostics |
| Default output format | JSONL; CSV is available for compact reading-only results |
| Training | Scratch, fine-tune, and exact resume from a saved run directory |
| Exports | Stripped inference checkpoint or ONNX bundle with parity checks |
| Runtime | Python 3.10+, PyTorch 2.10+ for restricted checkpoint loading |
| Hardware | Single CPU or single GPU; no detector or service dependency |

## Install

Install a PyTorch build matching your hardware first. Safe checkpoint loading
requires PyTorch 2.10 or newer. The lockfile records dependency versions and
hashes.

```bash
uv sync --frozen                 # training and PyTorch inference
uv sync --frozen --extra export  # add CPU ONNX export/inference
# On supported Linux hosts:
uv sync --frozen --extra export-gpu
```

Use one ONNX Runtime profile per environment. GPU training does **not** require
the GPU ONNX Runtime package. Prefix commands with `uv run --frozen` to use the
managed environment, or activate it:

```bash
source .venv/bin/activate
```

Editable pip installation is also supported:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[export]'
```

## Quick start

Train with the primary reconstruction recipe:

```bash
svtrv3 train --data /path/to/meter-data \
  --config configs/reconstruction.yaml \
  --project /path/outside/repo/runs \
  --name lamps
```

Evaluate the best checkpoint on the saved test split:

```bash
svtrv3 val --ckpt /path/outside/repo/runs/lamps/best.pth \
  --data /path/to/meter-data \
  --split test
```

Read a directory of crops and retain lamp diagnostics:

```bash
svtrv3 predict --ckpt /path/outside/repo/runs/lamps/best.pth \
  --src /path/to/crops \
  --out /path/to/predictions.jsonl \
  --device cpu \
  --views cpu
```

Export an audited ONNX bundle:

```bash
svtrv3 export --ckpt /path/outside/repo/runs/lamps/best.pth \
  --format onnx \
  --out /path/to/lamps-onnx \
  --parity-dir /path/to/real-crops \
  --device cpu
```

`python -m svtrv3 ...` is equivalent to the `svtrv3` console command.

## How it works

```mermaid
flowchart TD
    RGB[RGB meter crop] --> Spatial[Shared geometry and canvas padding]
    Spatial --> Clean[Aligned clean-ink target]
    Spatial --> Aug[Training appearance corruption]
    Aug --> Views[Nine views]
    Views --> Gate[ViewGate learned fusion]
    Gate --> Backbone[SVTR backbone]
    Backbone --> FRM[Feature rearrangement]
    FRM --> CTC[Character CTC alignment]
    FRM --> Lamps[Eight lamp logits per timestep]
    Labels[Digit and decimal labels] --> Targets[Per-cell lamp targets]
    Labels --> CTC
    CTC --> Posterior[Detached label-constrained occupancies]
    Posterior --> LampLoss[Lamp reconstruction loss]
    Targets --> LampLoss
    Lamps --> LampLoss
    Lamps --> Repair[Legal-pattern evidence fusion]
    CTC --> Repair
    Repair --> Output[Reading, lamps, legal mass, repairs]
    Backbone --> Ink[Training-only ink decoder]
    Clean --> InkLoss[Ink reconstruction loss]
    Ink --> InkLoss
```

### The nine views

Order is part of the model contract. Do not reorder them without an explicit
checkpoint migration.

```text
luma · clahe · specular_free · lab_a · ink · retinex · saturation · lab_b · local_contrast
```

- `luma`, `clahe`, and `local_contrast` respond to intensity and uneven lighting.
- `specular_free`, `retinex`, and `ink` target glare and printed-ink structure.
- `lab_a`, `lab_b`, and `saturation` retain colour information lost in grayscale.

The CPU reference in `views.py` and the accelerated implementation in
`views_gpu.py` are tested against each other.

### Objectives

| Objective | Active when | Purpose |
| --- | --- | --- |
| Character CTC | Training from epoch one | Sequence alignment and reading supervision |
| Lamp reconstruction | Training from epoch one | Eight-segment state recovery per cell |
| Clean-ink reconstruction | Training from epoch one | Aligned pixel-level supervision |
| Semantic guidance | Training, later epochs | Auxiliary feature guidance |
| Repair gates | Inference | Conservatively reconcile CTC and lamp evidence |

Lamp and ink losses ramp over eight and five epochs respectively. Alignment
warmup lasts 60 epochs. The ink decoder and semantic guidance are stripped from
inference exports; lamp probabilities and repair diagnostics are retained.

## Dataset contract

```text
meter-data/
  images/
    crop_001.jpg
    nested/crop_002.png
  labels.txt
```

`labels.txt` uses a real tab between the relative filename and the reading:

```text
crop_001.jpg	001234.5
nested/crop_002.png	000078
```

- Leading zeros remain text.
- Labels contain digits and decimals attached to a preceding digit.
- A decimal lights the preceding cell's `dp` target.
- Repeated digits stay separate cells.
- Names must resolve inside `images/`; escaping paths and symlinks are rejected.
- Unreadable retained crops fail explicitly.
- Limits: 64 MiB per file and 16 megapixels per crop.
- Arrays passed to the Python API must be `uint8` RGB.
- Impossible CTC lengths fail instead of silently dropping supervision.

Meter/upload identities join related crops into groups before splitting. Saved
split membership and manifest fingerprints protect resume from changed names,
labels, or identity keys; they do not fingerprint image bytes. Keep a fresh
final benchmark out of every training and tuning stage.

## CLI reference

| Command | Purpose | Common options |
| --- | --- | --- |
| `svtrv3 train` | Train a new reconstruction model | `--data`, `--config`, `--project`, `--name`, `--epochs`, `--device` |
| `svtrv3 finetune` | Start a fresh run from a checkpoint | `--ckpt`, `--data`, `--config`, `--project` |
| `svtrv3 resume` | Continue from `last.pth` with the saved recipe | `--run`, `--data`, `--epochs`, `--reset-patience` |
| `svtrv3 val` | Evaluate a saved split | `--ckpt`, `--data`, `--split`, `--batch` |
| `svtrv3 predict` | Read crops to JSONL or CSV | `--ckpt`, `--src`, `--out`, `--format`, `--views`, `--repair-margin` |
| `svtrv3 export` | Write an inference checkpoint or ONNX bundle | `--format`, `--out`, `--parity-dir`, `--opset`, `--tol` |
| `svtrv3 info` | Inspect model/checkpoint metadata as JSON | `--ckpt` |

Compatibility aliases remain available: `export-ckpt`, `export-onnx`, and
`--resume` on the training command. Run `svtrv3 --help` or
`svtrv3 <command> --help` for the complete option set.

## Python API

Train or fine-tune:

```python
from svtrv3 import SVTR

model = SVTR()
best = model.train(
    "/path/to/meter-data",
    config="configs/reconstruction.yaml",
    project="/path/outside/repo/runs",
    name="lamps",
)

SVTR(best).finetune("/path/to/new-data", project="/path/to/runs", name="lamps-ft")
```

Stream predictions with reused weights and bounded memory:

```python
from svtrv3 import SEGMENT_NAMES, SVTR, text_to_lamps

print(SEGMENT_NAMES)          # a, b, c, d, e, f, g, dp
print(text_to_lamps("12.3"))  # three cells; the second has dp lit

with SVTR("/path/to/best.pth") as model:
    for result in model.stream("/path/to/crops", device="cpu", views="cpu"):
        print(result["text"], result["cell_lamps"], result["repairs"])
```

Export an inference checkpoint. For human-readable metadata, use
`svtrv3 info --ckpt /path/to/best.pth`.

```python
model = SVTR("/path/to/best.pth")
model.export("/path/to/lamps-inference.pth", format="checkpoint")
```

## Training recipes

| Recipe | Purpose |
| --- | --- |
| `configs/reconstruction.yaml` | Primary scratch lamp + clean-ink reconstruction |
| `configs/finetune.yaml` | Adapt reconstruction weights in a fresh run |
| `configs/scratch_reconstruction.yaml` | Small-subset diagnostic without image augmentation |
| `configs/scratch.yaml` | Compatibility name for the primary scratch recipe |
| `configs/lampctc_balanced.yaml` | Experimental independent-cell training with ON/OFF balancing |

Defaults enable `use_lamps` and `use_ink`, with positive weights and both
objectives starting at epoch one. Digital augmentation generates spatially
aligned clean/corrupted pairs. The default batch is 32 with one accumulation
step and compilation off.

These are starting settings, not guaranteed optimal settings for every dataset.
The factorized Lamp-CTC variant is experimental. Auxiliary eight-lamp
supervision plus guarded repair is the primary workflow.

### Resume semantics

Fine-tuning creates fresh optimizer, scheduler, and EMA state. Starting from an
older recognition checkpoint initializes missing lamp/ink heads while requiring
shared weights to match.

Resume restores the saved architecture and recipe, model, optimizer, scheduler,
scaler, EMA, history, and available RNG state. It does not silently upgrade an
old run to new reconstruction defaults. Use fine-tuning to change the
architecture. `--epochs` is the **target total**, not additional epochs, and
changing it changes the remaining cosine schedule. Resume requires `last.pth`.

## Inference output

JSONL is the default because compact CSV cannot preserve lamp evidence. Each
line includes the reading plus diagnostics:

```json
{
  "path": "crop_001.jpg",
  "text": "001234.5",
  "confidence": 0.91,
  "bin": "...",
  "agreement": 0.98,
  "cell_lamps": [[0.99, 0.02, 0.01, 0.98, 0.01, 0.97, 0.99, 0.01]],
  "legal_mass": [0.97],
  "legal_mass_median": 0.96,
  "repairs": [],
  "per_canvas": [{"text": "001234.5", "confidence": 0.91, "bin": "..."}]
}
```

Lamp values are predicted probabilities, not calibrated guarantees. Legal mass
indicates how much lamp evidence lies on valid digit patterns. Repair can change
a digit or insert a decimal only when the configured gates pass. Weak or
conflicting proposals retain the character digit.

New models use `decode_repair_margin: 0.5`. A digit repair requires the
independent lamp winner to agree with the fused winner, a sufficient lamp
likelihood gap, and character confidence below 0.90. Decimal insertion has its
separate confidence gates. Older checkpoints preserve their original decoder
unless explicitly overridden:

```bash
svtrv3 predict --ckpt /path/to/best.pth --src /path/to/crops \
  --out /path/to/predictions.jsonl --repair-margin 0.5
```

`model.predict(crops, repair_margin=0.5)` is the Python equivalent. Zero
requests legacy fusion.

## Exports and deployment

```bash
# Stripped PyTorch inference checkpoint
svtrv3 export --ckpt /path/to/best.pth --out /path/to/lamps-inference.pth

# ONNX bundle, one fixed-spatial graph per canvas with dynamic batch
svtrv3 export --ckpt /path/to/best.pth --format onnx \
  --out /path/to/lamps-onnx \
  --parity-dir /path/to/real-crops \
  --device cpu
```

Both formats retain the lamp head and decoding settings. Training-only ink and
semantic-guidance weights are stripped. ONNX exposes `log_probs` and
`lamp_probs`. Supplied parity crops must cover all canvas bins. Numerical and
decoded-text parity must pass before a bundle is published, and existing
destinations are never overwritten.

Manifests include hashes, preprocessing, decoder settings, and saved validation
metrics/source epoch. The same `SVTR(bundle)` interface predicts with ONNX.

## Safety and compatibility

- Checkpoint loading is restricted by default.
- `--trusted-legacy` / `trusted_legacy=True` is the only way to permit unsafe
  legacy pickle loading; never use it for an untrusted file.
- YAML and checkpoint metadata cannot grant that permission.
- `--expected-sha256` verifies checkpoint bytes or an ONNX manifest; graph
  hashes are then checked against the manifest. A hash is not an authenticity
  signature.
- `security.py` is the only permitted checkpoint-deserialization site.
- Artifact writes are atomic, run directories are locked against concurrent
  use, and new names receive numeric suffixes.
- Run directories store the effective configuration, environment/source
  fingerprints, splits, history, best/last checkpoints, status, and invocation
  attempts.

Compatibility guarantees for existing nine-view checkpoints:

- State-dict keys are stable.
- `gate.alpha_floor` and MSR bin metadata are preserved.
- Config shape and validation are preserved.
- Decoder metadata from older checkpoints is respected.
- View order, charset/blank semantics, and canvas geometry remain fixed.

Use a project folder outside this repository for private datasets, logs, and
checkpoints. See [SECURITY.md](SECURITY.md) and
[CHECKPOINTS.md](docs/CHECKPOINTS.md) for details.

## Evidence and limits

Results are reported here to prevent overclaiming:

- The existing checkpoint's lamp audit measured **73.7% complete eight-bit cell
  accuracy** using ground-truth-conditioned alignment. That is a head
  diagnostic, not deployment localization accuracy.
- Lamp fusion did not improve exact match on its 100-image test split.
- An earlier CTC-first run reached 24% exact reading accuracy; it does not
  establish quality for the new default recipe.
- A matched 60-epoch A/B run with lamps enabled in both arms showed clean exact
  match improving from 16% to 24% when ink reconstruction was added, and
  corrupted exact match from 9% to 10%, on a small split.
- On a later frozen-model benchmark of 1,000 new crops, guarded exact match was
  **16.5%**, with no aggregate gain over original fusion. Most failures had
  missing or extra digit cells, which the current digit-only repair cannot fix.
- A separate 500-image final holdout remains unevaluated.

The current priorities are cell-count learning and balanced lamp ON/OFF
supervision, not further threshold tweaking. See
[LAMP_RECONSTRUCTION.md](docs/LAMP_RECONSTRUCTION.md) and
[VALIDATION.md](docs/VALIDATION.md) for controls, defects, and limitations.

## Documentation map

| Document | Use it for |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | Model/data flow and training-only branches |
| [Lamp audit](docs/LAMP_RECONSTRUCTION.md) | Segment supervision, independent-cell path, and results |
| [Checkpoint contracts](docs/CHECKPOINTS.md) | State dict, metadata, and migration rules |
| [Validation record](docs/VALIDATION.md) | Dated evaluation runs and known defects |
| [Research basis](docs/RESEARCH.md) | Sources and what they do—and do not—validate |
| [Security](SECURITY.md) | Checkpoint policy and artifact handling |
| [Contributing](CONTRIBUTING.md) | Scope, contracts, and review expectations |

## Development

```bash
make quality    # Ruff, source contracts, Bandit, and pinned-dependency audit
make assets     # Regenerate docs/assets/pipeline.gif
uv run --frozen --extra dev python -m pytest -q
```

CI checks the lockfile, formatting, static contracts, source security, and
pinned advisories with immutable action revisions and minimal permissions.
Static checks are not a substitute for held-out model evaluation, checkpoint
compatibility tests, or CPU/GPU and ONNX parity runs.

Golden weights and datasets are private artifacts and are not downloaded
automatically. Tests that require them skip when the fixture is absent.

---

**Private/team use.** Keep customer data, credentials, private checkpoints, and
machine-specific paths out of commits and screenshots.
