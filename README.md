<h1 align="center">SVTRv3</h1>

<p align="center">
  <b>Meter reading engine.</b> Reads the number on a utility-meter display from a cropped photo.<br>
  Train, measure, read and export from one package, on GPU or CPU, in six sizes.
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.10+" src="https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/lourdu-raju/svtrv3/actions/workflows/quality.yml"><img alt="Quality" src="https://github.com/lourdu-raju/svtrv3/actions/workflows/quality.yml/badge.svg"></a>
  <a href="docs/ARCHITECTURE.md#9-what-is-frozen"><img alt="Architecture frozen at v2.0.0" src="https://img.shields.io/badge/architecture-frozen%20v2.0.0-0a7d5a"></a>
  <img alt="Six model sizes" src="https://img.shields.io/badge/sizes-nano%20%E2%86%92%20xlarge-4fd1c5">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-the-model-works">How it works</a> ·
  <a href="#model-sizes">Model sizes</a> ·
  <a href="#command-line">Command line</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#scope-and-limits">Scope</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

<p align="center">
  <img src="docs/assets/pipeline.gif" alt="One meter crop travelling through SVTRv3: canvas selection, nine views, the ViewGate, the three-stage backbone, the Lamp-CTC head lighting segments over time, and the final reading confirmed by the character head" width="100%">
</p>

<p align="center"><sub>Research and development by <b>Lourdu Raju</b></sub></p>

## Highlights

<table>
<tr>
<td width="33%" valign="top">

**Reads lamps, not just characters**

A seven-segment digit is eight lamps. The main head predicts the lamps
directly; a second character head cross-checks every reading.

</td>
<td width="33%" valign="top">

**Nine views against glare**

Each crop is expanded into nine views that counter glare, washout and shadow,
then fused per pixel by a learned gate.

</td>
<td width="33%" valign="top">

**Six sizes, one command**

`nano` to `xlarge`, 3M to 55M parameters, 2 ms to 8 ms per image on a GPU.
Pick one with `--model`.

</td>
</tr>
<tr>
<td valign="top">

**GPU, CPU, DGX Spark**

The same commands run on CUDA, on unified-memory machines and on plain CPUs,
with a memory check before training starts.

</td>
<td valign="top">

**You can see it working**

Live loss, accuracy, speed and memory on every long command, as a bar on a
terminal or timed lines in a log.

</td>
<td valign="top">

**Frozen and repeatable**

The architecture is locked by a test. Runs resume exactly, splits keep each
meter in one set, checkpoints load safely.

</td>
</tr>
</table>

## Install

Linux, Python 3.10 or newer, PyTorch 2.10 or newer.

```bash
uv sync
```

or, with pip:

```bash
pip install -e .
```

ONNX export needs two extra packages:

```bash
pip install -e ".[export]"
```

Then confirm the machine is ready:

```bash
svtrv3 check
```

## Quick start

```bash
# 1. Verify the machine and audit the dataset
svtrv3 check --data /path/to/dataset

# 2. Train (base size, Lamp-CTC head); add --dry-run first to check the plan
svtrv3 train --data /path/to/dataset --name first

#    From another terminal: follow it, or continue it if it was interrupted
svtrv3 status --run first --watch 60
svtrv3 resume --run first

# 3. Measure it on the held-out test split
svtrv3 test --run first

# 4. Read new crops
svtrv3 predict --ckpt runs/first/best.pth --src /path/to/crops --out readings.jsonl

# 5. Strip training-only weights for deployment
svtrv3 export --ckpt runs/first/best.pth --out svtrv3-base.pth
```

To adapt an existing checkpoint instead of starting from scratch:

```bash
svtrv3 finetune --ckpt best.pth --data /path/to/dataset --config configs/finetune.yaml
```

## How the model works

```mermaid
flowchart LR
    A[Meter crop] --> B[Canvas<br/>96 px high]
    B --> C[Nine views]
    C --> D[ViewGate]
    D --> E[SVTR backbone<br/>3 stages]
    E --> F[Feature<br/>rearrangement]
    F --> G[Lamp-CTC head]
    F --> H[Character CTC head]
    G --> I[Reading]
    H -.cross-check.-> I
```

1. **Canvas.** The crop is resized to 96 pixels high and placed on one of three
   canvases (240, 304 or 408 pixels wide) chosen by its aspect ratio.
2. **Nine views.** Besides brightness, the model receives eight nonlinear views
   of the same canvas: local contrast, glare-removed, two colour-opponent
   channels, ink map, retinex, saturation and normalised contrast. Each one
   counters a specific failure such as cover glare or a washed-out segment.
3. **ViewGate.** A small network scores each view at every pixel and blends
   them into the three channels the backbone expects.
4. **Backbone.** Three stages of SVTR blocks. Early blocks use grouped
   convolutions to model strokes; later blocks use self-attention to model the
   whole reading. Width shrinks by 8 overall, so a 304-pixel canvas becomes 38
   positions.
5. **Feature rearrangement.** The two-dimensional feature map is turned into a
   left-to-right sequence, one vector per position.
6. **Reading heads.** The Lamp-CTC head outputs "blank" plus eight lamp states
   per position; decoding keeps only lamp patterns that are real digits, with
   the decimal point as the eighth lamp of the digit before it. The character
   head outputs blank, `0` to `9` and `.` and is returned alongside as a second
   opinion.
7. **Training only.** An ink decoder reconstructs a clean stroke map and a
   semantic-guidance module predicts characters from their neighbours. Both
   improve the shared features and are removed on export.

Lamp targets come from the ordinary digit label. No segment annotation is
needed. The full walk-through is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Model sizes

| Model | Widths | Blocks per stage | Inference params | GPU ms / image | CPU ms / image |
| --- | --- | --- | --- | --- | --- |
| `nano` | 64, 128, 192 | 2, 3, 2 | 3.1M | 2.1 | 38 |
| `small` | 64, 128, 256 | 3, 6, 3 | 6.4M | 3.0 | 68 |
| `base` | 96, 192, 384 | 3, 6, 3 | 13.7M | 3.4 | 96 |
| `medium` | 128, 256, 384 | 3, 6, 6 | 21.7M | 4.4 | 139 |
| `large` | 128, 256, 512 | 6, 6, 6 | 34.1M | 6.0 | 183 |
| `xlarge` | 160, 320, 640 | 6, 8, 6 | 55.1M | 7.8 | 247 |

Speeds are the model forward pass at batch 1, averaged over the three
canvases, on an NVIDIA GB10 (DGX Spark) with mixed precision and on its
20-core Arm CPU in fp32. Measure your own machine with `svtrv3 benchmark
--model all`.

`base` is the reference size and the default. All six sizes build, train,
resume, export and read through the same commands.

## Dataset format

```
dataset/
  images/
    1001234567_a.jpg
    1001234567_b.jpg
  labels.txt
```

`labels.txt` has one line per image: the file name, a tab, and the reading.

```
1001234567_a.jpg	004208.1
1001234567_b.jpg	0061160
```

Readings contain digits and at most one decimal point. Rows with any other
label are skipped and counted, and a reading that starts with the decimal
point stops training with an error. Keep leading zeros exactly as shown on the
display. Photos of the same meter are grouped by the
consumer or meter number in the file name and always land in the same split,
so validation never scores a near-duplicate of a training image.

`svtrv3 check --data dataset` audits the folder before you train. It reports
usable rows, digit counts and decimal coverage, and separates two kinds of
finding:

| Severity | Findings |
| --- | --- |
| Errors (exit code 1) | Missing `labels.txt` or `images/`, duplicate rows, one image with two labels, paths outside `images/`, unreadable images, fewer than three meters |
| Warnings | Malformed rows, invalid labels, missing images, images with no label, very small images, too few samples, no decimal points, rare digit counts |

Add `--deep` to decode every image fully instead of reading headers, which
also catches truncated files.

Real meter data is lopsided: most readings have six digits and start with
zero. `--set balance=true` draws rare digit counts, decimal readings and
non-zero starts more often during training, and stops one repeated reading
such as `000000` from dominating. No image is removed and the epoch length is
unchanged. `balance_power` sets the strength: 0 keeps the data as collected,
1 draws every kind of reading equally often (default 0.5).

## Command line

`svtrv3 --help` lists the commands and `svtrv3 <command> --help` documents
every option. Commands that use a model accept `--device` and `--progress`.

Wherever a command takes a run, `--run` accepts a folder (`runs/first`), a
name inside `--project` (`first`), or `latest` for the most recent one.
Commands that need weights take either `--ckpt FILE` or `--run RUN`, which
means that run's `best.pth`.

| Command | Purpose |
| --- | --- |
| `train` | Train a new model |
| `finetune` | Start a new run from a trained checkpoint |
| `resume` | Continue an interrupted run exactly where it stopped |
| `val`, `test` | Measure a checkpoint on a dataset split (two names, one command) |
| `runs` | List the runs in a folder with their state and best result |
| `status` | Show one run's progress, best epoch and time left; `--watch` follows it |
| `config` | Print or save the full recipe a training command would use |
| `predict` | Read crops into a JSONL or CSV file |
| `export` | Write an inference checkpoint or an ONNX bundle |
| `info` | Describe a checkpoint or a model size |
| `models` | List the six sizes |
| `check` | Verify the environment, a dataset, a checkpoint |
| `benchmark` | Measure reading speed on this machine |

<details>
<summary><b><code>train</code></b> — train a new model</summary>

```bash
svtrv3 train --data DATA --model small --epochs 60 --batch 64 --lr 3e-4 --name small-60
```

| Option | Meaning |
| --- | --- |
| `--model` | `nano`, `small`, `base`, `medium`, `large` or `xlarge` |
| `--config` | YAML recipe; command-line options override it |
| `--project`, `--name` | Output goes to `PROJECT/NAME` (default `runs/exp`) |
| `--epochs`, `--batch`, `--accum-steps`, `--lr`, `--workers`, `--seed` | Common recipe values |
| `--patience`, `--min-epochs` | Early stopping: epochs without a new best, and the earliest epoch it may stop |
| `--splits DIR` | Use your own `train.txt`, `val.txt`, `test.txt` (one image name per line) |
| `--balance` / `--no-balance` | Draw rare reading shapes more often |
| `--dry-run` | Check the recipe, dataset and splits, print the plan, train nothing |
| `--amp` / `--no-amp` | Mixed precision on CUDA |
| `--compile` | `torch.compile` the training forward pass |
| `--init-ckpt`, `--backbone-ckpt` | Start from existing weights |
| `--allow-busy-gpu` | Train even when another process holds over 1 GiB on the GPU |
| `--set KEY=VALUE` | Set any recipe key, repeatable: `--set patience=10 --set lamp_weight=0.2` |

A run directory contains `best.pth`, `last.pth`, `config.json`, `history.json`,
`splits/`, `status.json`, `environment.json` and, when a test split exists,
`test.json`.

`--dry-run` reads the dataset, builds or validates the splits and prints the
run folder, image counts, device and schedule. It writes nothing, so it is the
quick way to catch a wrong path or a bad split file before a long run.

</details>

<details>
<summary><b><code>finetune</code></b> — start a new run from a trained checkpoint</summary>

```bash
svtrv3 finetune --ckpt best.pth --data NEW_DATA --config configs/finetune.yaml --name adapted
```

Takes the same options as `train` except the ones that choose weights, and
`--run RUN` in place of `--ckpt` to start from a run's `best.pth`. The model
size and lamp-head type always come from the checkpoint.

</details>

<details>
<summary><b><code>resume</code></b> — continue an interrupted run</summary>

```bash
svtrv3 resume --run runs/small-60
svtrv3 resume --run runs/small-60 --epochs 90
svtrv3 resume --run latest --dry-run
```

Restores weights, optimizer, schedule, moving average, random state and the
saved recipe. `--epochs` is the new total, not an addition. Only run controls
can change on resume; a different recipe is a fine-tune. `--dry-run` checks
that the run can continue and prints where it would pick up.

</details>

<details>
<summary><b><code>val</code>, <code>test</code></b> — measure a checkpoint</summary>

```bash
svtrv3 val --ckpt best.pth --data DATA --split test --out metrics.json
svtrv3 test --run small-60
```

With `--run`, the checkpoint is that run's `best.pth` and the dataset is the
one the run trained on, so `--data` is only needed for a different dataset.

`--split` is `train`, `val`, `test` (the run's saved split) or `all` (every
labelled image, for an independent dataset).

After the accuracy table, `val` prints a confidence report measured on that
split: the expected calibration error, and for each target accuracy (90, 95,
98, 99%) the confidence threshold that reaches it and the share of readings it
accepts. Use it to pick a review threshold for your own data. With the
Lamp-CTC head it also reports how often both heads agree and the accuracy in
each case. `--json` and `--out` carry the full report under `confidence`.

</details>

<details>
<summary><b><code>runs, status</code></b> — see what your runs are doing</summary>

```bash
svtrv3 runs
svtrv3 status --run small-60
svtrv3 status --run latest --watch 60
```

`runs` lists every run in `--project` (default `runs`): state, epoch, best
validation exact match and test result. `status` shows one run in detail: the
best epoch, epochs since then against the patience, speed, an estimate of the
training time left, the last epochs, and the `resume` command when the run can
be continued. A run whose process died without a record shows as `stopped`.
`--watch SECONDS` prints each new epoch until the run ends; Ctrl-C stops the
watching, never the training. Both commands only read the run's files and
accept `--json`.

</details>

<details>
<summary><b><code>config</code></b> — print the recipe a command would use</summary>

```bash
svtrv3 config --model small --epochs 60 --balance
svtrv3 config --finetune --out my-finetune.yaml
```

Prints every recipe key with its final value after defaults, `--config` and
the command-line options are applied. `--out` saves it as a YAML file to edit
and pass back with `--config`.

</details>

<details>
<summary><b><code>predict</code></b> — read crops</summary>

```bash
svtrv3 predict --ckpt best.pth --src CROPS --out readings.jsonl
svtrv3 predict --ckpt best.pth --src CROPS --out readings.csv --format csv --canvases 2
```

`--ckpt` may also be an exported ONNX folder. `--canvases 2` reads each crop on
a second canvas and reports agreement. `--dot-bias` adjusts how readily a
decimal point is emitted.

A corrupt or empty image does not stop the run: its row is written with an
`error` entry (JSONL) or `unreadable` (CSV), the count is reported at the end,
and the rest are read. `--strict` stops at the first unreadable file instead.
A crop smaller than 8 x 16 pixels is not read: its row has empty text and a
`warning` entry (JSONL) or `too_small` (CSV).
The command fails if the folder has no images or none could be read.

</details>

<details>
<summary><b><code>export</code></b> — write an inference checkpoint or ONNX bundle</summary>

```bash
svtrv3 export --ckpt best.pth --out svtrv3-base.pth
svtrv3 export --ckpt best.pth --out onnx/ --format onnx --parity-dir CROPS
```

</details>

<details>
<summary><b><code>info, models, check, benchmark</code></b> — inspect and measure</summary>

```bash
svtrv3 info --ckpt best.pth
svtrv3 models
svtrv3 check --data DATA --ckpt best.pth
svtrv3 check --data DATA --deep
svtrv3 benchmark --model all --device cpu
```

Each of these accepts `--json` for machine-readable output.

</details>

## Reading the progress output

Training prints a header, a live line per epoch, and a row when the epoch ends:

```
  SVTRv3-base  |  Lamp-CTC  |  18.7M params (13.7M at inference)  |  9 views
  device: cuda:0 (NVIDIA GB10, 92.8 of 121.7 GiB free)  |  mixed precision: bf16
  data:   /data/meters  |  images {'train': 80000, 'val': 10000, 'test': 10000}
  recipe: epochs 100  batch 32  lr 1.0e-04  workers 4
  output: runs/exp

  train 3/100:  48%|████████▋         | 1203/2500 [02:10<03:07, 9.2batch/s], loss 1.84  ctc 0.9312  lamp 3.1  ink 0.4127  lr 1.00e-04  img/s 295  gpu 3.5G
```

| Live value | Meaning |
| --- | --- |
| `loss` | Running mean of the total training loss this epoch |
| `ctc`, `lamp`, `ink`, `sgm` | Running means of each loss term (shown once active) |
| `lr` | Current learning rate |
| `img/s` | Training throughput |
| `gpu` | Peak GPU memory used by this process |
| `skipped` | Batches dropped because the loss was not finite |
| `exact` (validation bar) | Running exact-match accuracy |

The epoch table adds validation `Exact` (whole reading correct), `Digits`
(correct ignoring the decimal point), `CER`, `Blank` (share of empty readings),
`Gate`, `LR`, `img/s`, `Time`, and `P` (epochs since the last improvement). A
`*` marks a new best checkpoint.

**Is it working?** In a healthy run, `loss` falls within the first epoch,
`Blank` drops from 100% within the first few epochs, and `Exact` then climbs.
`Blank` stuck at 100% means the model has not started reading: check the
labels, the learning rate and the number of epochs.

When output is not a terminal (a log file, `nohup`, a job scheduler), the bar
is replaced by one line every 30 seconds with the same values. Force a mode
with `--progress bar|plain|off` or the `SVTRV3_PROGRESS` environment variable.

## Python API

```python
from svtrv3 import SVTR

# Train
best = SVTR().train("/path/to/dataset", model="small", epochs=60, name="small-60")

# Fine-tune
best = SVTR("best.pth").finetune("/path/to/new_data", config="configs/finetune.yaml")

# Evaluate
metrics = SVTR(best).val("/path/to/dataset", split="test")
print(metrics["exact"], metrics["cer"])

# Read crops: a folder, a file, an RGB array, or an iterable of arrays
with SVTR(best) as model:
    for result in model.stream("/path/to/crops", batch=64):
        print(result["path"], result["text"], result["confidence"])

# Export
SVTR(best).export("svtrv3-small.pth")
```

Lower-level pieces are importable too:

```python
from svtrv3 import VARIANTS, build_model

net = build_model("nano", train_heads=False).eval()
outputs = net.predict(views)          # views: (batch, 9, 96, width) float32
```

Training accepts `callbacks`: functions called with an `Event` at `run_start`,
`epoch_end`, `run_end` and `run_error`.

## Recipes

A recipe is a YAML file of training settings. Anything it omits takes the
default from `svtrv3/config.py`.

| Recipe | Use |
| --- | --- |
| [`configs/train.yaml`](configs/train.yaml) | Train from scratch; documents the main settings |
| [`configs/finetune.yaml`](configs/finetune.yaml) | Adapt a checkpoint to new data |
| [`configs/transfer.yaml`](configs/transfer.yaml) | Start a Lamp-CTC model from an auxiliary-head checkpoint |
| [`configs/auxiliary.yaml`](configs/auxiliary.yaml) | Train the alternative auxiliary-lamp head |

Precedence is defaults, then the recipe, then command-line options.

## Prediction output

JSONL, one object per crop:

```json
{
  "path": "/crops/1001234567_a.jpg",
  "text": "004208.1",
  "confidence": 0.705,
  "char_confidences": [0.9996, 0.9994, 0.9997, 0.9925, 0.9978, 0.7049, 0.9997],
  "legal_share": [1.0, 1.0, 1.0, 1.0, 0.9976, 1.0, 1.0],
  "char_ctc": {"text": "004208.1", "confidence": 0.621, "char_confidences": ["..."]},
  "bin": "long",
  "agreement": 1.0
}
```

| Field | Meaning |
| --- | --- |
| `text` | The reading from the Lamp-CTC head |
| `confidence` | The lowest per-digit confidence |
| `char_confidences` | Confidence of each digit cell |
| `legal_share` | Per cell, how much probability sits on real digit patterns |
| `char_ctc` | The character head's independent reading |
| `bin` | Canvas used: `short`, `medium` or `long` |
| `agreement` | Share of canvases that agreed (with `--canvases` above 1) |
| `error` | Present only when the file could not be read; `text` is then empty |
| `warning` | Present only when the crop was too small to read; `text` is then empty |

The character head is a second opinion: a reading where `text` and
`char_ctc.text` differ deserves review. Confidences are model scores, not
calibrated probabilities; `svtrv3 val` measures the threshold to use on your
data.

Arrays passed to the Python API must be `uint8` RGB of shape `H x W x 3`.
Greyscale, RGBA, float and stacked 4-D arrays are rejected with a message that
names the fix.

## Devices

| Device | Training | Inference | Notes |
| --- | --- | --- | --- |
| CUDA GPU | Yes | Yes | Mixed precision (bf16, or fp16 where bf16 is unsupported) |
| DGX Spark / unified memory | Yes | Yes | Memory pre-flight uses free system memory |
| CPU | Yes | Yes | fp32; training is slow, intended for small sizes and testing |

`--device auto` (the default) uses CUDA when present and the CPU otherwise.
`--device cuda:1` selects a specific GPU. One run uses one device.

Before training on a GPU, a pre-flight check measures two small batches and
refuses a batch size that would not fit, reporting the largest that does. On
unified-memory machines an oversized batch would otherwise end the process
without an error message.

## Export

- **Inference checkpoint** (`--format checkpoint`): the selected weights without
  the training-only heads, plus the model description and provenance. This is
  what `predict` and a serving process load.
- **ONNX bundle** (`--format onnx`): one graph per canvas and a manifest. View
  building and decoding stay outside the graph; `svtrv3 predict --ckpt onnx/`
  runs the bundle with the same decoder. Export compares ONNX and PyTorch
  outputs and fails above `--tol`.

Formats and compatibility rules are in [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md).

## Scope and limits

- **What it reads.** Digits and at most one decimal point, on seven-segment
  and similar meter displays.
- **One crop per reading.** The engine does not locate the display in a photo;
  it expects a crop of the display.
- **Orientation.** Crops must be upright; a rotated crop is not detected.
- **Size.** Crops below 8 x 16 pixels are returned unread with a warning.
- **Confidences.** They are model scores, not calibrated probabilities. Run
  `svtrv3 val` on labelled data to get review thresholds.
- **ONNX.** Export and ONNX inference need the `export` extra
  (`pip install -e ".[export]"`).

## Frozen architecture

The network is frozen at version 2.0.0: the nine views, the three canvases, the
layer layout and parameter names of all six sizes, the output classes, and the
checkpoint format. A test holds a digest of every tensor name and shape per
size and fails on any change, so a checkpoint saved today keeps loading.

Training recipes, data and decoding thresholds are not frozen. Accuracy can
keep improving without touching the model.

## Repository layout

```
src/svtrv3/
  api.py          SVTR: the Python entry point
  config.py       training recipe, canvases, character set
  cli/            command-line parser and commands
  models/         network, backbone, heads, the six sizes
  imaging/        nine views (CPU and GPU), canvas fitting, augmentation
  decoding/       CTC and Lamp-CTC decoders, seven-segment tables
  losses/         recognition, lamp, ink and alignment losses
  data/           manifest, meter-grouped splits, per-canvas batching
  engine/         trainer, evaluation, prediction, export, progress, checks
  utils/          safe checkpoint loading, atomic writes, result types
configs/          training recipes
docs/             architecture, checkpoint contracts, research notes
tests/            test suite
tools/            static contract check, README animation
```

## Development

```bash
make quality                        # lint, format check, security scan, contracts
PYTHONPATH=src python -m pytest     # full suite, including CPU end-to-end runs
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

---

<p align="center">Research and development by <b>Lourdu Raju</b><br><sub>Proprietary. All rights reserved.</sub></p>
