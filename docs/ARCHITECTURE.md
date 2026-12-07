# Architecture

SVTRv3 reads the number on a utility-meter display from a cropped photo. This
page follows one crop through the model, then lists what is frozen.

```mermaid
flowchart TD
    A[RGB crop] --> B[Pick a canvas by aspect ratio<br/>96x240, 96x304 or 96x408]
    B --> C[Nine views of the canvas]
    C --> D[ViewGate<br/>per-pixel fusion to 3 channels]
    D --> E[Patch embedding<br/>height /4, width /4]
    E --> S1[Stage 1: local mixing]
    S1 --> S2[Stage 2: local then global mixing<br/>height /2]
    S2 --> S3[Stage 3: global mixing<br/>width /2]
    S3 --> F[Feature rearrangement<br/>2D map to a left-to-right sequence]
    F --> H1[Lamp-CTC head<br/>blank + 8 lamps per step]
    F --> H2[Character CTC head<br/>blank + 0-9 and '.']
    H1 --> O[Reading]
    H2 -.cross-check.-> O
    S3 -.training only.-> I[Ink decoder]
    F -.training only.-> G[Semantic guidance]
```

## 1. Canvas

A crop is resized to height 96 and placed on one of three fixed canvases,
chosen by its aspect ratio (width / height):

| Canvas | Aspect ratio | Size | Timesteps |
| --- | --- | --- | --- |
| short | below 2.5 | 96 x 240 | 30 |
| medium | 2.5 to 3.1 | 96 x 304 | 38 |
| long | 3.1 and above | 96 x 408 | 51 |

The network reduces width by 8, so a canvas of width `W` yields `W / 8`
timesteps. Three canvases keep padding small without resizing every crop to one
distorting shape. Batches are formed per canvas.

## 2. Nine views

A meter photo fails in a few specific ways: glare on the cover, washed-out
segments at an angle, shadows, and displays that are light-on-dark instead of
dark-on-light. A 1x1 convolution can already compute any linear mix of R, G and
B, so the extra inputs are all nonlinear or non-local:

| View | What it gives the network |
| --- | --- |
| `luma` | Plain brightness; the fallback every other view is compared to |
| `clahe` | Local contrast equalisation, for washed-out segments |
| `specular_free` | Pixel minus its channel minimum, which removes flat-spectrum glare |
| `lab_a` | Green-red chroma, for LED and backlit panels that clip in brightness |
| `ink` | Signed difference from local background, so both polarities look alike |
| `retinex` | Log image minus log blur at three scales, which removes illumination |
| `saturation` | Glare is desaturated and the panel is not: a glare mask |
| `lab_b` | Blue-yellow chroma, for amber, orange and cyan panels |
| `local_contrast` | Brightness normalised by local mean and spread, which evens out uneven contrast |

Views are computed on the padded canvas. The CPU implementation is the
reference; the GPU implementation is tested to be bit-identical to it.

## 3. ViewGate

The gate decides, per pixel, which view to believe. A small convolutional probe
scores each view at quarter resolution, a softmax across the nine views turns
the scores into weights, and a 1x1 convolution projects the weighted views to
three channels. The output is mixed with plain `luma`:

```
output = mix * learned_fusion + (1 - mix) * luma
```

`mix` is learned, with a floor that the training recipe can raise on a
schedule. The default recipe uses the fused views from the first epoch; a
warm-start recipe can begin as a plain `luma` reader and open the gate
gradually. The floor is saved in every checkpoint.

## 4. Backbone

The backbone is the SVTRv2 design: a two-convolution patch embedding followed
by three stages of mixing blocks. Each block uses one mixer:

- **Local mixing** is two grouped convolutions. It models strokes and segments.
- **Global mixing** is multi-head self-attention over every position. It models
  the whole reading: spacing, digit count, where the decimal sits.

Early blocks mix locally and later blocks globally. Between stages a strided
convolution halves the height (after stage 1) and the width (after stage 2).
For `base`:

| Part | Blocks | Width | Feature map on the medium canvas |
| --- | --- | --- | --- |
| Patch embedding | 2 convolutions | 96 | 24 x 76 |
| Stage 1 | 3 local | 96 | 24 x 76 |
| Stage 2 | 3 local, 3 global | 192 | 12 x 76 |
| Stage 3 | 3 global | 384 | 12 x 38 |

## 5. Feature rearrangement

The final feature map is still two-dimensional (12 rows). The feature
rearrangement module first lets every row attend along its length, then uses a
learned query to pick, for each column, the rows that matter. The result is
one feature vector per horizontal position: a left-to-right sequence of 30, 38
or 51 steps.

## 6. Reading heads

Both heads are trained with CTC, which learns the alignment between timesteps
and characters from the label alone.

**Lamp-CTC head (default reader).** A seven-segment digit is seven bars
(`a` to `g`) plus a decimal point: eight lamps. At each timestep the head
outputs nine numbers: one for "blank" and one per lamp. These define a
distribution over blank plus all 256 lamp patterns, so standard CTC applies.
Decoding keeps only the patterns that are real digits, with the decimal point
carried as the eighth lamp of the digit before it. Lamp targets are derived
from the ordinary digit label; no segment annotation is needed.

**Character CTC head.** Twelve classes per timestep: blank, `0` to `9`, and
`.`. It is trained alongside the lamp head, shapes the shared features, and is
returned with every prediction as `char_ctc`: a second opinion. A reading on
which the two heads disagree deserves review.

A depthwise convolution over five timesteps precedes the lamp head, because
the left and right bars of one digit sit several timesteps apart.

**Auxiliary mode.** `lamp_mode: aux` is the alternative arrangement: the
character head reads, and an eight-lamp head repairs low-margin digits.

## 7. Training-only parts

Two modules exist only during training and are removed on export:

- **Ink decoder.** Reconstructs a clean stroke map of the un-augmented crop
  from the stage-3 features, which forces the backbone to keep track of where
  strokes are under glare and blur.
- **Semantic guidance.** Predicts each character from its left and right
  neighbours and the visual sequence, teaching the features about context.

The loss is a weighted sum: character CTC, Lamp-CTC, ink reconstruction, an
alignment term, and semantic guidance, each with its own warm-up.

## 8. Model sizes

Every size is the same network at a different width and depth.

| Model | Widths | Blocks per stage | Training params | Inference params |
| --- | --- | --- | --- | --- |
| nano | 64, 128, 192 | 2, 3, 2 | 4.5M | 3.1M |
| small | 64, 128, 256 | 3, 6, 3 | 8.7M | 6.4M |
| base | 96, 192, 384 | 3, 6, 3 | 18.7M | 13.7M |
| medium | 128, 256, 384 | 3, 6, 6 | 26.7M | 21.7M |
| large | 128, 256, 512 | 6, 6, 6 | 42.9M | 34.1M |
| xlarge | 160, 320, 640 | 6, 8, 6 | 68.7M | 55.1M |

`base` is the reference size and the default. The registry lives in
`svtrv3/models/variants.py`.

## 9. What is frozen

The architecture is frozen as of version 2.0.0. These are fixed:

- the nine views and their arithmetic;
- the three canvases and the width stride of 8;
- the layer layout of all six sizes, including every parameter name;
- the 12-class character set and the 9-output lamp head;
- the checkpoint format (see [CHECKPOINTS.md](CHECKPOINTS.md)).

`tests/test_engine.py` holds a digest of every tensor name and shape for each
size and fails if any of them changes. Training recipes, data and decoding
thresholds are not frozen: accuracy can still improve through data and
training without touching the network.

## Code map

| Folder | Contents |
| --- | --- |
| `svtrv3/models/` | `network.py` (ViewGate, SVTRv3Net), `backbone.py`, `heads.py`, `variants.py` |
| `svtrv3/imaging/` | The nine views (CPU and GPU), canvas fitting, augmentation, image loading |
| `svtrv3/decoding/` | CTC and Lamp-CTC decoders, seven-segment tables, label codec |
| `svtrv3/losses/` | Recognition, lamp, ink and alignment losses |
| `svtrv3/data/` | Manifest parsing, meter-grouped splits, per-canvas batching |
| `svtrv3/engine/` | Trainer, evaluation, prediction, export, checkpoints, progress, checks |
| `svtrv3/cli/` | Command-line parser and commands |
| `svtrv3/utils/` | Safe checkpoint loading, atomic file writes, result types |

See also [research sources](RESEARCH.md).
