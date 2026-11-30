# Lamp reconstruction audit — 30 November 2026

## Independent-cell training upgrade

`configs/lampctc_balanced.yaml` is an experimental scratch recipe. It uses the
existing independent blank + eight-lamp head, so cell count is no longer fixed
by character CTC decoding. Ink reconstruction remains active. Character CTC is
still supervised, but lamp alignment and inference use the lamp sequence itself.

`lamp_balance: true` fits eight OFF/ON weight pairs from **only the training
split**, caps inverse frequencies before normalizing each lamp to unit expected
weight, and saves them in the recipe/checkpoints. Resume restores those weights;
it does not fit them again. Absent states receive neutral weights. Weighted loss
is the expectation over aligned cells, with state weights applied before label
smoothing. Existing recipes/checkpoints retain unweighted behavior.

In auxiliary mode this replaces the original lamp BCE. In independent CTC mode
it adds `lamp_balance_weight` (default 0.1) times a balanced posterior-aligned
BCE regularizer to normalized pattern CTC;
this is a combined objective change, not a pure weighting-only ablation. It can
change probability calibration and must be checked on validation data.

Impossible repeated-cell targets now fail explicitly instead of becoming zero
loss through `zero_infinity`. Numerical tests cover independent repeated digits,
decimals, normalized pattern probabilities, state gradients, and independence
from character predictions. These checks do not establish unseen-data accuracy.

Start this architecture as a new run. An auxiliary-head checkpoint cannot be
resumed as an independent-head checkpoint. `backbone_ckpt` is an explicit
name/shape-matched warm start with a fresh lamp-CTC head; `init_ckpt` remains strict
about head compatibility. Keep the registered sealed holdout out of training,
validation, calibration, and diagnostic memorization.

## Earlier auxiliary-head audit

This records the earlier focused audit. Lamp and clean-ink reconstruction are
now the repository defaults; see [the primary architecture](ARCHITECTURE.md).
The measurements below describe the audited checkpoint, not newly trained defaults.

The auxiliary lamp branch executes correctly and learns segment states. Its
contribution to final reading accuracy remains limited on the current checkpoint.
This audit changes only lamp code, boundary checks, tests and this documentation;
it does not train a new recognition model or change training recipes.

## What the branch does

`segments.py` derives eight binary targets from each digit cell: segments a–g
and a decimal-point bit. `char_to_cell` folds a CTC decimal character into the
preceding digit's cell. `align.py` infers label-constrained CTC occupancies;
`LampLoss` supervises per-timestep lamp logits using those detached occupancies.
`LampHead` adds temporal context and predicts the eight logits. `RepairDecoder`
combines pooled lamp likelihoods with character scores and gates decimal insertion
using legal-pattern mass and decimal confidence.

This predicts segment states. Pixel-level clean-ink reconstruction is a separate
optional branch and was not changed in this audit. Missing strokes are not
guaranteed recoverable: recovery depends on learned evidence and ambiguity.

## Measured behavior

Using the existing epoch-47 CTC-first checkpoint, on 100 test crops containing
495 labeled cells:

| Lamp measurement | Result |
| --- | --- |
| All eight bits correct for a cell | 73.74% |
| Digit reconstructed from lamp likelihoods | 78.59% |
| Decimal-bit precision / recall at 0.5 | 64.52% / 62.50% |

These cell measurements use **ground-truth-conditioned CTC alignment**. They
diagnose the head; they are not independent localization or deployment accuracy.
Without ground truth at inference, plain CTC and lamp fusion both achieve 24%
exact reading accuracy on these 100 crops. FP32 CER changes from 0.3169 to 0.3226
with fusion. Fusion changes 14 readings but neither fixes nor breaks a whole
exact reading in this test set. Validation shows 28% to 30% exact, with two whole
readings fixed and none broken, while CER slightly worsens.

Consequently, the head learns useful patterns, but this checkpoint does not show
a test-set exact-match benefit from lamp repair. Decimal calibration and repair
decisions need further validation before a reliable recovery claim.

## Confirmed fixes

- Zero cell slots now produce a differentiable zero loss instead of a matrix
  multiplication shape error. Invalid cell lengths and tensor shapes fail early.
- Loss smoothing must be finite and in [0, 1]; posterior sharpening must be finite
  and positive. Negative sharpening previously turned zero occupancies infinite.
- Temporal lamp kernels must be positive odd integers; even kernels previously
  changed sequence length and failed during the residual addition.
- `repair(..., min_margin=...)` now enforces the requested margin. Previously,
  completely ambiguous 0.5 probabilities returned margin zero even when a margin
  of one was requested. Insufficient margin raises `ValueError`; the default
  zero threshold keeps existing behavior. Invalid probability vectors fail early.

Default lamp-head tensor names/shapes, normal loss values and checkpoint outputs
are preserved. The trained checkpoint digest and its 100 prediction texts and
confidences were checked against the earlier saved results.

## Checks

- Independent exhaustive path enumeration: 40 numerical cases covering repeats,
  empty labels, shortened inputs and posterior/Viterbi occupancies.
- 60 focused lamp tests, including all 20 digit/decimal patterns, decimal-cell
  mapping, gradient detachment and the repaired boundary conditions.
- Nine real CUDA BF16 forward/backward checks: all three canvases in posterior,
  Viterbi and uniform modes, with finite nonzero gradients in trunk, temporal
  convolution and lamp output. Lamp logits remain FP32.
- Full CPU regression suite: 100 passed, three explicit skips. Ruff, source
  contracts and Bandit passed under the repository's documented policy.

Detailed evidence is outside the repository at
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/lamp-audit-20261130-143004/REPORT.md`.
No new occlusion/glare benchmark, independent fresh test set, lamp-only CTC
training, or production quality certification is claimed.
