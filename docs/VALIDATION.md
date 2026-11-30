# Validation record — 30 November 2026

## Frozen-model fresh benchmark and failure audit

The guarded model was frozen before selecting 1,000 new corpus images, excluding
known prior image names and their full-corpus meter/upload identity components.
Byte/pixel equality and conservative perceptual similarity screens were applied.
This excluded 1,635 source-family images from the old experiment and rejected
one additional possible near-duplicate. The new set contains 285 decimal labels.
Filename-based identity rules and similarity screens are not proof of physical
meter independence when identifiers are missing.

| FP32 source-label metric, 1,000 new crops | Character-only | Original fusion | Guarded fusion |
| --- | --- | --- | --- |
| Exact match | 16.6% | 16.5% | 16.5% |
| CER | 0.3587 | 0.3611 | 0.3605 |
| Whole readings fixed / broken against character-only | 0 / 0 | 5 / 6 | 4 / 5 |

The guarded exact-match group-bootstrap interval is approximately 14.2–18.8%.
The guard-minus-original interval spans about -0.3 to +0.3 percentage points.
The earlier small-test gain did not generalize into an aggregate gain here.
No thresholds, weights or checkpoints were selected using this benchmark.

Of 835 failed readings, 536 contain too few digits, 53 too many, and 26 have no
digit output: **615 failures involve digit count**. The current auxiliary repair
decoder scores existing CTC runs and cannot add/remove digit cells. The remaining
categories are 177 same-length digit errors and 43 decimal-only errors. Crop and
annotation quality can also affect these counts; not every failure is attributed
to alignment alone.

Ground-truth-conditioned lamp diagnostics cover 5,021 cells: complete eight-bit
accuracy 57.12%, legal-digit accuracy 63.93%. False-lit rates on truly off segments
are 52.96% for a, 63.25% for b, and 87.55% for c. Original training-label statistics
independently show c lit in 91.41% of 3,995 training cells. This is consistent with
state imbalance/weak visual evidence; it does not establish the cause by itself.
Any candidate loss weights were calculated from those 800 training images only
and have not been applied or tuned against the fresh benchmark.

Sixty selection-biased crops received assistant visual condition review before
inference; 940 remain unreviewed. Proxy brightness/contrast tags are not human
glare/fade annotations. Two visual transcriptions remain uncertain and need human
adjudication; source labels were not changed and are not declared wrong.

A separate 500-image final holdout was then selected with no known identity,
exact-image or screened near-duplicate overlap. It has not been evaluated by the
model or visually reviewed. Together, audit/final-holdout registries exclude
1,955 related source images from future training; future pools still need content
duplicate screening. No new training or algorithm changes occurred in this phase.
The detailed audit is at
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/fresh-benchmark-20261130-154414/REPORT.md`.

## Guarded repair and validation-only calibration

The fused digit can no longer override the character digit under the new guard
unless the independent lamp winner agrees and its likelihood gap meets the
configured margin. Character confidence at or above 0.90 is protected. Default
margin is 0.5 for new models; older checkpoints retain zero unless explicitly
overridden or exported with updated decoder configuration.

The demonstrated `0.94` failure is now retained as `0.94`, while the useful
`002533` to `002933` correction remains. On the reused 100-image test split,
the fixed default guard changes clean exact from 24% to 25%, corruption exact
from 10% to 11%, and broken whole readings from 1/2 to 0/1 respectively.
These are test-informed repair diagnostics, not a fresh unbiased benchmark.

A separate 36-setting search used validation clean/corrupted crops only and froze
its choice before test evaluation. It selected weight 0.15, margin 1.5 and decimal
threshold 0.95. That conservative variant scores 24%/12% on clean/corrupted test
crops with no broken whole readings, but also misses the helpful repair example.
This tradeoff remains explicit; calibration has not solved weak model accuracy.

The CPU suite passed **122 tests, 3 skipped**. Guarded and calibrated inference
checkpoints reload identically, keep all recognition weights unchanged, and
export all three ONNX graphs with parity error below 8.59e-6 and no text
mismatches on 100 crops each. API/CLI runtime overrides, same-instance reader
cache refresh, old ONNX compatibility, and contradictory metadata rejection were
checked. Evidence is at
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/repair-calibration-20261130-153434/REPORT.md`.

## Matched lamp / lamp-plus-ink A/B comparison

Both arms kept lamp supervision enabled. A disabled only the ink head/loss; B
enabled clean-ink reconstruction at weight 0.10. Each trained 60 epochs on the
same 800/100/100 split, with digital augmentation, 281 identical shared initial
tensors, matched first-epoch RNG, and the same loss schedules. Both interrupted
after epoch 30, resumed, and completed 1,560 optimizer steps without skipped
non-finite batches. Validation selected epoch 60 in both arms.

| FP32 test metric, 100 crops | A: lamps | B: lamps + ink |
| --- | --- | --- |
| Clean exact match | 16% | 24% |
| Clean CER | 0.4345 | 0.3378 |
| Synthetic-corruption exact match | 9% | 10% |
| Synthetic-corruption CER | 0.5560 | 0.5047 |
| Clean complete lamp-cell accuracy, ground-truth-conditioned alignment | 53.74% | 56.57% |

The exploratory paired bootstrap interval for the clean exact-match difference
is +2 to +15 percentage points; for corruption it is -4 to +6 points. These are
single-training-seed results on an already-inspected test split, not an independent
production benchmark. Native BF16 test logs report 15%/25%; the table uses the
same FP32 evaluation policy for both arms. Small precision-dependent decoding
differences remain visible rather than mixing the two sets of scores.

One confirmed bug was fixed before training: enabling ink also changed the
augmentation path/order. Lamp training now uses the same paired augmentation
whether ink is enabled or disabled; ink targets are emitted only when enabled.
Six regression cases and real-crop/view hashes verify identical inputs. Earlier
comparisons with augmentation disabled were not affected by this confound.

Quality issues remain: on clean crops A's lamp fusion reduces exact match from
19% to 16%; B stays at 24%, fixing one reading and breaking one. Under synthetic
corruption B falls from 12% character-only to 10% fused. B's ink predictions beat
an oracle per-image constant-mean map by 15.34% MSE on clean crops and 10.48% on
corrupted crops, demonstrating some spatial prediction rather than only a bias.
These are automatically generated soft ink targets, not human clean references.

The full CPU suite passed **112 tests, 3 skipped**. Both inference exports reload
identically; all six ONNX graphs passed numerical parity (worst absolute error
8.59e-6), with zero PyTorch/ONNX text mismatches on 100 test crops per arm. Ruff,
source contracts, Bandit and lock consistency passed. Full evidence is at
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/lamp-ab-20261130-145010/REPORT.md`.

## Lamp reconstruction as the primary workflow

New training and direct model construction now enable lamp and clean-ink heads
by default, with positive losses starting at epoch one. All ten shipped recipes
enable both heads. The primary recipe is `configs/reconstruction.yaml`; the
README, CLI help, public exports and architecture documentation center on lamp
reconstruction. CLI prediction defaults to JSONL, retaining segment probabilities
and repair diagnostics. Older saved architectures retain their own flags on load
and resume; fine-tuning can add missing reconstruction heads.

Verification: **106 CPU tests passed, 3 skipped; 2 dedicated CUDA checks passed**.
A no-YAML CLI training check on 100 crops recorded positive lamp and ink losses.
An old recognition checkpoint was upgraded through fine-tuning and resumed to
epoch two with both heads enabled. Default JSONL prediction preserved lamp fields
for all 100 crops. Inference export kept lamps and stripped training-only heads;
all three ONNX graphs exported `log_probs` and `lamp_probs` and passed parity.
Ruff, source contracts, Bandit and lock consistency checks passed.

These are functional checks, not new accuracy results. An initial 20-crop fixture
had no validation groups under the unchanged 92/4/4 split and was correctly
rejected; the successful no-YAML check used 100 crops. Evidence is preserved at
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/lamp-primary-20261130-144045/REPORT.md`.

## Blank-output investigation and repairs

The follow-up kept the same private 1,000 images and identity-disjoint 800/100/100
splits. Both original architectures completed 40 epochs, interrupted after epoch
20 and resumed with the original horizon. Both still had 0% test exact match;
test CER was approximately 0.82. The candidate CTC-first recipe then ran 60 epochs
from the shared scratch initialization. It lowered LR to 1e-4, delayed SGM until
epoch 30 and lamps until epoch 10, and extended alignment warmup. Validation
selected epoch 47 (30% exact); its untouched test split scored **24% exact, 34%
normalized digits, CER 0.3207, blank rate 2%**, on 100 crops. These combined changes
were a recipe investigation, not a matched architecture comparison or evidence
that one setting alone caused the improvement.

Four additional defects were fixed: validation loss overweighted partial batches;
best-checkpoint selection ignored improving loss during zero-accuracy ties;
unsized loaders lost partial accumulation windows; and history reported the
next epoch's LR as the rate already used. Regression coverage now checks these
behaviors. Blank rate is recorded explicitly and all-blank validation emits a
warning. ONNX manifests include the saved validation metrics and source epoch.

The full lamp/ink architecture memorized four training-only crops at two
consecutive checkpoints in both FP32 and BF16. The correctly learned readings,
including repeated digits and decimals, survived inference checkpoint and ONNX
export. An earlier aggressive diagnostic failed and remains recorded. This
memorization result establishes a functioning learning path, not generalization.

The CPU suite passed **40 tests, 3 skipped**; the two dedicated CUDA view/training
tests passed. Original five-epoch checkpoints also resumed through epoch six
with the updated selection metadata. All three larger trained candidates passed
inference reload and CPU ONNX numerical/text parity across all canvas bins and
100 held-out crops each. Ruff, source contracts, and Bandit passed under the
documented policy. Evidence and source snapshots are outside the repo in
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/repair-20261130-134547/REPORT.md`.

The test set is small and has been inspected during this investigation. Confirm
quality on a fresh benchmark before deployment. No full 41,506-image training,
exhaustive security testing, GPU ONNX, or multi-GPU acceptance is claimed.

## Subsequent runtime smoke validation

After the source review below, the owner authorized a 1,000-image, five-epoch
comparison on NVIDIA GB10, PyTorch 2.15.0+cu132, Python 3.12.16. Arm A used plain
nine-view recognition; arm B added auxiliary lamp supervision and ink
reconstruction. Both retained SGM and alignment supervision. The seed-42 subset
used identical identity-disjoint 800/100/100 train/validation/test splits and
identical shared random weights. Both runs interrupted after epoch four and
resumed through epoch five, restoring training state.

| Check | Observed result |
| --- | --- |
| Five-epoch scratch training and resume | Both arms completed; finite observed outputs and losses |
| Corrected final EMA test metrics, 100 crops | Both: exact 0%, normalized digits 0%, CER 1.0; 100 blank predictions |
| Auxiliary branches | Nonzero character/lamp/ink gradients; paired augmentation and clean ink targets checked in all three bins |
| Fine-tuning | Separate one-epoch state-reset check on 20 training-only crops passed |
| CPU suite after fixes | 31 passed, 3 skipped |
| Dedicated CUDA view parity | Passed |
| Inference checkpoint export/reload | Both arms passed; training-only SGM/ink removed, B lamps retained |
| ONNX CPU export/parity | All three bins in both arms passed; maximum absolute output error 5.25e-6 |
| ONNX reader | Same text as PyTorch on all 100 test crops per arm; dynamic batch exercised |
| CLI | Help, checkpoint info, PyTorch and ONNX prediction passed |
| Loader/artifact guards | Restricted loading, explicit legacy opt-in, digest checks, finite weights, duplicate keys, run locking, path traversal, decoder consistency, and no-overwrite checks passed |

Two defects were reproduced and fixed with regression tests: empty predictions
incorrectly normalized to numeric zero, and the ONNX wrapper restoring training
mode before parity evaluation. Failed export attempts remain recorded; both
exports passed after the fix. Original training metrics were preserved, and final
checkpoint evaluation uses the corrected metric.

All private data, scripts, checkpoints, detailed results, environment records,
and before/after source snapshots reside outside the repository at
`/home/sujanix-ml2/Documents/svtrv3-ab-runs/ab1000-20261130-a133313b/`.
The complete local report is `REPORT.md` in that directory.

This is a functional smoke run, not evidence of recognition quality or an
architecture winner. Both models remained at blank-output collapse after five
epochs. Text parity is therefore supplemented by numerical output parity. GPU
ONNX execution, compiled training, long-run convergence, multi-GPU operation,
private legacy production checkpoints, penetration tests, and fuzzing were not
validated. The CPU suite's skips remain explicit in its log; the standalone CUDA
view check was executed separately.

## Earlier source-only review

This record covers the local source upgrade. It is not a runtime acceptance report
or a security certification. No model code was imported by the source-contract tool.

## Executed

| Check | Scope/result |
| --- | --- |
| Ruff 0.17.6 | Lint and formatting of source, static tools, and existing test files |
| Source contracts | 52 Python source files and 9 YAML recipes; syntax, relative module paths, portable recipe keys, centralized checkpoint trust boundary |
| Bandit 1.9.4 | 0 active findings, 0 scanner errors under the documented SECURITY.md policy |
| Dependency audit, pip-audit 2.10.1 | 83 applicable locked package records; 0 known reported vulnerabilities at scan time |
| uv lock consistency | Lock checked against pyproject metadata |

Development platform: Linux aarch64, Python 3.12.16, uv 0.13.10. Dependency export
included all optional extras and the quality group. Advisory results apply to
that marker/platform resolution and the advisory snapshot at scan time, not
every OS, Python release, driver, native library, or future advisory.

Lock SHA-256: `78bbdf427316af0d3019ba0a63edf26766d1a3567e8308a69ed38360fa7599dc`

## Commands

```bash
ruff check src tools tests
ruff format --check src tools tests
python tools/check_contracts.py
bandit -r src -c pyproject.toml
uv lock --check
uv export --frozen --no-dev --all-extras --group quality --no-emit-project --no-hashes -o /tmp/svtrv3-audit.txt
pip-audit --disable-pip --no-deps -r /tmp/svtrv3-audit.txt
```

The exported requirement list is used to query advisories without installing ML
runtimes. Package installation integrity is supplied by the committed hashed uv
lock, not by the temporary hash-free advisory input.

## Not executed

- Unit/integration tests or the CUDA smoke test.
- Scratch training, fine-tuning, or resume.
- PyTorch/ONNX inference or hardware comparisons.
- ONNX export/parity or bundle publication.
- The new GitHub workflow, penetration tests, or fuzzing.

Existing stale test assumptions were updated without executing those tests.
Training fixtures and private golden checkpoints remain outside this source-only
validation. Release owners must explicitly perform runtime validation before
claiming acceptance or deploying a newly trained/reconstructed model.
