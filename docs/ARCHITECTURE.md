# Architecture and reconstruction

Lamp-state prediction and clean-ink reconstruction are the default architecture:

```mermaid
flowchart TD
    A[RGB crop] --> P[Shared geometry and canvas padding]
    P --> C[Appearance corruption during training]
    C --> V[Nine views and ViewGate]
    V --> B[SVTR backbone]
    B --> F[Feature rearrangement]
    F --> H[Character CTC head]
    F --> L[Eight-lamp segment head]
    L --> D[Auxiliary lamp fusion OR factorized Lamp-CTC]
    H --> D
    D --> O[Reading and segment diagnostics]
    B --> I[Training-only ink decoder]
    P --> T[Aligned clean ink target]
    I --> IL[Ink reconstruction loss]
    T --> IL
    F --> S[Training-only semantic guidance]
```

`configs/reconstruction.yaml` is the primary recipe. New training, fine-tuning,
and direct model construction enable auxiliary lamp states and clean-ink
reconstruction by default. Both objectives start at epoch one. CTC supplies
alignment and reading supervision; semantic guidance starts later. Inference
retains the lamp head and exports its probabilities, while ink reconstruction
and semantic guidance remain training-only.

`configs/lampctc.yaml` retains the experimental factorized lamp-code CTC variant.
Older saved architectures retain their own flags when loaded or resumed. Missing
head flags in old checkpoints mean the legacy architecture, not new random heads.
Fine-tuning may explicitly add reconstruction heads to those weights.

```python
from svtrv3 import SVTR

best = SVTR().train("/path/to/data", config="configs/reconstruction.yaml")
readings = SVTR(best).predict("/path/to/crops")
```

Lamp targets come from the existing digit labels: seven bars `a..g` plus a decimal
bit attached to the preceding digit. There are no extra segment annotations.
`lamp_alignment` selects `posterior`, `viterbi`, or `uniform`. Posterior alignment
uses detached fp32 label-constrained CTC forward-backward occupancies. Blank-heavy
frames carry little lamp supervision. Labels that cannot fit the canvas's CTC
capacity, including repeated-character separation, are rejected.

Auxiliary inference pools segment logits near each character run and scores
legal digits using character evidence plus `decode_lamp_weight` times segment
log-likelihood, scaled by the probability mass on legal segment codes. Decimal
insertion additionally requires `decode_dp_min` and `decode_dp_trust`. Results
include `cell_lamps`, `legal_mass`, and `repairs`. These are model diagnostics,
not calibrated probabilities of correctness.

Lamp-CTC models blank separately from eight conditional Bernoulli lamps. All 256
codes plus blank form a normalized distribution for ordinary CTC; decoding
restricts that distribution to allowed digit patterns, with decimal on/off states.
The lower-level `LampCTCDecoder(symbols=...)` can also select codes for supported
seven-segment symbols. Adding a symbol to this vocabulary does not establish
zero-shot recognition accuracy. Training manifests currently remain digit/decimal
labels. Lamp-CTC results include `legal_share`.

Ink reconstruction uses the original image after shared spatial transforms and
before added appearance corruption as its target source. The decoder predicts a
soft polarity-normalized ink map. Existing glare in the original crop is not
removed from the target. The ink decoder and SGM are discarded for inference;
the selected lamp head is retained. Reconstruction checkpoints use schema version
2; plain schema-1 checkpoints and their state keys remain supported. Initializing
from a plain checkpoint allows fresh lamp and ink parameters while requiring the
existing recognition tensors to match. Missing parameters in an already-trained
lamp branch remain an error.

Validation, reader inference, and export parity all use `PredictionDecoder`.
Validation reports `exact_plain` alongside the selected decoder's metrics. The
character CTC loss is still reported as `loss`. ONNX manifests list output names
and decoder settings: plain graphs expose `log_probs`; auxiliary graphs also
expose `lamp_probs`; Lamp-CTC graphs also expose `lampctc_logits`. Postprocessing
runs outside the graph. Export parity compares all exported outputs and decoded
readings. Runtime exports and parity have been exercised; see the dated validation record.


See [research sources and limitations](RESEARCH.md) and [runtime contracts](CHECKPOINTS.md).
