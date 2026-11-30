# Research basis and limits

| Primary source | Finding relevant to this implementation |
| --- | --- |
| [SVTRv2, Du et al., ICCV 2025](https://arxiv.org/abs/2411.15858) | Supports MSR, feature rearrangement, and training-only semantic guidance as the existing visual-recognition foundation. It does not validate our added lamp branches. |
| [CTC, Graves et al., ICML 2006](https://archive.air.cit.tum.de/2018/Main/Publications/Graves2006a.pdf) | Provides sequence marginalization and forward-backward alignment. We apply the alignment machinery to auxiliary lamp targets and the standard CTC loss to a project-specific factorized pattern distribution. |
| [ssocr algorithm documentation](https://www.unix-ag.uni-kl.de/~auerswal/ssocr/) | Shows the established structural approach of recognizing active segments, while documenting geometric segmentation limitations. Its deterministic implementation is not incorporated into this package. |
| [Seven Segment Display Detection and Recognition via Deep Learning Technique, ECTI-CON 2022](https://ieeexplore.ieee.org/abstract/document/9795620) | Provides a detection/recognition comparison using Cascade R-CNN. This is an alternative pipeline, not evidence for our reconstruction method or comparable dataset performance. |
| [Denoising autoencoders, Vincent et al., ICML 2008](https://icml.cc/2008/papers/592.pdf) | Motivates learning a clean target from corrupted inputs. Our ink branch uses this principle as auxiliary supervision rather than implementing that paper's complete training procedure. |
| [Multi-task loss weighting, Kendall et al., CVPR 2018](https://arxiv.org/abs/1705.07115) | Highlights sensitivity to relative task weights. We retain explicit scheduled weights for reproducible ablation; learned uncertainty weighting is not implemented. |
| [Confidence calibration, Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a) | Motivates distinguishing decoder confidence and legal mass from calibrated correctness estimates. Calibration on held-out deployment data remains unperformed. |
| [PyTorch CTCLoss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html) | Defines log-probability and target-length contracts and explains why impossible alignments can produce infinite losses. Dataset guards supplement `zero_infinity`. |

The specific lamp fusion and 257-class factorization were recovered from this
project's `svtrv3-pre-nineview-cleanup` snapshot and adapted to the modular engine.
They are project design choices supported by the above principles, not claims of
published novelty or demonstrated accuracy gains. A missing center segment can
make an `8` look exactly like the legal code for `0`; legality alone cannot resolve
that ambiguity. The two heads also share a backbone, so their evidence is
correlated. Held-out comparisons and calibration are needed before treating the
fused output as more reliable than the plain recognizer.

