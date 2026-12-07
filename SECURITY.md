# Security policy

This is a private/team meter-recognition library for trusted workstation/batch
workflows. It is not a hardened multi-tenant service or a model sandbox.

## Checkpoint trust

`svtrv3.utils.security.read_checkpoint` is the only source deserialization site. It passes an
explicit restricted `weights_only` policy to PyTorch. No exception triggers an
unrestricted retry. Unrestricted pickle requires `trusted_legacy=True` on the
current API/CLI operation; permission is not inherited from YAML or checkpoints.
That option can execute arbitrary code and is appropriate only for a verified
legacy file whose provenance you trust.

The loader requires PyTorch >=2.10, following
[GHSA-63cw-57p8-fm3p](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p).
Use current patched dependencies. The minimum is not a promise that every future
advisory is addressed. PyTorch's [serialization notes](https://docs.pytorch.org/docs/stable/notes/serialization)
explain that restricted loading is not a denial-of-service defense or a general
sandbox. Follow its [model security policy](https://github.com/pytorch/pytorch/security/policy).

## Implemented controls

- Checkpoints must be regular files: at most 2 GiB on disk and 4 GiB declared
  expanded ZIP contents. Tensor dictionaries must contain named dense, finite,
  real, non-quantized tensors; ambiguous normalized keys and invalid gate floors fail.
- Model dimensions/depths and canvases are bounded before construction. Size
  budgets are guardrails, not complete memory/cost accounting.
- Optional expected SHA-256 values are checked before checkpoint deserialization.
  Export provenance uses SHA-256. Legacy MD5 output is compatibility metadata only.
- ONNX bundles validate manifest/graph digests, declared I/O, file containment,
  and inline-only tensor storage before session creation. Arbitrary external
  tensor files are rejected. ONNX computation still requires trusted provenance.
- YAML uses safe loading, a 1 MiB size limit, and a fixed recipe schema. Legacy
  trust cannot be enabled by YAML. Inputs are local paths; no model URL fetching,
  plugin loading, or dynamic model-class imports are provided.
- Image files are bounded to 64 MiB, and headers/crops to 16 megapixels before
  normal view construction. Native decoders are still an upstream trust boundary.
- Manifest images must resolve inside their images directory; escaping symlinks
  and traversal fail. Dataset fingerprints cover names, labels, and grouping
  identities, not image bytes or cross-corpus provenance.
- Run directories use advisory OS locks. Model exports refuse overwrite and
  stage output before publication. Consumers must require a completed manifest.
- Strict JSON rejects non-finite metrics; unbounded aspect-ratio limits use null.
- Credential/private-state patterns are ignored by Git. The application does not
  intentionally log environment variables, access tokens, or service credentials.

## Residual risks and operator responsibilities

Unknown checkpoints, ONNX graphs, images, parsers, compilers, and native kernels
can consume resources or exploit upstream defects. Checksums detect changes only
when compared with an independently trusted expected value; a malicious author
can publish a malicious file and its matching checksum. Use isolation and
resource limits for unknown artifacts, least-privilege accounts, and private
writable cache/run directories. Do not load unknown models into a process with
credentials or sensitive filesystem access.

Local writable filesystem compromise, malicious callback code, compromised
package registries, and privileged CI runners are outside the library boundary.
Advisory locks assume a filesystem with reliable locking/rename semantics; shared
network storage and concurrent external mutation are not certified. The code
contains no network-facing authentication or authorization layer.

## Dependencies and CI

`uv.lock` records resolved package versions and hashes. Review dependency changes,
keep the lock current, and audit on every target platform/profile. The quality CI
uses immutable action revisions, read-only repository permissions, no persisted
checkout credentials, and ordinary pull-request events rather than privileged
`pull_request_target` execution. It runs static checks and dependency advisories;
it does not train models or run functional tests.

Bandit exceptions are scoped to the centralized trusted-legacy loader, the import
of pickle's exception type, and the fixed local `nvidia-smi` subprocess. Its B311
rule is excluded because `random` is used for augmentation, not secret generation.
These exceptions require review when changing those boundaries.

## Reporting privately

Report suspected vulnerabilities directly to the repository owner through your
team's approved private channel. Include the affected revision, environment,
impact, and a minimal reproducer using synthetic data. Do not publish customer
images, private model weights, credentials, or live exploit payloads in public
issues. This repository does not invent an unmonitored security email address.

## Validation scope

This upgrade received static source/security checks and an advisory lookup for
the lockfile on the development platform. It did not receive penetration testing,
fuzzing, a runtime platform matrix, or a third-party security certification.
