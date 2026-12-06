# M2.7-f2: runtime and initial-state verification

## Scope

This phase has two separate evidence paths: a read-only audit of the
hosted f1 contract artifact and runtime guard tests on synthetic models.
Neither path admits the historical curriculum experiment.

The f1 artifact is 15970118410, run 47608919682, job 145953850235,
head 50ecec4a54259a789cda9917b406097053d5ce1c. The ZIP SHA-256
31ef339fefbaf27e1fa6fb58967edc0b2f8b4e8cff507143d2c220dd6a4dbcbb
was obtained from the artifact metadata, and member SHA-256
9bec9359400e7dc2f2c6f42ce2092455f391112fbc22888057696ed584f7a220
from the successful hosted job log. The runtime audit checks the exact
ZIP bytes, member bounds, canonical report bytes, nine contract
identities and digests, 576 planned update groups, tokenizer version,
parent/tokenizer/manifest pins and proposed optimizer configuration.
No checkpoint bytes are deserialized. The report records the observed
environment separately from any future approved environment.

## Synthetic runtime profile

The guard accepts only a synthetic contract with no historical parent
and an independently supplied expected profile digest. The fixture
regenerates initial weights separately with a fixed initialization seed;
the training RNG is separately reset to the contract seed. The profile
binds the local Python/PyTorch/tokenizers versions, OS/architecture,
threads, selected environment variables, deterministic flags, CPU
matmul precision and default dtype. Python and CPU torch RNG states
must match freshly seeded reference states and remain unchanged at
checked boundaries. This is a proposed deterministic path, not evidence
that the historical environment or seed application was identical.

The model must be an exact SagaTransformer with a ModelConfig, bounded
trainable CPU float32 parameters, finite state, training mode and
correct parameter aliases. Named tensor layout, relevant module
attributes, config, parameter count and aliases are recorded; initial
and subsequent model state hashes use sorted names, canonical headers
and little-endian FP32 bytes. Optimizer checks cover actual AdamW
options, parameter identity and order, fresh state and clean gradients,
per-parameter counters, moment shape/dtype/finiteness and continuity.
Unknown group options fail closed. The optional decoupled decay flag
must be true if present.

A runtime-bound d8 trace requires a matching guard and embeds the
profile SHA-256 in its header. The guard checks the environment,
RNG, contract/profile pins, model state and optimizer state before
forward and before optimizer.step. After a successful return it
validates updated state and journals model and moment digests. Failure
after an optimizer call remains an uncertain outcome; no automatic
retry or rollback is provided. Existing unbound traces retain their
format and are not upgraded to runtime evidence. Replay validates
journal shape and hashes, not the underlying tensor bytes.

The snapshot is not a security sandbox, signed attestation or full
environment lock. Package versions do not pin wheel bytes, BLAS
binaries, CPU microarchitecture, OS image or all process state.
The synthetic profile is not an approved production profile, and
the historical model's full config and initial tensor digest are
not established here. The proposed LR/AdamW settings remain unapproved.

## Reproduction and gates

The dedicated runtime audit installs the observed pinned dependency
versions, runs synthetic runtime, update-trace and execution-contract
regressions, verifies the f1 artifact without using historical weights,
and uploads curriculum-runtime-audit.json. Missing or altered
archives fail the audit. --require-executable fails before reading
or writing artifacts. No real curriculum data updates, historical
checkpoint loading, TEST scoring, generated Java execution, dataset
publication, independent evaluation or model promotion. Issue #22
remains open.

Remaining: approved environment and checkpoint/tensor provenance,
human rights and semantic approvals, trusted authorization enrollment,
evaluation protocol, and explicit experiment approval. A separate
admission gate must be reviewed before production adapter wiring.
