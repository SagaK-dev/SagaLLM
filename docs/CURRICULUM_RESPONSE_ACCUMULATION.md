# M2.7-d4: response-token-normalized accumulation primitive

PR #124 verified exact planned token equality in all 192 paired update
groups with 280 distinct control rows and 256 treatment rows per seed.
The alternative needs 80 microbatches, compared with 64 in treatment.

This module implements the bounded CPU backward primitive for groups
of up to six rows and microbatches of at most four. It validates shifted
response-only masks and the expected full-group supervised-token count
before forwarding. It computes sum-reduced cross entropy for each
microbatch divided by the full group count, then accumulates gradients.
It checks finite loss/gradients and clears partial gradients on failure.
It rejects stale gradients, invalid masks, out-of-range IDs and unsupported
execution modes. It never calls an optimizer or loads a checkpoint.

The test suite uses a random tiny SagaTransformer and synthetic token
tensors only. It compares loss, gradients and a synthetic SGD step with
the single-batch reference, and exercises different partition sizes.
Numerical parity is tolerance-based, not bitwise equality. This does not
establish parity on historical weights, stochastic models, distributed
training, mixed precision or the actual curriculum.

No existing trainer or command calls the primitive. A future authorized
adapter must bind exact row/group hashes, record exposures and optimizer
returns, perform one optimizer update (including clipping/scheduler) per
group, use the correct AdamW configuration, and fail closed at the
authorization boundary before loading weights or materializing training
data. This helper is not itself a security boundary or an authorization.
No real curriculum training, TEST scoring, Java execution, independent
evaluation, publication or promotion. Issue #22 stays open.

## M2.7-d5: shifted-label integrity and multi-update optimizer parity

The backward primitive now rejects any visible supervised label that is
not equal to the next input token, before any model forward. The terminal
label has no successor in x; this check does not authenticate terminal EOS,
the original row, the tokenizer, or scheduled exposure.

A synthetic regression compares three full-group AdamW updates against
single-batch references, using varying group sizes, microbatch partitions,
a decreasing fixture LR, weight decay 0.01 and one gradient clipping
operation (norm 1.0) per update. It compares losses, gradients, clipping
norms, parameters, AdamW moments and step counters within explicit
tolerances. The fixture LR is not an approved curriculum schedule; the
optimizer is only invoked by tests on random models. No adapter, training
entry point, historical weights, real data or authorization is added.


## M2.7-d6: prospective ordered row binding and EOS checks

The final supervised token has no visible successor. A new separate
preparation helper re-encodes raw rows using the existing compact Java
encoder, checks the terminal EOS against a caller-supplied expected ID,
and rejects interior EOS. It verifies the entire prospective schedule
digest using the d3 JSON serialization and validates ordered row identity
using the existing canonical row hash. Duplicate rows across updates,
wrong update indices, substitutions, count and position drift are rejected.
Only fresh tensors and hash/count metadata are returned.

The trusted caller must obtain the full schedule digest from the replayed
d3 report and reconstruct the ordered groups, verify the tokenizer bytes
against the historical pin, and supply the verified EOS ID. This helper
does not itself authenticate a tokenizer object, load the historical
artifact, prove the schedule's arm/seed provenance, certify exposure, or
prevent mutation of returned tensors by a later caller. The helper is
not wired into any training command; the independent admission boundary
remains deny-only. A future adapter must bind these checks to each actual
optimizer return and trace. Synthetic tests exercise identity, ordering,
schedule pins, duplicate rows, count drift and EOS/shift tampering.
No actual curriculum data, checkpoint, Java execution, training,
evaluation, publication or promotion. Issue #22 stays open.


## M2.7-d7: pinned historical tokenizer and encoded-group digest

The new prepare_v018_scheduled_group wrapper accepts only immutable
tokenizer bytes, up to 8 MiB, not a caller-supplied tokenizer object or
caller-selected SHA-256. It compares the bytes to the fixed v0.18
tokenizer digest (186566808cb03e328cac9a6b7b384a8d0aefc54ccb83fbe97782a751726682fe)
before JSON parsing or native engine construction. It rejects duplicate
JSON keys, a different backend, configured padding/truncation, wrong
special token IDs, and failed synthetic UTF-8 roundtrip probes.
The same byte snapshot is parsed in memory without rereading a path.

The wrapper then invokes the d6 ordered-row preparation and verifies
BOS, terminal EOS, no interior reserved IDs (including unknown/padding),
and vocabulary bounds. The metadata includes the native package version,
tokenizer digest, vocabulary size and SHA-256 of the ordered x/y arrays
(compact sorted-key JSON, UTF-8, no trailing newline). The arrays and
source text are not emitted in metadata. The digest records preparation,
not actual training exposure or protection against subsequent mutation.

The dedicated read-only audit downloads artifact 14743051466 of run
44994208434 and invokes the existing parent archive/member/report
verification. It loads only the tokenizer, uses a synthetic prompt,
and never deserializes checkpoints. Archive unavailability or pin
mismatch fails the dedicated audit; no replacement archive is accepted.
Ordinary CPU CI exercises fixture-only cases and skips the historical
archive test. The fixed production pin is overridden only inside
synthetic unit tests, not via the public API.

A byte pin and probes do not prove the historical native runtime is
identical, nor validate every input's historical encoding. The observed
native dependency version is logged, not asserted to be the original
training environment. Schedule arm/seed provenance, exact optimizer
exposure, authorization, rights and semantic review remain separate.
No real curriculum training, model loading, Java execution, TEST scoring,
publication or promotion. Issue #22 remains open.


## M2.7-d8: variable-microbatch prospective update journal

A new local JSONL journal binds an ordered prospective plan (at most 64
updates, six rows per update, four rows per microbatch). The plan must
contain the d7 encoded group digest, ordered raw row hashes, supervised
token count, sequence positions, microbatch size and padded positions.
Its provenance is not authenticated by this journal: the future caller
must derive and independently pin the plan from the verified schedule and
tokenizer before admitting an experiment.

The internal adapter checks freshly fingerprinted tensors against the
plan and records an fsync'ed intent before forward. It observes packed
input and label hashes at each pre-forward boundary and compares them
against the predicted packing. After successful backward it records
the observations, loss and clipping norm. It checks that the single
AdamW parameter group matches the model, its LR is unchanged before
step, and every trainable parameter's AdamW step counter advances
from the expected prior count. Only then does it record a successful
optimizer return. Counts in the replay summary include only recorded
returns, not mere preparation, attempted forward or partial backward.
LR is observed, not validated against an approved pilot LR schedule.

The journal supports explicit plan completion, early stop, pre-optimizer
failure and uncertain optimizer outcome. An exception during the optimizer
call may leave modified parameters; do not retry or interpret an absent
return as proof of no mutation. Failed or interrupted writes leave
incomplete/unusable evidence. No resume or overwrite is supported.
A failed backward does not preserve per-microbatch observations; its
intent describes predicted packing, not completed exposure. The verifier
recounts the hash-chained events against a caller-provided plan and can
verify an externally supplied trace file digest. A locally generated hash
chain can be rewritten; it is not an authenticated attestation, proof of
gradient influence, a checkpoint binding, or historical exposure proof.

Only synthetic random CPU models and synthetic rows exercise the new
adapter in tests. No production trainer, command, historical model loader,
real curriculum dataset or authorization is connected. The journal
explicitly retains NOT_AUTHORIZED. No real curriculum training, Java
execution, TEST scoring, independent evaluation, publication, promotion
or Issue #22 closure.
