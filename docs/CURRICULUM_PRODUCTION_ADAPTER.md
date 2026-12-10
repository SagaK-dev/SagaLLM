# M2.7-f7: production adapter preparation and guarded engine

## f7-a: cross-run reproducibility failure, not resolved

PR #137 head 0987ec4edc0520fbf6e1b3a9010823a87b1fd0b3 has six successful
CI workflows and one failed dedicated f6 workflow (48496377534, job
148979554198). Archive-only f6 verification, five f6 tests, offline
wheel replay, parent reinspection, 39 regression tests and the new
384 synthetic returns succeeded. The final exact-match gate failed.

Original f5 artifact 16259184406 and failed f6 diagnostic artifact
16378175132 were downloaded and their ZIP hashes matched GitHub metadata.
The latter is 304681 bytes, SHA-256
f1fdecb00d96791afae20b7dc0c52cf3c6dac94a0c7ee6a3d861ddc3682814ee.
Three binding files matched, six journals and the synthetic report
differed. Both repetitions within each run were byte-identical.
Observed platform, installed packages and parent report bytes matched.
For each seed 17/29/43 the first differing payload is event sequence 3,
the first optimizer return (model and optimizer state hashes differ).
All 64 state receipts per seed differ; intent payloads are identical.
The maximum absolute backward loss differences are approximately
3.47e-7, 3.18e-7 and 2.93e-7 respectively. This does not establish
numerical equivalence of tensors or an acceptable tolerance. No actual
gradient tensors from these two runs were saved. Root cause is
NOT_ESTABLISHED; CPU dispatch, kernel choice and reduction order are
hypotheses, not findings. The exact f6 gate remains unchanged and failed.

The new stdlib drift audit independently verifies both archives and
localizes differences without changing the acceptance threshold.
The first-update diagnostic records CPU family/model/flags, PyTorch build
and dispatch, gradients before/after clipping, model and AdamW fingerprints
in separate processes for one-thread/no-MKLDNN and two-thread/MKLDNN modes.
These modes change two factors jointly, so they cannot identify an individual
cause; compare corresponding modes on separately recorded hosts first.

## f7-b/c: read-only production preparation

audit_curriculum_production_binding reconstructs the actual pinned parent,
canonical TRAIN manifest and 17080 rows, and 16 candidate rows. Select
each exact f1 contract (three arms x three seeds), reconstruct ordered
groups from TRAIN/candidate row hashes, rederive schedule SHA-256,
re-encode through the pinned v0.18 tokenizer, and match all 576
prepared group digests, token counts, context and optimizer proposal.
The control arms must contain zero candidate rows; treatment must
contain all 16. Parent config/topology/state are matched against the
f6 request. Restore the pinned model in memory and construct a fresh AdamW
for each of the nine contracts, checking exact options and empty moments;
record a preparation-only runtime proposal and expected seed hashes.
No historical forward, optimizer updates, validation or
TEST encoding/scoring. This is not actual exposure evidence.

## f7-d/e: guarded training-loop implementation

curriculum_pilot_engine.py uses the existing synthetic-only RuntimeGuard
and trace adapter for 64 updates. It prechecks the complete encoded plan,
validates at updates 0/16/32/48/64, computes token-weighted loss, verifies
validation has not changed model or RNG state, and saves model-only
checkpoints with exact tensor roundtrip and SHA-256 receipts. The
checkpoint state digests are bound to the journal's optimizer return
receipts. Select the earliest update with lowest finite validation loss.
Publish an exclusive completion marker only after all 64 updates and
five checkpoint receipts have been checked. On failure poison the
guard, leave incomplete evidence and prohibit resume/retry. No TEST
input or score, no optimizer/RNG restore, no checkpoint promotion.
This implementation is tested only with internal synthetic fixtures;
the public production adapter stays deny-first and there is no
production runtime guard or runnable historical-model training path yet.

## f7-f: signed authorization format

curriculum_training_grant.py verifies two distinct Ed25519 keys under
an independently supplied policy digest. A grant binds the f6 request,
one exact 64-update contract, twelve independent evidence hashes,
purpose, decision and validity interval (at most seven calendar days).
Require current policy, explicit scope, all evidence, separate maintainer
and experiment-reviewer signatures and exact envelope digest.
Tests use ephemeral keys and fake evidence only. Real identities,
authority, independently verified evidence, current trust policy/clock
and revocation remain external responsibilities. Even a valid
cryptographic result is NOT_AUTHORIZED; no production policy is enrolled
and a signature verifier is not a training gate. Replay prevention and
one-use authorization consumption require a separately reviewed future
execution path.

## Dedicated CI and limitations

The f7 workflow downloads the exact pinned archives, replays the
30-package wheel lock, runs the drift and production binding audits,
five engine and four signature tests, plus prior runtime and trace
regressions. It uploads only metadata; synthetic checkpoints are
temporary. It can succeed independently of the unresolved f6 exact
cross-run gate; a green f7 CI is not a waiver or training admission.
No source rights or human reviews are asserted by these changes.
Full OS/CPU/BLAS lock, cross-run exact replay, genuine human approvals,
independent benchmark, actual production guard and grant consumption,
and actual production evaluation remain unresolved. No real training,
canonical TEST scoring, generated Java execution or Issue #22 closure.
