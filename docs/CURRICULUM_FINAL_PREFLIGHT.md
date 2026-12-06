# M2.7-f4: final preflight, still NOT_AUTHORIZED

This phase implements five preparation paths. A successful audit is not
an experiment approval. The prior f3 report (artifact 15977113777, run
47625388505, job 146005590585) recorded twelve blocking gates. Its archive
SHA-256 is 4749cf9e0d732ce039d2bc7bbdd1753d874dd32d4cd67c6e202a5b74bfd9def9
and member SHA-256 is 91fd96d8172b1f977ca501815cbcb3acf80f63ba2ca76759073b5019c3c75efe.

## f4-a: wheel byte lock

Resolve the prospective CPU torch wheel from the official CPU index,
then resolve the other pinned dependencies from PyPI. Record every
resolved wheel name, version, filename, size and SHA-256. Reject source
distributions, duplicates and unexpected files. Install into a fresh
virtual environment offline using --require-hashes --no-deps, run pip
check, verify the installed package set and preserve the lock, inventory,
installed versions and observed platform/Python executable hash.

This locks the selected wheel bytes, not all platform bytes. The initial
resolution is not a preapproved supply-chain lock, and subsequent runs
must use the preserved hashes rather than silently accept newly resolved
ones. The runner OS image, kernel, CPU/BLAS, Python distribution and pip/
setuptools bootstrap are not fully pinned. The wheel bytes themselves
are not redistributed by this workflow; an unavailable exact wheel
blocks future replay. Full platform approval remains NOT_ESTABLISHED.

## f4-b: parent initial-state inspection

The read-only CI explicitly inspects the exact v0.18 best checkpoint
from artifact 14743051466. This extends earlier opaque-byte-only checks:
after exact pinned archive/member verification, the bounded checkpoint
is deserialized using torch.load(weights_only=True, map_location=cpu)
from the same in-memory byte snapshot. No arbitrary alternate checkpoint
is accepted by the historical audit. No custom globals are allowlisted.
Weights-only deserialization is defense in depth, not a security sandbox.

Validate ModelConfig, 1,722,048 unique parameters, context 384, tokenizer
compatibility, exact state keys/shapes, finite float32 tensors, shared
embedding equality and historical best step. Instantiate the bounded
CPU model, strictly restore only model tensors, compare their bit
patterns, and compute the f2 topology and state digests. Do not restore
optimizer or RNG state, run forward, score examples or train. No raw
weights are emitted. The result is an observed parent fingerprint,
not an approved initial-state attestation or proof of historical lineage.

## f4-c: evaluation proposal

Rebuild the canonical corpus and compare the exact historical manifest
and split bytes. Pin ordered row membership for train, validation and
test, verify disjoint row hashes/family names and no curriculum-candidate
collision. Historical report states 228 accepted validation and 228
accepted test rows, ten families each. No fresh held-out tokenization.

Propose all canonical rows in file order, context 384, batch four, no
truncation, fail closed on overlength. Validate at updates 0/16/32/48/64
with response-token-weighted cross entropy. Choose the earliest update
on an exact tie for lowest finite validation loss. Freeze every selected
checkpoint hash before final TEST access; do not select using TEST.
Report paired deltas across seeds 17, 29, 43 and their arithmetic mean,
without an unsupported significance claim. The frozen parent uses the
same membership and zero updates. Incomplete runs cannot support the
comparison. This is a hashed proposal, not a human-approved evaluation
protocol. Static family disjointness is not semantic independence.
Issue #36 still requires a real independent benchmark.

## f4-d: private human review packet

On a private trusted machine, with the pinned refinement artifact:
```sh
PYTHONPATH=src python -m scripts.prepare_curriculum_private_review \
  --refinement refinement.zip --output private-curriculum-review
```
This creates a new private directory with:
- review-submission.json: the exact unsigned packet (24 rights decisions,
  16 semantic decisions, all PENDING).
- semantic-worksheets.json: exact candidate text/source, row hash and
  checklist for meaning, input/output, edge cases, readability, overlap.
- rights-components.json: exact component inventory, provenance and
  review requirements.
- evidence/: empty directory for actual evidence files.

The files are created with restrictive permissions on POSIX; keep them
outside the repo and do not upload private content or keys to CI.
Reviewers must complete real dated decisions and evidence, including
training permission. Maintainer must separately establish identities,
role authority, key ownership and a trusted policy pin. Follow the
existing Ed25519 verification procedure; do not fabricate approval.
The canonical corpus and parent rights remain separate review tasks.
CI only counts and hashes the pending packet, without publishing raw rows.

## f4-e: production boundary

The production adapter explicitly denies before reading any supplied
path or creating outputs, even if the caller claims authorization.
The f2 guard remains synthetic-only. A production allow path is
deliberately NOT implemented because there is no trusted scoped grant.
The eventual grant must bind exact nine contracts, approved platform
and model fingerprints, rights/semantic review and policy pins, frozen
validation/test protocol, independent benchmark, experiment approval
and a separately reviewed executable adapter. Review revocation and
expiry and reject missing or conflicting evidence. Do not bypass f3
or silently repurpose the legacy trainer.

## CI output and limitations

The dedicated audit uses the wheel-locked virtual environment, synthetic
checkpoint/denial tests and f2/f3 regressions, then checks the pinned
f3/refinement/parent artifacts and emits only metadata: requirements.lock,
wheels.json, installed.txt, platform-observed.txt and
curriculum-final-preflight.json. The explicit executable flag rejects
before reading inputs or writing outputs. A successful audit is
NOT_AUTHORIZED. No real curriculum optimization, evaluation scoring,
generated Java execution, publication, model promotion or Issue #22
closure. The earlier f3 twelve blockers are not declared resolved merely
because these preparation paths exist.
