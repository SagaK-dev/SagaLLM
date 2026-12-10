# M2.7-f10: production execution entry (enrollment empty)

## Observed f9 CI evidence

PR #140 head 7f0d7d42880353db3ac5fa3cefbef7126ed22a43.
Run 48505494122/job 149010193330 passed 34 tests: 10 engine (including
all five signed cases), 8 grant, 8 runtime, 8 trace. Artifact 16383551135
(6999 bytes, SHA-256 03abd7042ba9b3eb523ce9349c05bc834b74900787831ce3ababf107b3bf688e)
contains the candidate audit and test logs, not actual historical
model weights or training output.

Legacy f6 run 48505494031 failed. Candidate comparison in run 48505494257,
job 149011193011 also failed. Both observe jobs succeeded, but their
hosts were different: Intel Xeon 6975P-C (GenuineIntel) and AMD EPYC
9V74 80-Core Processor (AuthenticAMD), both AVX512. Actual preflight
archives 16383911001 and 16383235974 and comparison archive 16382112923
were downloaded and their exact API ZIP hashes verified:
7cb8219b4fe1af65ec559b0f68450ddc2905db615d7a72cb88f40ff00a15d1df,
001c49ac06e93ad614626abe0e3aee6d4d5a6cc5fc1ae99b5f1ec858bd86c136,
2a5f5a7a4462cc170a237e1df8abae7314996648ea28d74f97bf9dbfc3efe101.
The three synthetic binding files match; six journals and the report
differ. Every mode shows cross-host gradient/optimizer/model differences
for all three seeds, with identical within-job repeated stage fields.
Both observed production profiles report one intra-op and one inter-op
thread, MKLDNN off. Hardware fingerprints differ. This is evidence of
heterogeneous-host drift, not a controlled identification of the
specific native kernel or proof that an arbitrary same-model CPU is
reproducible. Preserve both the previously successful f8 and failed
f9 results. Do not relax either strict comparison or approve the f9
candidate from the earlier successful observation alone.

## Actual execution path

The new entry is `python -m scripts.run_curriculum_production`. The
legacy adapter remains a compatibility deny-only endpoint. The new
entry denies before opening supplied paths if the reviewed enrollment
list is empty (as it is in this revision). No CLI flag, arbitrary policy,
synthetic grant or unsigned approval request may enroll a manifest.

A future reviewed deployment must explicitly enroll the canonical
manifest digest in curriculum_enrolled_manifest_pins.py. A manifest
must have schema sagallm-curriculum-deployment-enrollment-v1 and scope
PRODUCTION. It contains an exact production execution request (schema
sagallm-curriculum-production-execution-request-v1), two-role grant
policy, all twelve independently reviewed evidence hashes, separate
Ed25519 revocation key, absolute protected revocation/ledger/output
paths and release_sha256. The request binds the original f6 approval
request, one f1 contract, exact f8-style runtime profile, full ordered
Validation tensor pin, evaluation proposal, wheel lock and release.
The release digest covers Python source files in src/sagallm and
scripts, excluding only the separate reviewed root-pin module.
It is not a complete supply-chain/OS measurement.

No production manifest or key is shipped. To prepare a real
enrollment, first complete all reviews and obtain the exact reviewed
release hash, runtime profile and Validation tensor hash in a
separately approved preparation environment. Do not derive trust
from a self-generated hash or populate placeholders with fake evidence.
The external review must approve the deployment itself, including
immutable source/import path, installed wheel contents, Python,
OpenSSL, native math libraries, OS image, CPU fingerprint, trusted
clock and revocation publication, protected filesystem and rollback
controls. The CLI verifies exact archive wheel bytes and installed
distribution versions, not all installed executable bytes.

Revocation envelopes contain snapshot, issued_at, expires_at, sequence,
signature. Sign the canonical JSON object with domain
"SagaLLM production revocation snapshot v1" and body equal to the
envelope excluding signature. Unix seconds must satisfy
issued_at <= now < expires_at and lifetime <=300 seconds. The
snapshot uses the existing daily revocations schema with UTC date.
The independent revocation key must differ from both grant keys.
Verify signature, expiry, same-date snapshot, sequence/equivocation
and in-process clock rollback at boundaries. The local clock and
initial sequence anchor still require external trust. Local
reservation is not a distributed lock or rollback-proof service.

After enrollment and genuine grant verification, the CLI reconstructs
the exact pinned parent and one selected 64-group TRAIN contract,
checks raw Validation membership and encodes its 228 rows without
truncation. It requires the separately approved tensor digest,
constructs the pinned production runtime and reserves the grant
before invoking the shared engine. Output is an exclusive directory
under the enrolled owner-only output root, named by contract SHA.
Continuous runtime and authorization checks occur before/after updates,
at microbatches, before Validation batches, checkpoint and completion.
New production checkpoints and completion reports have distinct schemas;
journal reservation binding is explicitly NOT authenticated attestation.
No TEST scoring, auto-resume, generated Java execution or promotion.
On failure do not reuse the grant or partial output.

## Validation in this PR

The dedicated CI runs an actual selected-contract input preparation
for seed 17 treatment: 64 prepared TRAIN groups and 228 raw Validation
members, with historical forward and AdamW.step patched to raise.
No historical validation encoding/scoring is done. It tests CLI denial
before input access, release drift, ephemeral signed revocation expiry/
tamper/rollback, reserved journal metadata, and previous synthetic
engine/grant/runtime/trace regressions. It never inserts an enrollment
or runs the production allow path. The actual allowed production path
is implemented but not exercised or independently reviewed.

## M2.8 remains blocked

- Complete 24 rights and 16 semantic decisions with genuine reviewers.
- Verify canonical/parent rights and training lineage independently.
- Approve experiment and evaluation protocols and independent benchmark
  (Issue #36); do not use TEST for checkpoint selection.
- Establish stable exact replay on an approved fixed CPU/native stack,
  approved complete platform lock and release integrity.
- Review production implementation and enroll trust policy, revocation
  service, secure clock/ledger and exact per-contract grant.

Issue #22 remains open. No real training, real held-out scoring,
checkpoint publication or promotion was performed by this PR.
