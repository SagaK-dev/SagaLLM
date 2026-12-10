# M2.7-f8: runtime admission preparation

## f8-a — verified f7 evidence

PR #138 head e58063aa3382ee4d5d910d39b6d31aa246c85ac2 has eight
successful hosted runs: 48500831995, 48500831371, 48500831253,
48500831197, 48500831218, 48500831224, 48500831459, 48500831258.
Production preparation job 148994430743 reported 576 prepared groups
and 25 passing tests (5 engine, 4 grant, 8 runtime, 8 trace). Artifact
16379798660, ZIP SHA-256
bfe403bd85e76740ad78755aef392bf89ea8dddc2417e4de2b52fc9faf4cb15d,
contains four pinned members. The separate rehearsal job 148994428902
produced artifact 16379193500, ZIP SHA-256
b168df0338f04375f4337105da88d97a9a74239cdcb1b94a6e2780175d5ef35f:
all ten synthetic report, trace and binding members matched the
original f5 artifact. Keep the earlier failed f6 run 48496377534 and
artifact 16378175132. This is intermittent match, not a resolved cause.

## f8-b — controlled CPU diagnostic

The f7 first-update records identify AMD EPYC 7763 / AVX2. Changing
intra-op threads and MKLDNN jointly changed the pre-clipping gradient
fingerprints for seeds 17 and 29, not 43. Scalar loss and clip norm
were equal in the compared modes. This neither identifies the original
cross-run cause nor demonstrates acceptable tensor equivalence.

The new workflow uses two separate hosted jobs, each with exact f4
wheel replay. In each job compare four conditions (1 or 2 intra-op
threads, MKLDNN off or on), with inter-op threads fixed at one and
two fresh processes per condition. Compare gradient pre/post clip,
model and optimizer fingerprints, loss and clip norm. Report hardware
and single-factor comparisons; no causal claim without further evidence.
Each job also runs the 384-update synthetic rehearsal under a preselected
candidate (one intra-op, one inter-op, MKLDNN off). The compare job
checks the API-provided ZIP sizes and SHA-256 and independently
recounts both sets of journals. All ten candidate report/trace/binding
files must match. Preserve diagnostic comparison on failure. Do not
replace f6's original strict gate or claim arbitrary-CPU/OS determinism.

## f8-c — production update-zero runtime guard

The new ProductionRuntimeGuard is distinct from the synthetic guard.
Bind exact production contract/plan, v0.18 checkpoint and tokenizer/
manifest pins, parent tensor and topology SHA-256, 1,722,048 parameter
count, expected RNG, fresh AdamW options/state, deterministic CPU/FP32
environment and observed CPU/dispatch/parallel build fingerprint.
Reconstruct all nine schedules and 576 groups using the existing
pinned f7 preparation, compare their counts and digests with the
archived f7 report, and run the update-zero guard on the actual
read-only restored parent. Check RNG/profile mutation rejection.
The audit mocks historical forward and AdamW.step to fail on any
attempt; update checks always deny. Profiles are observations, not
independently approved trust anchors. The historical model is not
updated. No real validation or TEST encoding/scoring.

## f8-d — local reservation and revocation

verify_and_reserve_local requires the existing two-role Ed25519 grant
verifier and an independently pinned revocation snapshot for the
trusted UTC date. The POSIX ledger must be a trusted owner-only
directory (0700). Exclusively create a marker keyed by request and
contract, fsync the marker and directory. Even an empty or ambiguous
marker is never reclaimed; no automatic retry or resume. Reject reused,
expired, revoked or mismatched requests. The four new tests use
ephemeral keys only. The ledger is not a distributed lock or a secure
external clock. Independently establish its ancestors and storage,
trust anchors and revocation channel before deployment.

The public reservation and production runtime entry points are still
deny-only; no enrolled production policy exists. A successful local
reservation remains NOT_AUTHORIZED. Do not use this as an approval
token. A reviewed executable guard, real grant enrollment and
consumption by the production loop are unfinished.

## f8-e/f — human review and M2.8 decision

The existing provenance archive 15290548579 contains 24 rights and 16
semantic decisions, all PENDING, with exact membership. The successful
f6 artifact carries the unsigned nine-contract request SHA-256
a120c4ed12360046bed3e2923820017ba08aa2d20162cacc558b46125509f369.
Use actual human reviewers, actual license/permission evidence and
the private review generator. Do not publish sensitive review material
or keys. Canonical corpus/parent rights, experiment and evaluation
protocol approval, independent benchmark, full platform lock,
cross-run reproducibility and the production execution path remain
unresolved. The unsigned request and all CI metadata are not grants.
Do not start M2.8 or close Issue #22. No real training, held-out
scoring, generated Java execution or model promotion.
