# M2.7-f3: aggregate curriculum admission audit

A successful audit is a blocked decision, not permission to train.
This stage intentionally has no allow path. Both the previous rights
gate and the signature verifier remain deny-only.

## Pinned evidence

| Evidence | Run | Artifact |
|---|---:|---:|
| Refinement | 46208275460 | 15288796645 |
| Provenance and pending review template | See pinned readiness source | 15290548579 |
| Pretraining readiness | 46214116857 | 15291041683 |
| f1 execution contract | 47608919682 | 15970118410 |
| f2 runtime audit | 47622228157 | 15976465163 |

The f2 archive is 1726 bytes, ZIP SHA-256
4675272bdaf96d46d56c1ebdd4d156b4944324cc90e9a88913d4eb3969e4b3f4
from GitHub artifact metadata; member SHA-256
827f561bb08aa9bf466a3a22722d79b7d7e4e2b0a1afbcbc2a7a83be5c97569e
from job 145995660260 (head 7efcd8d224e80bbdbd14ce55b5bc5cc74dd41f10).
The hosted f2 job ran eight runtime, eight trace and four contract
tests and verified nine blocked f1 contracts. No real model was loaded.

The aggregate audit verifies exact archive/member bytes, regenerates the
candidate inventory and compares the pending template, checks nine
arm/seed identities and 576 planned updates, rehashes each execution
contract and trace plan, compares f1 and f2 bindings, and rejects scope
escalation. This is not a fresh replay of every upstream training or
reference execution. All counts are planned or archived, not real exposure.

## Human and technical closure checklist

| Gate | Required next evidence | Responsible role |
|---|---|---|
| Candidate rights | 24 component decisions and actual training permission | Rights reviewer |
| Candidate semantics | 16 exact-row reviews, including mixed-language Floyd | Semantic reviewer |
| Reviewer trust | Real identities, roles, competence, distinct keys, independent pin and revocation | Maintainer |
| Canonical and parent rights | Separate rights and lineage review | Rights reviewer |
| Experiment approval | Exact contracts, LR/AdamW, compute mismatch and stopping rules | Maintainer/research reviewer |
| Environment | Approved runtime and wheel/image digest lock | Runtime reviewer |
| Initial model | Verified parent configuration and tensor evidence | Model reviewer |
| Production adapter | Actual seed/optimizer/model binding and deny-first entry point | Engineering reviewer |
| Validation | Frozen identical rows and selection rules | Evaluation reviewer |
| Test | Frozen final protocol; no model selection on TEST | Evaluation reviewer |
| Independent benchmark | Issue #36: 5-12 independent licensed tasks, two real reviewers | Independent evaluators |
| Training grant | Explicit scoped grant using a separately reviewed mechanism | Maintainer |

These are proposed closure roles, not assigned people or verified approvals.
The original 24 rights and 16 semantic pending counts are historical
archive facts, not claims that no private decisions could exist today.
Issue #22 remains open. Issue #27's compile regression is not resolved
by this audit. Do not claim coding improvement on compile-only evidence.

## Reproduction

Use the five exact pinned archives and run:
```sh
PYTHONPATH=src python -m scripts.audit_curriculum_admission \
  --refinement refinement.zip --provenance provenance.zip \
  --readiness readiness.zip --contract contract.zip --runtime runtime.zip \
  --output curriculum-admission-audit.json
```
The dedicated CI compares two report generations byte-for-byte, verifies
the executable flag rejects before any reading or output, and uploads
only metadata. Missing or altered evidence fails the audit.

Optional private review verification runs locally, never in public CI.
Use all six extra arguments: --packet, --evidence-dir, --policy,
--expected-policy-sha256, --envelope, --as-of. Obtain the expected policy
pin and current UTC date through trusted channels independent of the
submitter; do not accept a self-asserted pin. See
java_curriculum_review_signatures.py for exact packet format. No private
keys are needed or accepted. Keep the optional output private; it
contains packet and policy hashes, not reviewer names or evidence
contents. Valid signatures demonstrate key possession only and cannot
establish actual human identity, legal authority or training approval.
Even a fully signed packet leaves all human/production gates blocked.

No real curriculum optimization, historical checkpoint deserialization,
TEST scoring, generated Java execution, publication or model promotion.
