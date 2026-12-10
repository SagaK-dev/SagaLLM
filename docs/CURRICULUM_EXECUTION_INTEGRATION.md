# M2.7-f9: signed execution integration, still NOT_AUTHORIZED

## f9-a/b: observed f8 results

PR #139 at de0c3c9d576f10d8c7460b8ddad5bb8019f03cc7:
runtime admission workflow 48503973635 succeeded, with observe jobs
149005017888 and 149005018435 and compare job 149005814151.
Legacy f6 workflow 48503973386 failed its exact-match gate again.
Do not reinterpret that failure as a pass.

Downloaded all six pinned archives (see audit_curriculum_f9.py).
Their ZIP sizes and SHA-256 digests match the GitHub API records.
The two candidate matrices contain 19 byte-identical members;
independently recounted 12 journals, 768 recorded returns and 2328
hash-chained events. Both production preflight reports are byte-identical,
with nine matching contract/profile pairs and 576 prepared groups.
The profiles were observed on Intel Xeon 6975P-C / AVX512, one intra-op,
one inter-op, MKLDNN disabled. They are not enrolled or approved.
The f8 factorial comparison detected no first-update differences
for the three seeds under any of the four settings on the observed
two runners. The older f7 observed differences on AMD EPYC 7763.
This is not a controlled Intel-vs-AMD experiment. The latest legacy
failure changed torch_interop_threads from 4 to 2 in all three profiles,
with otherwise identical recorded environment fields and contracts.
It does not establish the cause of the earlier failure on matching
recorded environments.

The f9 audit independently rechecks the two candidate matrices,
their comparison report, both production preflights, legacy failure
and nine f1 contract pins. It emits an unsigned candidate that binds
the f6 request, wheel lock, evaluation proposal, hardware and nine
runtime profiles. Exact-match evidence is limited to the observed
synthetic runs; full platform lock and root cause remain NOT_ESTABLISHED.
The candidate SHA-256 (excluding its own field) is
9f9328223533d1c77b5391bee2304ab4b4f1238cebe66416e764dc5731926286.
The candidate is PENDING, not an allow list or new policy.

## f9-c/d: integrate runtime, grant reservation and engine

Extract the shared live model/optimizer/contract/profile/RNG checks
from the synthetic RuntimeGuard. The ProductionRuntimeGuard can
inspect the same live invariants plus hardware pin, but its actual
update methods still deny. No historical model is forwarded or updated.

The signed rehearsal uses only a tiny synthetic model and explicit
synthetic request scope. Bind contract/profile and exact validation
tensor hashes to the request; verify both Ed25519 signatures and reserve
the exact request/contract in the local ledger. Recheck pinned current
revocation snapshot, date validity, reservation file bytes/permissions,
request and runtime state at execution boundaries. Require rechecking
immediately before forward and optimizer after lifecycle callbacks.
The engine validates its state before validation, checkpoint and final
completion and persists reservation/request hashes and lifecycle counts
in the atomic completion report. There are 204 lifecycle checks in a
complete signed 64-update fixture run.

Five new synthetic tests cover the full signed engine with 64 updates,
revocation just before optimizer (zero returns), revocation immediately
after optimizer (outcome uncertain, no counted receipt), mutated
validation input before reservation, and a missing reservation marker
before first forward. A failed run must have no complete marker; no
automatic retry or resume. No genuine keys or approval in the repository.
The clock/revocation provider is a synthetic fixture in tests, not an
external trust service. Checks are at synchronous boundaries, not
asynchronous interruption of an optimizer call. A local ledger is not
a cross-machine distributed authorization service and must be protected
from deletion, rollback and replacement.

The public run_production_curriculum and reserve_production_grant
entries remain deny-only. This work tests the integrated execution
path with synthetic data. It does not activate production, approve
a policy, or constitute the final production adapter.

## f9-e/f: remaining admission conditions

The previously delivered pending review pack contains 24 component
rights decisions and 16 exact-row semantic decisions, all pending.
Require genuine reviews, separate canonical and parent rights review,
identity and policy enrollment, independently trusted clock/revocation,
platform image and native library approval, parent/runtime fingerprint
approval, formal experiment and evaluation protocol approval,
independent benchmark (Issue #36), reviewed production execution path
and explicit scope-limited training grant. The same-host-type candidate
is not approval to run on arbitrary hosted runners.

The new dedicated workflow checks fixed artifacts, replays archived
wheel bytes and runs signed engine plus grant/runtime/trace regression
tests. It does not remove the legacy f6 exact-match gate. No actual
training, canonical validation or TEST scoring, generated Java code
execution, checkpoint publication or promotion. Issue #22 stays open.
