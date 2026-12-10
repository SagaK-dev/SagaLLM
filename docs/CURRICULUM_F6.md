# M2.7-f6: archived rehearsal verification and remaining admission scope

## Observed evidence (2026-12-10)

PR #136 head 766e9e3ae719d0575edb4657ef12b78dffc38c69 has seven successful
hosted workflows: 48253123919, 48253123662, 48253123650, 48253123707,
48253123859, 48253123648, 48253123738. Dedicated job 148128166764
reported 30 locked distributions, 39 regression tests and 384
synthetic optimizer returns. Artifact 16259184406, 298934 bytes,
ZIP SHA-256 9a5dd5501e32e4d4d46ee48469484dea80f8a199911d392ffb6e22d4fc26b04f,
was downloaded and inspected outside the original job. The archive
expires 2027-03-09; preserve the exact bytes before expiry.

An independent standard-library inspection of the downloaded artifact
recounted all three byte-identical pairs of traces:
64 updates, 320 rows, 960 response labels, 96 microbatches, 3584 padded
positions, 194 events per trace; totals across six traces are 384,
1920, 5760, 576, 21504 and 1164 respectively. Validation at 0/16/32/48/64
is tied to the recorded state receipts; all three selections are 64.
This verifies the recorded hash chains and counts, not the underlying
gradient tensors or cryptographic attestation of actual computation.

| Seed | Initial synthetic validation | Selected loss | Synthetic final check |
|---|---:|---:|---:|
| 17 | 3.4533364669136377 | 3.448498767355214 | 3.4431756061056387 |
| 29 | 3.4533364669136377 | 3.447952768077021 | 3.444714587667714 |
| 43 | 3.4533364669136377 | 3.4484538202700405 | 3.444587873375934 |

The f5 fresh-preflight, installed and platform files have identical
hashes to f4. The historical parent was reinspected without forward:
state SHA-256 cea5e2017b62ae42b16cd44b2368f7530b71c8915a52e56027aa72f76dd842ed,
topology SHA-256 d073c85030639f84e7879412825b9fe2fb1bcdba2b9eb1631a85f0906bc2f57b.
The exact 1,722,048-parameter model configuration is now observed twice.
The evaluation proposal SHA-256 is
4199c914a96700b8d78719d77389732ff245d9e0451e384bc878d6d056bc5bbf.
These are evidence pins, not approved experiment settings.

## New independent audit

audit_curriculum_f6.py imports only standard-library code and the
stdlib f5 archive reader. It verifies the f5 ZIP and all 14 member
hashes from the hosted log, checks six complete journals independently
of the training/trace implementation, binds validation records to state
receipts, rehashes the evaluation proposal, and reads the pinned f1
archive 15970118410. The unsigned request binds nine actual contract
digests and trace-plan digests (576 planned updates), candidate
membership, exact parent state, wheel lock, platform record and
evaluation proposal. Its PENDING state is mandatory and is not a grant.
The updated hosted workflow repeats the synthetic experiment in a
separate hosted run, compares ten report/trace/binding files to their
archived hashes, reports drift and fails if any differ. A passing
separate-run comparison still does not establish determinism across
arbitrary CPUs or operating systems. Failure artifacts are diagnostic,
not success evidence.

```sh
python -m scripts.audit_curriculum_f6 \
  --archive f5-rehearsal.zip --contracts f1-contracts.zip \
  --output f6-audit.json
```

The optional --fresh directory is for the fresh workflow outputs;
--require-executable always refuses before archive access. Five new
negative-path tests are provided. No external dependency is needed
for archive-only verification.

## Remaining conditions and responsibilities

| f3 gate | Current technical evidence | What still blocks |
|---|---|---|
| Technical contracts | Nine pinned contracts and synthetic integration | No production exposure claim |
| Candidate rights | 24 pending component decisions | Rights reviewer evidence |
| Candidate semantics | 16 pending exact-row decisions | Semantic reviewer evidence |
| Reviewer trust | Ed25519 verification exists | Real identities, distinct roles, keys, trust pin and revocation |
| Canonical/parent rights | Exact bytes and parent fingerprints | Human rights and lineage review |
| Experiment approval | Unsigned request binds settings and compute mismatch | Maintainer/research approval |
| Environment | 30 wheel hashes, exact observed platform record | Approved OS/Python/CPU/BLAS and bootstrap lock |
| Parent initial state | Two matching observations | Approval of exact fingerprint and provenance |
| Production adapter | Synthetic guarded updates; deny-first boundary | Reviewed real adapter and actual scoped grant mechanism |
| Validation protocol | 228-row static membership and pinned proposal | Formal protocol approval; no real scoring |
| Test protocol | 228-row static membership and pinned proposal | Formal freeze before scoring; no TEST selection |
| Independent benchmark | Infrastructure only | Issue #36, real licensed tasks and two reviewers |
| Explicit grant | Unsigned PENDING request | Trusted scoped authorization; no allow path |

Do not change the f3 twelve blocking gates to PASS from these
observations. The request records the intended scope for review,
not a mechanism to authorize execution. The existing private review
generator and signature verification remain the appropriate path for
genuine review evidence. Do not put private identities, signatures or
keys in public CI. No real training, canonical evaluation scoring,
generated Java execution, model promotion or Issue #22 closure.
