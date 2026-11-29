# M2.7-b: matched-budget curriculum pilot design (blocked)

This is a prospective design, not an approved experiment, dataset adapter,
training workflow, or claim of improved model performance. It follows PR #119
at `8d4c0b4aa460325cfe2286568a71e4524dfe1cbf`. Dedicated audit run
46214116857 and CPU CI 46214116758 succeeded. The former published artifact
15291041683 (ZIP SHA-256
`b32a0a29af84bb6bc52c136505716a2fc512247caef216f8f06d02bb802ec6c5`).
The successful audit job logged member SHA-256
`6689c8f776bdf6900a27707d5062ff6b2b9360b19b72b9f74171d2263d7f0401`.
The new audit must verify both digests and replay all four upstream archives
and full Git history; no replacement archive or regenerated pin is accepted.

## Proposed small CPU pilot

| Arm | Planned updates per seed | Planned example slots |
| --- | ---: | ---: |
| Frozen parent baseline | 0 | 0 |
| Canonical-only control | 64 | 256 canonical |
| Canonical with curriculum replacement | 64 | 240 shared canonical + 16 curriculum |

Use three proposed seeds (17, 29, 43), batch size four and context 384.
Each of the 16 exact bilingual candidate rows appears once in the treatment
schedule, with one replacement in each 16-slot block. The candidate order
is determined by a domain-separated SHA-256 ranking; the canonical slot
numbers in both arms align. No actual canonical row is mapped, sampled or
materialized. The control's abstract slot identities are identical across
seeds, not its future row identities. A seed-specific canonical mapping
must be frozen and shared across paired arms before any run. The baseline
must be the same exact parent for both arms and all seeds.

This estimates the effect of replacing 16 slots, not adding more training
compute, and cannot isolate every possible curriculum feature. Equal updates
and example slots do not ensure equal supervised tokens, gradient scale,
wall-clock budget or family diversity. A separate exposure audit must
measure and report those differences; any token-matched comparison needs
its own registered protocol. Three seeds and 64 steps are proposed pilot
settings, not optimized parameters or a statistical power guarantee.

## Unfrozen gates

The metadata report leaves nine inputs null: parent checkpoint, tokenizer,
canonical manifest, canonical schedule mapping, optimizer/LR schedule,
validation membership, test membership, environment lock and trusted review
authorization SHA-256. All six readiness blockers remain. No rights or
semantic sign-off is inferred. Before any real run, freeze exact candidate
and canonical rights clearance, verify no train/validation/test family or
semantic leakage, bind the trusted review decisions, implement and review
a fail-closed adapter, and pin the input/output artifact identities.
If any candidate is rejected or modified, create a new reviewed membership
and revise the design; do not silently reduce or substitute candidates.

Use the same validation schedule for paired runs; choose checkpoints only
by a predeclared validation metric, with deterministic tie-breaking and
no test-based selection. Freeze identical held-out rows and generation
settings before scoring. Report response-only loss with supervised token
denominators, exact reference equality and compile-only outcomes, paired
per-example differences, failures, actual per-arm row/token exposure,
optimizer steps, stop reasons and best/last checkpoint hashes. Do not
execute model-generated Java on Actions runners. Independent evaluation
requires genuinely independent and rights-reviewed tasks and separate
isolated behavioral infrastructure. This document does not establish
semantic independence, statistical significance or coding ability.

## Reproduce

Retrieve the five exact archives from the authenticated Actions API, with
names used below, and use a full checkout:

```sh
PYTHONPATH=src python -m scripts.audit_curriculum_pilot_design --refinement refinement.zip --provenance provenance.zip --reference reference.zip --boundary boundary.zip --readiness readiness.zip --repo . --output pilot.json
```

The same invocation with `--require-executable` must fail. CI checks exact
byte reproducibility, negative tests and the blocked status. Output contains
only metadata and abstract schedule digests; it cannot train, load weights,
export data, score TEST or promote a model. Issue #22 stays open.
