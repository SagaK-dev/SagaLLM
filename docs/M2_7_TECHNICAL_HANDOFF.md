# M2.7-f13 technical handoff — review candidate, not authorized

## Verified state on 2026-12-10

PR #143 head ef69aee5a736ada6007f2164d0bbc1edc5a85b49: 9/10 hosted
workflows succeeded. Deployment handoff run 48545015223, job
149146737012, artifact 16405512684 (636065 bytes, ZIP SHA-256
ee4b6281efd2b99e5faab2f61012fc60d58f1ac3f1a056de42b55ac2744158f7)
passed 46 regression tests, 768 same-host synthetic returns and
the new production-size synthetic smoke. The latter used 1722048
randomly initialized parameters, 384 positions, 4 optimizer returns,
20 TRAIN rows, 100 response tokens, 6 microbatches, 6144 padded
positions, and 228 synthetic Validation rows at steps 0 and 4.
The 14-event journal was independently recalculated. Trace SHA-256
cf6060a7586b535a56a83f27c697f431f166c98afcff0b21cff9f061d21951f3;
report SHA-256
49f38455d246c054856e77346876b55305e1225cb532aec4a63b1aaf0000fab7.
Validation loss 7.60698068205011 -> 7.47648356200526 over artificial
rows, not a language/coding performance measurement. The actual
checkpoint bytes were temporary and are not in this metadata ZIP.

The fixed-host candidate was Intel Xeon 6975P-C, platform pin
244227da38e70f25e4c5fbce24f6bb09d82c393bb3fa266a05275443486b4fa7.
All ten replay files matched. This is another bounded same-host
observation, not a universal CPU guarantee. New candidate cross-job
comparison run 48545015180 passed (artifact 16405353092); the
legacy f6 replay 48545014968/job 149146736487 failed (artifact
16405547222, all ten members differ vs original). Preserve both
outcomes and the previous heterogeneous-host failures. Neither
the gate nor numerical acceptance is relaxed.

## Integration scope: do not mass-merge

GitHub compare at the observed main
fbb9dd2fc3286dd13d529b2755498573c6e11457 and #143 head shows
337 commits ahead, zero behind, 257 returned changed files
(including 54 workflow paths and 58 docs paths). All 63 PRs
in the direct stacked chain below were open drafts and unmerged,
with each successive PR base branch and base SHA matching the
preceding head. The branch chain is not the set of all open PRs.

Direct chain in oldest-to-newest review order:
- Historical evidence: #63–#75, #77–#82, #84.
- Trace and SFT mechanics: #87, #89–#93, #96, #98, #101, #103, #105.
- Curriculum content and context: #107, #109, #112–#120.
- Matched pilot and review gates: #122–#126, #128–#134.
- Final preflight and runtime: #135–#143.

Sibling PRs #76, #83, #85, #86, #88, #94, #95, #97, #99,
#100, #102, #104, #106, #108, #110, #111, #121 and #127
are not on that direct base/head chain. Their review and integration
status must be assessed separately; do not silently treat their
contents as included, superseded, or approved.

Recommended integration sequence (proposal, no merge performed):
1. Freeze the current main and candidate SHA; fetch/recheck bases
   and branch protections, preserve original branch references.
2. Start from #63 against main. Review the grouped changes in order
   above, including evidence scopes and every changed workflow's
   triggers, permissions, external inputs and possible execution.
   Inspect sibling branches separately for genuinely required fixes.
3. Prefer preserving ancestry with reviewed merge commits where
   policy permits; if a protected-branch policy requires linear
   history, use an explicitly reviewed alternative with commit and
   artifact mapping. Never assume old hosted runs cover new SHAs.
4. Before merging any group, reconcile conflicts, re-run relevant
   checks on the actual integration SHA, preserve failed evidence.
   A reproducibility gate failure requires resolution or an explicit,
   independently reviewed change in scope; never suppress it just
   to make CI green. Do not weaken approval checks.
5. Have human reviewers approve changes and merge through normal
   branch protection. Keep root enrollment empty. Integration of
   infrastructure does not imply permission to run training.

No rebase, force push, branch deletion, PR closure, merge or
main/README/STATUS performance claim is part of f13.

## Archive retention and operator checklist

The offline script `scripts/verify_curriculum_handoff.py` verifies
11 pinned original archive ZIPs from a private local directory,
including the parent archive, wheel lock report, f1 contracts,
refinement/provenance and successful/failed rehearsal artifacts.
Its exact blob was exercised locally against all eleven originals,
and same-size byte mutation and missing-archive negative controls
were rejected. It does not deserialize weights, execute a model or
access a network. It is not an approval validator or exhaustive
history archive. Keep original archive bytes (not repacked ZIPs)
privately before their hosted expiration dates. Do not redistribute
pending-rights materials. Actual wheel binaries and a trusted OS
image are not included.

Use:
    python scripts/verify_curriculum_handoff.py --archives /private/archives --output /private/retention-report.json

Follow CURRICULUM_DEPLOYMENT_HANDOFF.md and CURRICULUM_FIXED_HOST.md
on an independently reviewed, dedicated fixed Linux machine.
Prepare a verified wheelhouse using the archived f4 wheel lock and
secure the real immutable OS/VM image, CPU allocation, Python/native
libraries, clock and storage. Observe the actual private host rather
than reusing hosted platform pins. Generate private review materials:
    PYTHONPATH=src python -m scripts.prepare_curriculum_private_review --refinement /private/archives/refinement.zip --output /private/review
Use exact parent/Tokenizer/manifests, 9 contracts and review materials.
Human reviewers must independently establish all evidence before any
enrollment. Production entry remains disabled while ENROLLED_MANIFESTS
is empty. The approved Validation tensor hash needs separate reviewed
preparation; no canonical Validation encoding or scoring was performed.

## Final disposition

| Gate | State |
| --- | --- |
| Core mechanics, tiny enrolled fixture and production-shape smoke | VERIFIED_WITHIN_SYNTHETIC_SCOPE |
| Actual 9-contract read-only preparation | VERIFIED_PREPARATION_ONLY |
| Same-host replay | VERIFIED_BOUNDED_OBSERVATIONS |
| General cross-host reproducibility | NOT_ESTABLISHED |
| Fixed private host, OS image, native runtime and approved profile | PENDING_EXTERNAL |
| Source rights (24 components), semantic review (16 rows), parent/canonical rights | PENDING_HUMAN |
| Experiment/Validation/TEST protocols and independent benchmark | PENDING_HUMAN |
| Release integration/security review, trusted keys/clock/revocation, scoped grant | PENDING_HUMAN |
| Actual curriculum training, TEST, generated Java execution | NOT_RUN |

Freeze further speculative engineering unless a concrete failure,
review finding or real-host requirement justifies a change. The
next useful work is independent integration review and operator
execution of the preparation-only steps, not another nominal
milestone or synthetic success claimed as production approval.
M2.7 is a technical review candidate, not a completed release.
M2.8 remains NOT_AUTHORIZED. Issues #22 and #36 remain open.
