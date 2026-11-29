# Algorithm curriculum semantic observations (M2.6-k)

This AI-assisted textual review compares the original Japanese/English tasks,
the exact selected prompt variants and the eight fixed Java reference sources
at PR #115 head `16f66a4c23da549ccb03c399f9d886c13ed50bbe`.
It is not a human review, independent assessment or rights authorization.
The two previous CI runs (46147746103, 46147746141) succeeded. The downloaded
artifact 15264601685 (5115 bytes) and its JSON member were SHA-256 verified:
`bded1ddbee9896d6d80fbe7c8cb4575ccd04e881d9111ef92704b109ab359e3e` and
`d2ec7ea34b7f245d7bca7ba8782cd33ba6d0f7dd8dabb8bcb37b43448b38c253`.
The membership digest remains
`6a4a4d8aa5de5df57a11530a7c610b61ea40877164b368f3c4cb4e77005778c7`.

## Review findings

No material mismatch identified in 11 rows under conventional mathematical
notation. Five rows retain wording review focus; this is not proof of a defect
or a human rejection. In particular:

- Japanese rolling edit distance: row update with 1-D DP is compatible with
  the implementation, but alternating rows is not explicit. A one-array
  in-place solution could satisfy the compact wording but not the literal
  original variant. Confirm or propose a revised alternative, then remeasure.
- Japanese BFS: the shorthand for impossible and the a-b notation require
  interpreting them as unreachable and a-to-b, respectively.
- Japanese Floyd-Warshall: min hops(a,b) and no path=-1 are mathematically
  meaningful, but the Japanese track uses English output notation. Confirm
  readability and integer vertex IDs. This option is already at 384 positions.
- Both English compact graph prompts: 'or -1' leaves the unreachable
  condition implicit, unlike the original. Confirm or tighten the wording.
- Japanese sort/merge interval row: count-first notation, integer endpoint
  pairs, half-open intervals and union length are consistent; zero intervals
  and empty intervals yield zero. Japanese range sums preserve inclusive,
  zero-based bounds and per-query output; [a-z]{1,20} preserves edit domain.

Source inspection: prefix difference and direct inclusive loops agree; the
interval implementations use sorting/merging or unit coverage; the two DP
implementations implement unit-cost Levenshtein; graph references use queue
BFS and all-pairs Floyd-Warshall. Both graph implementations preserve zero
for equal endpoints, including self-loops. The prior 96 development checks and
80 boundary comparisons are historical evidence, not executions in this stage.

## Reproduction

Obtain the exact artifact through the authenticated GitHub API, then:
```sh
PYTHONPATH=src python -m scripts.audit_algorithm_semantic_observations --audit-zip pr115.zip --output semantic.json
PYTHONPATH=src python -m scripts.check_algorithm_semantic_observations pr115.zip
```
The audit binds source module Git blob identities, selected option/task/source
hashes, original task hashes, candidate membership, languages and scope.
The workflow is read-only, downloads only the fixed metadata ZIP, and exports
a deterministic metadata report. No training dataset is exported. Expired or
modified artifacts must block the audit; do not silently substitute files.

## Human review and rights gate

For each of the 16 rows record the named reviewer's real identity (or
maintainer-controlled identifier), date, exact selected option, original task
SHA-256, selected task SHA-256, source SHA-256, decision and rationale. A
revision invalidates the old approval and needs a fresh admission audit.
For rights, record authorship/origin, permissions or applicable license,
evidence location and hash, permitted training/redistribution scope, and
responsible maintainer decision for each source and each language's task.
The curriculum module describes itself as original; that is a provenance
claim, not proof of rights. LICENSE, LICENSE.md and LICENSE.txt were not
retrievable at the reviewed head via the GitHub contents API; this does not
prove there is no applicable license elsewhere. Do not infer permission
from public access or from licenses of unrelated upstream datasets.

Keep semantic_review and rights_review REVIEW_REQUIRED, semantic_independence
NOT_ESTABLISHED, training_admission NOT_AUTHORIZED, independent_evaluation
NOT_RUN and model_selection_permitted false. No model loading, training,
TEST scoring, new Java execution, promotion or Issue #22 closure.
