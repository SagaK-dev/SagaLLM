# M2.6-l: Semantic refinement proposals

Base: PR #116 head 9ea69eae51b747f3042103992c7379c4767c9a14.
Prior semantic audit 46204511544 and CPU CI 46204511553 both passed.
The three input archives (14738368209, 15264601685, 15286688230) are
pinned by byte size and SHA-256. Reconcile the exact semantic report using
the prior binding audit. Extract only the pinned tokenizer; no checkpoint
is deserialized. Measure all 16 previous selected prompts again, and every
new alternative, using the existing admission, exact mask, EOS, roundtrip,
boundary and static canonical overlap checks.

## Scope

Five flagged rows have 11 ordered new options. Eleven other rows retain
identical task, response and candidate-row hashes. All eight Java sources
remain unchanged. A failed option is recorded, not truncated. Selection
uses the first technically eligible option; no old wording fallback.
A full membership hash is emitted only if all 16 rows fit.

- Rolling edit distance: explicitly require alternating 1-D DP rows.
- Japanese BFS: use ordered endpoint notation and explicit unreachable
  condition rather than a-b and an unspecified impossible case.
- Japanese Floyd-Warshall: measure a Japanese output formulation first.
  The next two alternatives retain mixed-language output wording; these
  remain a bilingual readability review focus, not a resolved human finding.
- English BFS and Floyd-Warshall: explicitly specify -1 when unreachable.

## Reproduction

Download the three exact artifacts via the authenticated GitHub API.
```sh
PYTHONPATH=src python -m scripts.audit_algorithm_semantic_refinements --parent-zip parent.zip --clarified-zip clarified.zip --semantic-zip semantic.zip --output semantic-refinements.json
PYTHONPATH=src python -m unittest discover -s tests -p test_audit_algorithm_semantic_refinements.py
```
The dedicated workflow repeats the complete report and requires byte
equality. It exports metadata only. Expired or altered inputs block replay.
The canonical TEST split is read for static hash/signature comparison only,
not tokenized or scored. No Java execution, model loading or training.

Human semantic and rights review remain REVIEW_REQUIRED; semantic
independence NOT_ESTABLISHED, training admission NOT_AUTHORIZED, independent
evaluation NOT_RUN. No promotion or Issue #22 closure. A successful technical
audit is not authorization to train, and mixed-language readability may
remain unresolved. Reviewers must bind decisions to the new exact hashes.
