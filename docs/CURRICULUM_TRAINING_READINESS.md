# M2.7-a: cumulative curriculum pretraining readiness

This is a **blocked** readiness checkpoint, not an authorization or a
training run. It follows M2.6-m (PR #118, head
`3e5deadc922e516d3bf25d9b27f285fc1eb5c17c`). The dedicated provenance
audit 46213675479 passed. The historical reference and boundary reports
are bound to the current source bytes; the 96 development and 80 boundary
comparisons were previously executed, not rerun in this stage.

## Pinned evidence

| Artifact | Scope |
| --- | --- |
| 15257146273 | Original 16 row identities and 96 fixed-reference comparisons |
| 15258415001 | Compact row identities and 80 fixed-reference boundary comparisons |
| 15288796645 | All 16 refined technical selections, context 384 |
| 15290548579 | 24 rights components and 40 pending review decisions |

The audit regenerates original row and prior compact candidate hashes,
recalculates the 96 historical expected oracle hashes, checks all 80
archived boundary hashes and pair agreement, and reproduces the pending
rights inventory and template. The boundary expectations are reconciled
against the pinned archive, not freshly executed. Full Git history is
required to verify four added-file ranges and one changed-file range.

| PR | File | Observed change between exact PR base and head |
| --- | --- | --- |
| #107 | java_algorithm_curriculum.py | added |
| #112 | java_algorithm_compact_tasks.py | added |
| #114 | java_algorithm_clarified_tasks.py | added |
| #115 | java_algorithm_clarified_tasks.py | changed |
| #117 | java_algorithm_refined_tasks.py | added |

These observations establish Git object lineage only. They are not actual
authorship, first-creation time, copyright ownership or license proof.

## Reproduce

Use a full repository checkout containing the pinned commits, and download
the four exact ZIPs through the authenticated GitHub API. Then run:

```sh
PYTHONPATH=src python -m scripts.audit_curriculum_training_readiness --refinement refinement.zip --provenance provenance.zip --reference reference.zip --boundary boundary.zip --repo . --output readiness.json
```

Adding `--require-ready` must exit nonzero. Successful audit CI means the
blocked report was reproduced, not that a model is ready to train.

## Release criteria and experiment planning

| Required gate | Current state | What must change |
| --- | --- | --- |
| Exact candidate bytes, 384 positions, loss masks/EOS | pinned technical evidence passes | any revision requires a new complete replay |
| Eight fixed reference sources | historical evidence bound | fresh execution only if required; no model-generated code on host |
| Rights | 24 pending | verify exact evidence and authorized rights reviewers |
| Semantics | 16 pending | genuine bilingual review; resolve Japanese Floyd readability |
| Reviewer trust | NOT_ESTABLISHED | maintainer-controlled approved identities and independently authenticated decisions |
| Approved curriculum adapter | not implemented | design read-only preflight and enforce authorization before dataset materialization or model loading |
| Independence | NOT_ESTABLISHED | family-disjoint, independently authored evaluation, review semantic overlap and freeze test set |

Before a prospective CPU SFT experiment, freeze a parent checkpoint,
tokenizer, canonical corpus manifest, approved curriculum membership,
split policy, optimizer schedule, budget and seeds. Register baseline,
control (canonical-only) and treatment (canonical plus approved curriculum)
with identical parent and comparable optimizer/example exposure budgets.
Predeclare response-loss and compile-only comparison on the same locked
held-out rows, record actual exposure and output hashes, and keep independent
evaluation separate. These are design requirements, not a finalized run
configuration or approval. Do not choose a model using the final TEST set.
Generated Java execution stays out of Actions and requires separately
reviewed isolated infrastructure.

Current state: NOT_AUTHORIZED, independent evaluation NOT_RUN, model
selection prohibited. No training, weight loading, dataset publication,
heldout scoring or Issue #22 closure. No claim about rights to unrelated
historical data. Do not treat this audit script as an enforcement hook in
every possible training entry point.
