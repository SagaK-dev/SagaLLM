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

### Japanese Floyd wording for bilingual review

PR #119's [readiness audit](https://github.com/SagaK-dev/SagaLLM/actions/runs/46214116857)
and [CPU CI](https://github.com/SagaK-dev/SagaLLM/actions/runs/46214116758)
passed at `8d4c0b4aa460325cfe2286568a71e4524dfe1cbf`. The archived
membership remains the subject of the M2.7-a report. A separate proposed
membership changes the task text for `unweighted_graph_distance-floyd-ja`.
The [pilot design in #120](https://github.com/SagaK-dev/SagaLLM/pull/120) binds
the archived membership. Substitution in that design would require new input pins.

| Wording measured with the fixed Java answer | Sequence positions |
| --- | ---: |
| Archived prompt using “print min hops(a,b)” | 384 |
| Explicit Japanese reference with “最短辺数を出力。到達不能は-1。” | 445 |
| Proposed compact wording below | 384 |

`Floyd: V=[0,n); n=1..20 m=0..190 無向(u v)*m a b -> 最短辺数(不通=-1)`

**査読時の確認点**　固定した参照解答は、先頭の n, m、続く m 組の無向辺、最後の頂点 a, b を読み、
Floyd–Warshall 法で a から b までの最短経路の辺数を出力する。
新しい文面だけを読んで、入力順と両端の頂点を特定できるか、「Floyd」が指定の手法を指すか、
「不通=-1」が到達不能時の出力だと読み取れるかを確認する。
例えば無向辺が 0–1 と 1–2 のとき、2 から 0 の答えは 2。
孤立頂点から他の頂点への答えは -1、始点と終点が同じなら 0。

All 16 archived measurements are replayed before measuring the revision.
The response and EOS occupy 292 supervised tokens. The [measurement
report](../experiments/floyd_ja_prompt_review.json) records both membership
digests and the candidate row digest to identify the exact wording under
review. A reviewer decision for the previous digest cannot be applied to the
revision. The [bilingual worksheet](FLOYD_JA_BILINGUAL_REVIEW.md) and the separate proposed review packet now bind that revision. Human semantic and rights decisions remain pending.

To reproduce with the refinement audit's dependencies and the original GitHub
Actions ZIPs (parent 14738368209, refinement 15288796645), run:

```sh
PYTHONPATH=src python -m scripts.audit_floyd_japanese_prompt --parent-zip parent.zip --refinement-zip refinement.zip > floyd-review.json
cmp experiments/floyd_ja_prompt_review.json floyd-review.json
```
