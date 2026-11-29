# M2.7-d3: alternative response-token-matched control

PR #123 proved the fixed-16-row control cannot match the 3,654 candidate
response tokens (maximum 2,032, unavoidable gap at least 1,622). Its
successful run 46227783025 and artifact 15296438318 are pinned and replayed.

Retain the 240 common rows, exact treatment membership and original 64
update groups. For each candidate slot, find a distinct-row subset of
canonical TRAIN rows with exactly the candidate's supervised-token count.
Do not truncate or mask extra response labels, duplicate examples, or
read evaluation metrics. A positive-length bounded subset-sum dynamic
program finds a minimum-cardinality witness for each slot in order.
Earlier slots and all common rows are excluded. This is a sequential
construction, not a proof of a globally minimum or globally feasible
schedule if a later slot fails. Every successful witness proves its
own exact sum, and all 64 paired update totals must match.

The proposed new third arm changes the control row count and may change
its family distribution, sequence positions, microbatch count and compute.
Keep the original slot-matched control as a separate comparison. Do not
interpret a difference as a pure causal effect of curriculum quality.
The third arm would require variable-length update groups, microbatches
of at most four rows, sum-reduced response cross-entropy divided by
the entire update's supervised-token count, and exactly one optimizer
step per group. This contract is prospective, not an implemented trainer.
Do not average per-microbatch means; that would alter weighting.
Before adopting it, implement and test gradient accumulation and trace
actual tokens, updates, stop reasons and padding separately. A token
match does not imply compute, gradient, family, or independence matching.

Use the command in CURRICULUM_TOKEN_BUDGET.md with the module
scripts.audit_curriculum_token_matched_control and add
--feasibility feasibility.zip (artifact 15296438318).
The report contains only metadata and hashes. No training, weight
deserialization, TEST encoding or scoring, Java execution, independent
evaluation, rights approval, dataset publication or promotion.
The executable gate remains blocked and Issue #22 remains open.
