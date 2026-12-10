# Independent Java benchmark — human review handoff

Status: REVIEW_REQUIRED. Behavioral scoring: NOT_RUN.
Independence: NOT_ESTABLISHED. This document supplies no new tasks,
permissions, reviewers or benchmark approval.

## Minimum acquisition and review plan (Issue #36)

Acquire 5–12 externally human-authored Java 17 stdin/stdout tasks.
Target eight as a planning choice, not an acceptance threshold.
Keep the tasks, expected I/O, licenses and identities outside Git,
shared CI and all model training, development and selection. Do not
ask an assistant to generate replacement tasks or rephrase existing
SagaLLM families. The three existing draft examples are ineligible.

For each task, collect the following privately:

| Evidence | Responsible person |
| --- | --- |
| Exact task text, family, revision, author and original dated source | Human author / curator |
| Permission for evaluation and redistribution of prompts and I/O; no training | Rights holder |
| Input bounds, deterministic output, Unicode/locale assumptions, independently calculated expected stdout | Author |
| Ordinary, boundary, empty/minimal (when valid), maximal (when feasible), and adversarial valid cases | Author and reviewers |
| Review of prompt ambiguity, case correctness, rights, known exposure and structural overlap | Two distinct real reviewers |
| Dated review URL and exact task hash, coverage of every task | Both reviewers |

Use the existing suite format in JAVA_INDEPENDENT_IO_BENCHMARK.md.
Prepare the private task provenance and complete exposure inventory
according to JAVA_PRIVATE_INTAKE.md. The exposure inventory must
include actual pretraining, training, validation, test and development
exposures, with immutable file hashes. Unknown or omitted exposure is
a blocker, not a clean negative. Screen against historical families
and public/draft examples. Review all detected overlap leads; do not
substitute guessed disjoint families or merely alter status strings.

## Freeze and execution handoff

1. The curator retains original authored files, permissions, task
   hashes and both real review records privately. Reviewers must be
   distinct from each other and from authors as required by the
   intake preflight.
2. Freeze suite JSON, provenance JSON, inventory JSON and all
   referenced exposure files. Record independent SHA-256 pins before
   inference or test-result inspection. Run the existing private
   intake command with those exact pins. Any unresolved lead or
   missing exposure blocks the suite. PREFLIGHT_ONLY is not approval.
3. After separate approval, freeze model checkpoint, tokenizer,
   generation settings, source commit and evaluator version for
   every comparison arm. Do not select a model from independent test
   outcomes or modify the task after inspecting generations.
4. Generate candidates separately from the evaluator. Never execute
   generated Java on a developer host, GitHub Actions or the training
   environment. Use the existing explicit execution gate on a
   disposable isolated Linux VM, a reviewed digest-pinned Java 17
   image, a SHA-pinned VM review, and pinned private intake evidence.
5. Record compile outcome separately from exact per-case stdout,
   timeout, exit status, output limits and unavailable executions.
   Report each task/case and aggregate denominators, not just a score.
   Audit license, reviewer identities and VM isolation independently
   before claiming any model quality improvement.

The existing tools and documentation remain authoritative; no
execution flag, synthetic test or self-attested review can resolve
Issue #36. Independent evaluation remains NOT_RUN until real
external evidence is available. Issue #22 also stays open.
