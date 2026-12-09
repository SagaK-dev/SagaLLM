# M2.7-f5: final integration rehearsal

## f5-a — f4 regression repair

The original f4 dedicated workflow 47635524587, job 146037657411,
failed during wheel inventory with "Invalid wheel metadata" after
successfully downloading the requested wheels. Its original scan included
nested vendored dist-info/METADATA entries. The specific failing wheel
was not logged. Restrict the scan to the archive root, reject duplicate
root metadata and mismatched filename/name/version, and retain full
wheel byte hashing. Regression tests include nested metadata and
ambiguous/mismatched root metadata.

The corrected f4 head eb08468843d156f495cd888138ff45dc64cf5e5b
passed final preflight run 48252396164, job 148125752794 on 2026-12-09.
The job verified 30 locked distributions, with pip 24.0 as the
bootstrap exception; ran 8 preflight, 8 runtime and 7 admission tests;
inspected the pinned historical parent without forward or training;
and uploaded artifact 16259381542 (7397 bytes). Its ZIP hash and all
five member hashes are pinned in audit_curriculum_f5_evidence.py.
No claim of full platform approval follows from this success.

## f5-b/c — exact wheel replay and parent reinspection

Verify the archived ZIP and each member before extraction. Split the
original hash-locked requirements into CPU torch (official CPU index)
and remaining packages (PyPI), with no dependency resolution or source
builds. Refuse missing exact wheel bytes. Install in a fresh venv
offline, require all hashes, check dependency consistency, compare
wheel inventory and installed package listing to f4. Pin the three
GitHub Actions to the commits observed in the successful f4 job.

Reinspect the exact historical parent via the existing bounded
weights-only CPU procedure; compare the complete model config, topology
and state digest, selection step, evaluation proposal, pending-review
metadata and admission source to the archived report. Do not load
historical optimizer/RNG or run historical model forward. Record whether
the observed platform/runtime matches; this does not pin the OS image,
Python distribution or CPU/BLAS dependencies. A complete approved
platform lock remains NOT_ESTABLISHED.

## f5-d — synthetic end-to-end rehearsal

Use a small randomly initialized SagaTransformer, vocab 32, context 16,
one layer and no historical checkpoint. Fixed synthetic initialization
seed 71, independent local generators for fixtures, experimental seeds
17/29/43. Every run performs 64 guarded AdamW updates: 32 groups of
four and 32 groups of six, with a max microbatch size of four. Each run
therefore sees 320 synthetic rows and 96 microbatches. Repeat each seed
twice, requiring identical contract, profile, trace bytes, state digests
and selected synthetic weights in the same process. Expect 194 events
per trace (header + 64 intent/backward/return triples + stop). Check
all counts and the final runtime receipts, and verify the on-disk trace.

Use eight fixed synthetic validation rows at updates 0/16/32/48/64,
response-token weighted cross entropy, lowest finite loss and earliest
update on exact tie. Incomplete/nonfinite selection fails. Restore
selected synthetic tensors only, verify their state digest and score
eight separately generated synthetic final-check rows after all
selections have been frozen. These are engineering fixtures, not
independent Java problems or evidence of improved model quality.
Same-process bitwise replay is not cross-platform reproducibility.
No held-out canonical rows are encoded or scored.

The workflow preserves six synthetic journals, three corresponding
contract/profile bindings, a report, evidence comparison and member
hashes. It runs earlier preflight/runtime/admission/trace/contract
regressions and four new fixture, selection and evidence tests.
For local synthetic-only reproduction (with installed dependencies):
```sh
PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONHASHSEED=0 \
  python -m scripts.audit_curriculum_integrated_rehearsal \
  --output synthetic-rehearsal.json --trace-dir synthetic-traces
```
The CLI accepts no external training data or checkpoint. To replay an
individual trace, pass its binding's contract trace_plan, contract
digest, per_update_lr and profile digest to verify_trace, and compare
the recorded file hash. The local journals are not authenticated
attestations. No raw historical weights or private review packets are
uploaded.

## f5-e/f — remaining gates

The genuine 24 component rights decisions and 16 exact-row semantic
decisions, reviewer trust/enrollment, canonical corpus and parent rights,
approved environment/model fingerprints, experiment and evaluation
protocol approvals, independent benchmark (Issue #36), production
adapter and separately reviewed trusted scoped grant remain necessary.
Use the existing private review generator and Ed25519 verifier; do not
treat synthetic signatures, hashes or CI success as human approval.
The deny-only production boundary remains unchanged and is tested
before input access. Do not treat an always-deny adapter as an
implemented production trainer. No real curriculum training, canonical
TEST scoring, generated Java execution, promotion or Issue #22 closure.
