# M2.7-f1: prospective experiment execution contracts

This audit builds metadata only. It is not a training entry point.

Reconstruct the d3 schedules through the existing nine-archive replay
and verify artifact 15296707336 (run 46228169048, head
277bb10caa5b2daf23910b63e17a873df8801471, ZIP SHA-256
20866b82641b4983a2b08e9db64049aa882cb478f623a7ee28e770db61fbfedf,
report SHA-256 6fa595d4bcc9d18551f2fb5fb9e24426af315c1b75bd5fe19059d681312df1a5).
The optional d3 collector does not change the existing report schema.
No schedule is accepted solely from a caller-supplied digest.
The d3 replay captures selected raw rows in memory; no raw text,
token arrays or checkpoint weights are emitted in the new report.

Bind three training arms (original slot-matched canonical control,
replacement treatment, response-token-matched canonical control)
for each of seeds 17, 29, 43. The frozen parent baseline has no
updates. Each arm has 64 updates, at most four rows per microbatch;
the d7 pinned tokenizer re-encodes each group and d8 independently
fingerprints it. Check all row identities, sequence positions,
response tokens, microbatch counts, padded positions and group hashes
against d3. The token-matched arm and treatment must retain their
per-update response-token equality; this is not compute matching.

Each of nine contracts contains the parent best checkpoint, tokenizer
and data manifest SHA-256, arm, seed, ordered schedule digest, d8 trace
plan digest and metadata entries, CPU FP32/context 384, native tokenizer
version, and a proposed fixed optimizer specification. The proposed
constant LR 0.00004 and weight decay 0.01 come from the historical
v0.18 run configuration; no evidence establishes their suitability
for this pilot. Other AdamW options and a fresh optimizer are explicitly
proposed, not inferred from historical runtime. Record all 64 proposed
LR values. No optimization or held-out result was used to choose them.

Each contract is SHA-256 pinned with the existing pilot serialization
(sorted-key indented JSON and trailing newline, excluding the digest
field). The optional d8 contract-bound journal checks the exact
contract pin in its header and LR at every intent, before forward.
A separate verifier checks the contract against an independently
supplied expected digest and replays the journal. Legacy unbound
journals remain readable only in unbound mode. This does not establish
that a seed was applied, that the actual optimizer options matched,
that weights were loaded, or that the trace is authentic.

The dedicated read-only CI runs synthetic tests, downloads the ten
pinned historical archives, replays the blocked design and emits
curriculum-execution-contract.json. Missing/expired archives or
mismatches fail the audit. The executable flag fails before any replay
and cannot write an output. The output contains plan metadata only;
the historical archive member bytes are checked without deserialization.

Remaining gates: trusted human rights and semantic approvals, policy
enrollment, explicit optimizer/experiment approval, validation/test
protocol and independence, environment lock, actual seed and initial
model/optimizer binding, real exposure and independent evaluation.
No training admission, historical model loading, real curriculum
optimizer updates, Java execution, TEST encoding or scoring, dataset
publication, model promotion or Issue #22 closure.
