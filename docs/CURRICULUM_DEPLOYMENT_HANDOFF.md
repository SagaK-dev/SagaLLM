# M2.7-f12: deployment handoff and production-shape rehearsal

## Verified evidence from f11

PR #142 head ff0094bcceb726dfd384b82840dc70404838a81c has
10 successful workflows and one failed cross-host comparison.
Run 48509134173/job 149022571822 artifact 16384609978,
ZIP 621870 bytes, SHA-256
08d11bae909d56e83901af4b6770ef0dc6c707e375da48fffb4eee32eda443bb.
All seven test logs report 46 passing tests, including the enrolled
64-step synthetic CLI test and revocation-before-step test.
The two fixed-host subprocesses produced 768 recorded synthetic
optimizer returns, 2328 journal events, 3840 row exposures,
11520 response tokens, 1152 microbatches, 43008 padded positions.
All ten replay members and all four platform records match bytewise.
The selected read-only historical preparation still records 64
TRAIN groups, 228 raw Validation members, zero forward or updates.
The archived hosted probe observed AMD EPYC 7763, kernel
7.0.0-1020-azure, 31 installed distributions (30 locked wheels
plus bootstrap exception), 16976 installed files (840731465 bytes)
and 67 mapped executable files. Canonical platform SHA-256:
fef643e0d54f5665088b7ff863a2ba384aa3a43b25a4cd4529647df9a2ea7271.
Microcode is reported as 0xffffffff, a virtualized observation, not
a trusted physical microcode revision. The hosted runner is not
a persistent approved deployment host.
Run 48509134154/job 149023551208 failed; artifact 16383524605
has three of ten matching members, different hardware records,
gradient/model/optimizer drift. Do not change the prior strict gate.
The new stdlib audit rechecks all 34 member pins, both sets of journals,
platform records and test logs, and the failed comparison archive.

## Production-size synthetic test

The new script initializes the historical architecture shape from
a random seed, not its checkpoint: 1722048 parameters, vocab 2048,
four transformer layers, context 384. It performs four updates on
20 generated token sequences, with six microbatches (including
uneven accumulation), context-limit rows and response-only loss.
It validates 228 generated rows at step zero and step four, checks
checkpoint roundtrips, verifies the journal and emits only metadata.
This is a short shape smoke, not a 64-update full-size production
training run, model quality evidence, or actual exposure evidence.
The previously tested 64-step enrolled path uses the tiny model.
No historical weights or actual held-out encoding/scoring are used.

## Operator handoff: one real fixed deployment

Use a dedicated x86-64 Linux host or VM reserved for the experiment.
A hosted Actions label or OCI tag alone does not pin CPU or native
stack. A VM may migrate; require a fixed host allocation or reviewed
CPU model/feature policy and documented no-migration window. Do
not expose the private runner to pull requests or generated Java.

Before provisioning, have an independent operator record:

| Required external evidence | Acceptance |
| --- | --- |
| OS/VM image source and immutable artifact | Actual image SHA-256 and byte size, signed/vendor release provenance; independently verify before import |
| CPU allocation | Physical or virtual CPU model, flags, visible topology, microcode evidence or explicit virtualization limitation, fixed affinity policy |
| Interpreter | Exact Python 3.11.18 installer/archive hash and installed executable measurement |
| Native stack | Actual measured libc, math libraries, OpenSSL and mapped executables; secure base-image/boot provenance |
| Deployment controls | Read-only reviewed code and venv, protected clock, ledger and output volume, independent revocation publication, network isolation plan |
| Storage | Retain wheel bytes, archived artifacts, image bytes and hashes privately before expiry |

No digest for a real OS image is supplied by this PR. A measured
runtime is not an immutable OS image or attestation. Do not simply
hash an unreviewed local file and treat that digest as trusted.
Use the independent expected digest, e.g.
`sha256sum -c /private/reviewed-image.SHA256SUMS` before image import.
The expected checksum file must come from the independent review
channel. Preserve it with source and review evidence; secure image
storage and post-import measurement remain the operator's responsibility.

On the staging host acquire exact f4 ZIP 16259381542 and wheels
using CURRICULUM_FIXED_HOST.md. Transfer unchanged bytes offline;
recreate the venv on the reviewed fixed host, not by copying a
hosted runner venv. Keep absolute paths stable across measurements.
On the same reviewed checkout use:

    python3.11 -m scripts.prepare_curriculum_fixed_venv \
      --archive /private/f4.zip --wheelhouse /private/wheels \
      --output /private/sagallm-platform

Then from that environment run two separate invocations of the
fixed-host rehearsal, recording the first candidate SHA and using
it as the expected pin for the second. No retries to select a pass.
Reboot/restore only under the independently reviewed platform policy
and repeat if required by the reviewer. Execute the production-shape
smoke in the same venv. Archive all successes and failures; do not
substitute the observed hosted AMD profile for the real host profile.

## Stop conditions and M2.8 handoff

The software implementation is now ready for targeted review, not
approved production execution. Complete genuine candidate rights
(24 components), semantics (16 rows), canonical/parent rights,
experiment/validation/test protocol review, independent human
benchmark per Issue #36, fixed environment and real selected
Validation tensor pin preparation under review, real trust roots,
revocation/clock/ledger deployment and scoped grant. Review the
full allow path and evidence before enrollment. Do not generate a
placeholder signature or weaken a strict comparator. No real
training, canonical held-out scoring, Java execution or promotion.
M2.8 remains NOT_AUTHORIZED. Issues #22 and #36 stay open.
