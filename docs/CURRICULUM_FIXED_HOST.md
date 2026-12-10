# M2.7-f11: enrolled fixture and measured fixed-host candidate

## Observed previous evidence

PR #141 head 3996c599eeb3aa1b7bd98ab2a60455bcc9dd6e61: production
entry preflight run 48507394276/job 149016648381 succeeded. Artifact
16385022390 (4272 bytes, SHA-256
af3fb07bb91b8b1d041d156cedc2dcd5a91217b761dd177033c1ae882ee7be4c)
was downloaded and checked. Its test logs record 41 passing tests:
6 enrollment, 10 engine, 8 runtime, 8 grant, 9 trace. Selected
seed-17 treatment contract
354dad59dddac2aa7ad8ae9c3a62fee0fa05dda82e26b8eabe85f261e8ff1bf4
has 64 prepared groups and 228 raw Validation members, ordered
row digest ce15a884fc4fca6ecf333bf954c11075d90feca640588e1e0ff0a44b4f02a767.
No historical forward, optimizer update, Validation encoding or scoring.

The candidate replay run 48507393969/job 149017649987 failed again.
Actual preflight artifacts 16383562969 (AMD EPYC 9V45 96-Core Processor)
and 16385446617 (Intel Xeon 6975P-C) both report AVX512. Comparison
artifact 16384152500, ZIP SHA
b2de05823c46baa4a4f24377f7b86c47486ba3e852e6921826e9acd674fcf157,
reports 3/10 matching synthetic members, 12/12 seed/mode comparisons
with gradient, model and optimizer fingerprint drift, and no
within-job repetition differences. These archives were downloaded
and verified against their API digests. The earlier successful
same-CPU-type observation is not a universal guarantee. Legacy
replay run 48507393957 also failed. Keep both existing strict gates.

## Enrolled-path fixture

test_curriculum_enrolled_execution.py runs the actual production
CLI function, real Ed25519 grants and revocation signatures, session,
one-use ledger, production guard, shared engine, and reserved journal.
It replaces historical identity constants, archive/encoding loaders
and the platform probe only in an isolated test process using mock
contexts. It uses a tiny randomly initialized model and 228 synthetic
Validation rows, not the 228 historical Validation rows. The normal
test requires 64 real synthetic updates, 320 training rows, 96
microbatches, 5 saved checkpoints, 285 validation batch checks,
96 microbatch checks, and a verified reservation-bound journal.
A second test revokes the grant before the first optimizer update.
All keys, manifests, checkpoints and fixture production-format
reports live in a temporary directory; no fake evidence is exported
or persistent enrollment added. The actual production allowlist
remains empty. This tests plumbing, not genuine production training
or the real historical data loader through the authorized path.
The existing read-only selected-loader audit still covers that loader.

## Reusable offline environment preparation

Use a separately trusted Linux host, pinned Python 3.11.18 installer,
reviewed immutable OS/VM image and fixed CPU allocation. The latter
three are operator responsibilities; this PR does not provide an
approved OS image or provision a persistent physical runner.

Acquire the exact f4 artifact 16259381542 and wheel bytes on a
separate staging machine. Use the existing f4 extraction command
to split the archived lock into torch.lock and pypi.lock, then
download with only-binary, require-hashes and no-deps from the
official CPU Torch index and PyPI respectively. Transfer those
exact wheels and the unchanged f4 ZIP to the protected offline
environment. Do not substitute a newly resolved wheel version.

From the reviewed checkout run:

    python3.11 -m scripts.prepare_curriculum_fixed_venv \
      --archive /private/f4.zip --wheelhouse /private/wheels \
      --output /private/sagallm-platform

The output path must not exist. It verifies all archived wheel
bytes before installing in a new venv, uses no-index, no-deps and
require-hashes, checks dependencies, compares the installed freeze
including bootstrap versions, then records platform-candidate.json.
It does not download or install an OS, upgrade the Python interpreter,
download wheels or open any historical model/data.

The probe hashes actual installed distribution files (excluding
generated Python bytecode), Python and OpenSSL executables,
OS release, mapped executable files of the standardized fresh
probe (including native libraries), kernel identity, CPU model,
microcode and runtime dispatch settings. It rejects missing files
and changed measurement. This is stronger than a version list,
but not complete executable provenance, all OS bytes, firmware,
unmapped/delayed libraries or a trusted hardware attestation.
The trusted venv, checkout and OS must be protected from writes,
path substitution and import injection. External image digest,
secure boot/VM provenance, native runtime review and deployment
approval remain mandatory.

The production execution request adds platform_measurement_sha256,
measured in the standardized probe with the same environment.
Verify it in a separate fresh process before parent access and
again before completion; retain that pin in the completion report.
An observed measurement is not an approved enrollment.

## Fixed-host exact replay

On that same host and absolute venv path, run in the reviewed checkout:

    export PYTHONPATH=src PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
    /private/sagallm-platform/venv/bin/python \
      -m scripts.audit_curriculum_fixed_host --output /private/replay-a

For a second invocation, add --expected-platform-sha256 with the
actual independently retained measurement digest and use a new
output directory. Each invocation runs two fresh synthetic processes,
each recording 384 updates, audits both sets of journals, compares
all ten members byte-for-byte, and checks three fresh measurement
pins (before both processes and after). Keep reports on failure;
no numerical tolerance, no retries to select a success. A same-host
pass is a bounded observation, not a replacement for the older
cross-host failures. The new CI runs a single hosted job with the
same provisioning tool; a private dedicated fixed host is not
currently available to this project in this session. Do not attach
a self-hosted runner to untrusted pull-request execution.

## Remaining gates

Follow JAVA_BENCHMARK_REVIEW_HANDOFF.md for genuine independent
tasks and review. The 24 rights / 16 semantic approvals, canonical
and parent rights, complete platform lock, independent benchmark,
approved Validation tensor hash, enrollment, actual trusted clock
and revocation service, security review and signed grant remain
outstanding. M2.8 is NOT_AUTHORIZED. No actual model training,
held-out scoring, generated Java execution or promotion.
