# Direct widened AdamW: archived 2,048-update reference comparison

Follow-up to #151/#152. The earlier observed-wide path on the synthetic
2,864-parameter fixture was executed on an Intel Xeon 6975P-C and an AMD
EPYC 7763. Their immutable reference ZIPs are artifacts 16649157556 and
16649506886 of run 49050301855. Both archived traces and restart receipts
for the widened profile are checked against each other, with concatenated
SHA-256 `946a83485de3bf8a112c4e3c761b083223e28b51b12571eaa35131ee2da98bdb`.

The experimental direct implementation's own bounded step counter is
extended to 2,048; the shape diagnostic stays limited to 256. The new
runner uses the exact #151 tiny fixture, schedule, clip, sampling sequence
and 1,023 checkpoint split in fresh interpreters. Its profile identity is
distinct from the observed-wide experiment and production checkpoints.
Every update trace and complete restart receipt must match both historical
references exactly, not merely final weights or similar losses. The ordinary
FP32 reference still exists and is not used as a substitute.

From the repo root, with the archived CPU dependency lock:

```sh
export PYTHONPATH=src PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE
python -m pytest -q tests/test_adamw_direct_long_resume.py tests/test_adamw_shape_resume.py tests/test_adamw_resume.py
python -m scripts.adamw_direct_long_resume --intel intel.zip --amd amd.zip --output direct-long
```

Use a new output directory. The reference ZIPs contain recorded synthetic
evidence, not runtime checkpoints. All new checkpoints are internal
temporary files. The command uploads only synthetic receipts and traces.
The original reference ZIP SHA-256s and sizes are pinned in the script.

A match is compatibility against previously observed reference traces, not
proof that the direct implementation ran on both original CPUs. Hardware
of the new execution is recorded separately. Intel shape execution remains
NOT_RUN unless the dedicated #153 gate observes an eligible host. No
historical f6 recovery, arbitrary CPU/GPU parity, independent benchmark,
production policy change, or real training authorization is implied.
