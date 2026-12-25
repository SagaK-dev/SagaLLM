# Experimental shape-sized CPU AdamW restart

Follow-up to draft [#151](https://github.com/SagaK-dev/SagaLLM/pull/151),
base commit `9f3f83362e429bd1877e30a5c068f2933c4d9478`.

This opt-in diagnostic tests whether the reference FP64-square-root experiment
and a fixed direct implementation agree exactly on larger synthetic tensors.
Neither implementation is used by production training. Do not accept external
checkpoints or corpora. The only checkpoints are temporary files created and
restored within the diagnostic, using the ordinary state layout; no checkpoint
bytes are delivered.

## Reproduce

Use the restricted CPU environment recorded by #151, preferably the archived
wheel lock. From the repository root:

```sh
export PYTHONPATH=src PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE
python -m pytest -q tests/test_adamw_shape_resume.py tests/test_adamw_resume.py tests/test_adamw_diagnostic.py
python -m scripts.adamw_shape_resume --output shape-replay --benchmark
```

The default validates seeds 17, 29 and 43 across 32 updates, split at 17.
For a bounded smoke test, use `--steps 10 --split 9 --seed 17`; append
`--benchmark` for nine additional timing trials (three profiles, rotated
three times). Output must be a fresh directory. The split must follow at least
one random group draw; the first eight groups are fixed generated tokens.
Maximum schedule length is 256 updates.

## Acceptance criteria

- Each profile and seed starts with the same random initialization and
  generated input; the report records the configuration and scope.
- Full, prefix and tail are executed in separate fresh Python interpreters.
  Verify exact initial, checkpoint-boundary, restored and final weight,
  optimizer and CPU RNG pins. Compare every update's group, response loss,
  gradient hash, weight hash and optimizer-state hash byte-for-byte.
- The reference widened and direct widened paths must match the full traces,
  initial state and final state, not only final weights.
- The direct implementation rejects different options, unsupported tensors,
  unexpected state keys and wrong step counters before mutating parameters.
- Timing excludes token generation, checkpoint I/O, report hashes and warmup.
  Includes a fixed-shape backward pass and optimizer preflight. Report median
  of three per-trial medians plus whole-process Linux peak RSS. It is a local
  descriptive measurement, not an independent benchmark.

The legacy FP32 trajectory is a separate numerical profile. A same-host match
does not establish cross-host, cross-version, arbitrary-shape or GPU parity,
nor the root cause or recovery of the old f5/f6 failure. No approval, grant,
data-rights review, independent evaluation, production checkpoint migration,
or historical retraining is established. Training remains NOT_AUTHORIZED.
