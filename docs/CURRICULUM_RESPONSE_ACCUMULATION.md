# M2.7-d4: response-token-normalized accumulation primitive

PR #124 verified exact planned token equality in all 192 paired update
groups with 280 distinct control rows and 256 treatment rows per seed.
The alternative needs 80 microbatches, compared with 64 in treatment.

This module implements the bounded CPU backward primitive for groups
of up to six rows and microbatches of at most four. It validates shifted
response-only masks and the expected full-group supervised-token count
before forwarding. It computes sum-reduced cross entropy for each
microbatch divided by the full group count, then accumulates gradients.
It checks finite loss/gradients and clears partial gradients on failure.
It rejects stale gradients, invalid masks, out-of-range IDs and unsupported
execution modes. It never calls an optimizer or loads a checkpoint.

The test suite uses a random tiny SagaTransformer and synthetic token
tensors only. It compares loss, gradients and a synthetic SGD step with
the single-batch reference, and exercises different partition sizes.
Numerical parity is tolerance-based, not bitwise equality. This does not
establish parity on historical weights, stochastic models, distributed
training, mixed precision or the actual curriculum.

No existing trainer or command calls the primitive. A future authorized
adapter must bind exact row/group hashes, record exposures and optimizer
returns, perform one optimizer update (including clipping/scheduler) per
group, use the correct AdamW configuration, and fail closed at the
authorization boundary before loading weights or materializing training
data. This helper is not itself a security boundary or an authorization.
No real curriculum training, TEST scoring, Java execution, independent
evaluation, publication or promotion. Issue #22 stays open.
