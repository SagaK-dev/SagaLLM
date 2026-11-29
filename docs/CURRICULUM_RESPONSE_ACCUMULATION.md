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

## M2.7-d5: shifted-label integrity and multi-update optimizer parity

The backward primitive now rejects any visible supervised label that is
not equal to the next input token, before any model forward. The terminal
label has no successor in x; this check does not authenticate terminal EOS,
the original row, the tokenizer, or scheduled exposure.

A synthetic regression compares three full-group AdamW updates against
single-batch references, using varying group sizes, microbatch partitions,
a decreasing fixture LR, weight decay 0.01 and one gradient clipping
operation (norm 1.0) per update. It compares losses, gradients, clipping
norms, parameters, AdamW moments and step counters within explicit
tolerances. The fixture LR is not an approved curriculum schedule; the
optimizer is only invoked by tests on random models. No adapter, training
entry point, historical weights, real data or authorization is added.
