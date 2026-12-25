# Pinned historical f6 drift chronology

This is a read-only archival audit, not a new training or acceptance gate.
It independently verifies the exact ZIP receipts and canonical journal chains
of the original f5 reference, two failed f6 comparisons, and a later exact
match. All four contain only the previously recorded tiny synthetic rehearsal
for this analysis. No checkpoint is loaded and no model or gradient is run.

| Evidence | Artifact | Matching synthetic members | Loss /192 | Clip norm /192 | Model /192 | AdamW /192 |
|---|---:|---:|---:|---:|---:|---:|
| f5 reference | 16259184406 | reference | — | — | — | — |
| earlier f6 failure | 16378175132 | 3/10 | 182 | 158 | 0 | 0 |
| later f6 failure | 16598503055 | 0/10 | 173 | 156 | 0 | 0 |
| later f6 match | 16600565495 | 10/10 | 192 | 192 | 192 | 192 |

Every archive was independently recounted: 384 optimizer returns, 1,164
events, 1,920 rows, 5,760 supervised tokens, 576 microbatches and 21,504
padded positions. The two repetitions per seed match within each archive.
Comparisons in the table count one repetition for each of three seeds.
All three candidate archives matched the 192 intent entries, learning rates
and packed inputs. Initial model and RNG pins also matched for all seeds.

The early failure has identical recorded runtime, platform bytes and
installed metadata. Its first recorded difference is the optimizer receipt
at update one for every seed; previous backward loss and clip-norm scalars
agree. This does **not** identify the optimizer operation as the cause:
the earlier journals do not contain pre/post clipping gradient fingerprints.
The later failure differs in recorded inter-op threads (4 versus 2), and
seeds 29 and 43 already differ in backward-scalar evidence on update one.
The later successful archive matches all ten synthetic members byte for byte.
These are observations, not hardware or numerical-causality proofs.

The verifier checks that the stored strict comparison receipt remains true to
the recomputed member equality. A successful archival-audit job means these
historical failures were preserved; it must not be interpreted as f6 recovery.
The root cause, cross-platform replay, independent benchmark, production
admission, and human rights review remain unestablished. Training remains
NOT_AUTHORIZED. Do not fold the #152/#153 experimental widened mode into the
historical optimizer or alter any existing exact-match threshold.

Reproduce (standard library only, using the pinned original ZIPs):

```sh
python -m unittest discover -s tests -p test_f6_drift_history.py
python -m scripts.diagnose_f6_drift_history \
  --f5 f6-16259184406.zip \
  --early-failure f6-16378175132.zip \
  --later-failure f6-16598503055.zip \
  --later-match f6-16600565495.zip \
  --output f6-drift-history.json
```
