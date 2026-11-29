# M2.7-d2: response-token matching feasibility

PR #122 measures a roughly 15% larger supervised-token budget in
the treatment despite identical sample slots and update count. Its
artifact 15296383252 from run 46227529064 is pinned and replayed.

This audit asks whether a different choice of 16 distinct canonical
TRAIN rows could equal the response-token total of the 16 candidate
rows while retaining the 240 shared canonical slots for each seed.
It measures all 17,080 canonical TRAIN rows and the 16 exact candidates
using the pinned tokenizer and response mask; no evaluation rows are
encoded. For each seed exclude the 240 shared rows and sort the remaining
16,840 by response-token count and row digest. Summing the smallest
16 and largest 16 gives exact attainable extrema of the unconstrained
distinct-row replacement pool. Other requirements (family balance,
padded compute, ordering) may narrow feasibility further.

If the candidate total lies outside this interval, exact equal-token
replacement is impossible under these conditions. If it equals an
extremum, the corresponding witness proves feasibility in this relaxed
pool. Being inside the interval is not a proof that an exact integer
sum is attainable. No alternate control schedule is selected. Witness
digests bind the extrema, not exposure or authorization.

Use the command from CURRICULUM_PILOT_INPUTS.md with module
scripts.audit_curriculum_token_budget and add --bound bound.zip
(artifact 15296383252). The blocked gate must reject execution.
All eight inputs must match their recorded byte identities.
This is metadata-only; no training, checkpoint deserialization,
Java execution, TEST encoding/scoring, model selection, promotion,
independent evaluation or rights approval. Issue #22 remains open.
