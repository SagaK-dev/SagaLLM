# M2.6-m: curriculum provenance and rights intake

## Evidence boundary

PR #117 at `04eb0ffb5c98f84a0eb0d98d8b8a2c1a311ee474` passed dedicated
run 46208275460 and CPU CI 46208275353. The rights inventory pins archive
15288796645, ZIP SHA-256
`3b4f173c8d0824856f54b55bc530880c20a66249b5471839329d2de869f1832e`,
member SHA-256
`24c4342cc3c2731327577a6ae07a208e91fdffeb231e994e42cdee0ad3393718`,
and membership
`8e19a76ee86f816efb2248704c2c2ebc8aeeb34116678574435343521b16ea72`.
The original, compact, clarified and refined module blob IDs are pinned.
All original, previous and selected task bytes are reconstructed in memory.
The exact previous and current candidate row digests are recomputed.

There are 16 bilingual task components, eight distinct Java source components
and 16 task/source relationships. Each source is shared by two language rows.
Original/previous task hashes and paths are lineage metadata, not separate
current admission components. The snapshot commit is a retrieval identity,
not proof of the first creation commit. In-tree origin and the repository's
author-side/original-code claims do not establish actual authorship or license.
Five conventional root paths (LICENSE, LICENSE.md, LICENSE.txt, COPYING,
NOTICE) returned not found via the contents API at the snapshot. This limited
check does not prove the absence of every possible permission or license.

## Reproduce the pending packet

With the pinned ZIP downloaded through authenticated GitHub Actions API:

```sh
PYTHONPATH=src python -m scripts.audit_curriculum_provenance --refinement-zip refinement.zip --output-dir provenance
SAGA_CURRICULUM_REFINEMENT_ZIP=refinement.zip PYTHONPATH=src python -m unittest discover -s tests -p test_curriculum_rights.py -v
PYTHONPATH=src python -m scripts.audit_curriculum_provenance --refinement-zip refinement.zip --require-training-admission
```

The last command must fail with NOT_AUTHORIZED. Output files:
- curriculum-provenance.json: exact components, lineage, unresolved rights.
- review-submission-template.json: 24 pending rights and 16 pending semantic
  decisions. Null is deliberate, not evidence of permission.
- training-readiness.json: structural intake summary, never a training grant.

No prompt text, Java source, model weights or training JSONL is exported.
The dedicated CI publishes only pending metadata and verifies byte equality.

## Human review procedure (not performed by this stage)

The responsible maintainer should identify actual contributors, original or
AI-assisted derivation, any third-party input, creation/transfer history,
copyright holder and applicable license or written permission. Record
permission for the exact task/source hash, training, modification and
redistribution separately, including attribution and other conditions in
the evidence. Do not assume that a permissive repository license applies to
all data or that a training grant includes redistribution.

For each component, enter a real reviewer identifier, date, actual creator,
license/permission description and scope booleans; attach a locally stored
permission/decision document with filename and SHA-256. For each of the 16
row decisions, record the exact candidate digest, reviewer, date, rationale
and evidence digest. Resolve Japanese Floyd-Warshall mixed-language wording
explicitly. New bytes require a new pinned inventory and new decisions.
PENDING entries stay empty; APPROVE requires explicit training permission.
Keep evidence documents private. A rejection is not overridden by a token
fit check. A rejected item can record unknown origin in its rationale/
license description; that is not an approval.

```sh
PYTHONPATH=src python -m scripts.audit_curriculum_provenance --refinement-zip refinement.zip --submission private-review.json --evidence-dir private-evidence
```

The CLI checks completeness, exact membership, strict field shape, date,
evidence path/size/digest, scope and duplicates. It prints aggregate status
only. It does not authenticate reviewers, interpret license text, check
legal authority or prove truthful statements. Even a complete structurally
valid packet cannot authorize training in this version. A maintainer-
controlled trust policy and independent semantic decisions are a later gate.

## Training boundary and acceptance

The existing audited Java instruction SFT trainer calls
`verify_java_diverse_corpus` before using the canonical dataset; its strict
canonical regeneration check already rejects replacement rows. This PR
adds a regression test that inserts an exact selected curriculum candidate
and recomputes the split hash without changing the count. The verifier must
reject it. No historical trainer changes or model loading are made.

The prospective curriculum admission function denies all submissions until
a trusted authorization design is reviewed. It is not a global protection
for unrelated training code or arbitrary scripts, and no curriculum export
or training adapter is implemented. Existing canonical corpus rights also
remain NOT_LEGALLY_REVIEWED; this 24-component inventory is not a rights
audit of all historical training sources.

CI success means inventory reconstruction and rejection tests passed.
Human semantic and rights reviews remain REVIEW_REQUIRED, reviewer
authority NOT_ESTABLISHED, training admission NOT_AUTHORIZED, independent
evaluation NOT_RUN. No model selection, training, heldout scoring, promotion
or Issue #22 closure. Artifact expiration or digest drift blocks replay.
