# M2.7-e1: offline review signature verification

The previous rights intake validated decision structure and evidence hashes,
but could not authenticate the claimed reviewer. This module adds
cryptographic verification of complete packets under an externally pinned
Ed25519 public-key policy. It deliberately does not authorize training.

## Maintainer-controlled policy

The policy schema is sagallm-curriculum-review-key-policy-v1. Fields:
schema, membership_sha256, valid_from, valid_until, reviewers.
Each reviewer entry has reviewer, role (rights or semantics) and
public_key_der_b64 (canonical RFC 8410 Ed25519 SubjectPublicKeyInfo DER).
Use different reviewer identities and keys for the two roles.
The maintainer must verify the actual human identity, competence, authority,
key ownership, conflicts of interest, and independent review procedure
outside this module. Keep policy and evidence private where appropriate.

The expected SHA-256 is over UTF-8 canonical JSON (sorted keys, compact
separators, no ASCII escaping), not the pretty-printed file. Obtain it
through a separate trusted maintainer-controlled channel, never from the
submission or a self-asserted policy hash. Use a trusted current UTC date,
not one provided by the submitter. Revoke a key by replacing the pinned
policy; reject old policy pins. There is no network revocation service or
trusted clock inside this local verifier. If the caller accepts arbitrary
pins or dates, the trust guarantees do not hold.

## Signature protocol

First complete all 24 rights and 16 semantic decisions in the existing
private packet. Each named reviewer signs the exact same complete packet
digest, with their own reviewer identifier and role in the domain-separated
message produced by signing_message. This binds the policy, membership,
inventory, every decision and evidence digest. A change to any field
requires all participating reviewers to sign the revised packet again.
Do not share private keys or upload them to GitHub. Reviewers should inspect
the complete exact packet and evidence before signing.

Use a trusted OpenSSL installation. For a locally generated message.bin
from signing_message, sign with:
```sh
openssl pkeyutl -sign -rawin -inkey reviewer-private.pem -in message.bin -out signature.bin
openssl pkey -in reviewer-private.pem -pubout -outform DER -out reviewer-public.der
```

The signature envelope schema is sagallm-curriculum-review-signatures-v1,
with fields schema, policy_sha256, packet_sha256, signatures (one
reviewer/signature_b64 entry per participating reviewer). Signatures are
64-byte raw Ed25519 signatures encoded as canonical standard base64.
Run the verifier with the exact refinement archive, private packet and
evidence directory, private policy, signature envelope, externally pinned
policy digest and trusted as-of date:

```sh
PYTHONPATH=src python -m sagallm.java_curriculum_review_signatures --refinement refinement.zip --packet private-review.json --evidence-dir private-evidence --policy private-policy.json --signatures private-signatures.json --expected-policy-sha256 SHA_FROM_TRUSTED_CHANNEL --as-of YYYY-MM-DD
```

Even successful verification means only that the listed keys signed this
packet under the supplied policy. Human identity, legal authority,
truthfulness of the statements, semantic independence, rights scope of
historical sources and actual authorization remain separate gates.
The existing admission function remains deny-only. The new verifier's
--require-training-admission also exits nonzero. No real reviewer keys,
decisions or policy are supplied by this PR. CI uses ephemeral synthetic
keys and explicitly fake decisions even when bound to the exact inventory.
No model loading, training, dataset export, Java execution or evaluation.
Issue #22 remains open.
