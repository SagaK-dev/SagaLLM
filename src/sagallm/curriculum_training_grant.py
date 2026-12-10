"""Cryptographic grant verification; no production admission path in f7.

Trust anchors and clock must be supplied by a separately trusted maintainer.
A valid signature does not establish the truth of signed evidence claims.
No private keys, actual reviewer identities or production policies are included.
"""
from datetime import timedelta
from copy import deepcopy

from .java_curriculum_review_signatures import (canonical, day, decode_b64,
    verify_ed25519, SPKI_PREFIX)
from .exposure_trace import digest, is_sha, require

ROLES=("maintainer","experiment_reviewer")
EVIDENCE=("rights_review","semantics_review","reviewer_trust","canonical_parent_rights",
          "experiment_protocol","platform_lock","parent_fingerprint","production_adapter_review",
          "validation_protocol","test_protocol","independent_benchmark","cross_run_reproducibility")
POLICY_SCHEMA="sagallm-curriculum-grant-policy-v1"
GRANT_SCHEMA="sagallm-curriculum-training-grant-v1"
DOMAIN="SagaLLM scoped curriculum training grant v1"


def signing_message(grant, policy_sha256, role):
    return canonical({"domain":DOMAIN,"policy_sha256":policy_sha256,
                      "role":role,"grant_sha256":digest(canonical(grant))})


def verify_grant(grant, envelope, policy, *, trusted_policy_sha256,
                 expected_request_sha256, expected_contract_sha256,
                 expected_evidence, trusted_as_of):
    """Verify exact independently supplied scope and two role-separated signatures.

    This is a local verifier, not a trusted clock, policy enrollment, evidence
    audit, revocation service or execution permission.
    """
    require(is_sha(trusted_policy_sha256) and digest(canonical(policy))==trusted_policy_sha256,
            "Untrusted grant policy")
    require(type(policy) is dict and set(policy)=={"schema","valid_from","valid_until","keys"}
            and policy["schema"]==POLICY_SCHEMA,"Grant policy schema drift")
    now=day(trusted_as_of)
    require(day(policy["valid_from"])<=now<=day(policy["valid_until"]),
            "Grant policy outside validity interval")
    keys=policy["keys"]
    require(type(keys) is dict and set(keys)==set(ROLES),"Grant roles drift")
    pub={role:decode_b64(keys[role],44) for role in ROLES}
    require(all(p.startswith(SPKI_PREFIX) for p in pub.values())
            and len(set(pub.values()))==len(ROLES),"Grant keys must be distinct Ed25519 SPKI")
    require(type(expected_evidence) is dict and set(expected_evidence)==set(EVIDENCE)
            and all(is_sha(x) for x in expected_evidence.values())
            and is_sha(expected_request_sha256) and is_sha(expected_contract_sha256),
            "Incomplete independent grant evidence")
    require(type(grant) is dict and set(grant)=={"schema","request_sha256","contract_sha256",
                "evidence","valid_from","valid_until","purpose","decision"}
            and grant["schema"]==GRANT_SCHEMA
            and grant["request_sha256"]==expected_request_sha256
            and grant["contract_sha256"]==expected_contract_sha256
            and grant["evidence"]==expected_evidence
            and grant["purpose"]=="ONE_PINNED_64_UPDATE_PILOT"
            and grant["decision"]=="APPROVE_EXACT_SCOPE",
            "Grant scope or evidence drift")
    start,end=day(grant["valid_from"]),day(grant["valid_until"])
    require(day(policy["valid_from"])<=start<=now<=end<=day(policy["valid_until"])
            and end-start<=timedelta(days=6),"Grant expired or invalid interval")
    pin=digest(canonical(grant))
    require(type(envelope) is dict and set(envelope)=={"policy_sha256","grant_sha256","signatures"}
            and envelope["policy_sha256"]==trusted_policy_sha256
            and envelope["grant_sha256"]==pin and type(envelope["signatures"]) is dict
            and set(envelope["signatures"])==set(ROLES),"Grant envelope drift")
    for role in ROLES:
        verify_ed25519(pub[role],decode_b64(envelope["signatures"][role],64),
                       signing_message(grant,trusted_policy_sha256,role))
    return {"status":"SIGNATURES_VALID_UNDER_SUPPLIED_TRUST_PINS",
            "grant_sha256":pin,"policy_sha256":trusted_policy_sha256,
            "contract_sha256":expected_contract_sha256,"request_sha256":expected_request_sha256,
            "evidence_sha256":digest(canonical(expected_evidence)),
            "verified_roles":list(ROLES),
            "human_authority":"REQUIRES_EXTERNAL_VERIFICATION",
            "evidence_truth":"REQUIRES_EXTERNAL_VERIFICATION",
            "training_admission":"NOT_AUTHORIZED"}
