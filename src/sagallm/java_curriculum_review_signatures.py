"""Offline cryptographic verification of review packets; never a training grant.

A policy SHA must be supplied through a separate maintainer-controlled trust
channel. Signatures demonstrate possession of listed keys, not human identity,
legal authority, correctness of the review, or permission to train.
"""
import argparse
import base64
from datetime import date
import json
from pathlib import Path
import subprocess
import tempfile

from . import java_curriculum_rights as rights

require = rights.require
POLICY_SCHEMA = "sagallm-curriculum-review-key-policy-v1"
SIGNATURE_SCHEMA = "sagallm-curriculum-review-signatures-v1"
DOMAIN = "SagaLLM curriculum review packet v1"
# RFC 8410 Ed25519 SubjectPublicKeyInfo: no parameters, 32 raw key bytes.
SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
ROLES = ("rights", "semantics")
MAX_JSON = 1024*1024


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def day(value):
    require(isinstance(value,str),"Date must be ISO text")
    try:
        d=date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid date") from exc
    require(d.isoformat()==value,"Noncanonical date")
    return d


def decode_b64(value, length):
    require(isinstance(value,str) and len(value)==4*((length+2)//3),
            "Invalid base64 length")
    try:
        raw=base64.b64decode(value,validate=True)
    except (ValueError,TypeError) as exc:
        raise ValueError("Invalid base64") from exc
    require(len(raw)==length and base64.b64encode(raw).decode("ascii")==value,
            "Noncanonical base64")
    return raw


def unique_object(pairs):
    obj={}
    for k,v in pairs:
        require(k not in obj,"Duplicate JSON key")
        obj[k]=v
    return obj


def read_json(path):
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=MAX_JSON,
            "Missing or unsafe private JSON")
    raw=path.read_bytes()
    require(len(raw)<=MAX_JSON,"Private JSON too large")
    def reject_constant(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(raw,object_pairs_hook=unique_object,parse_constant=reject_constant)


def policy_keys(policy, expected_sha256, membership, as_of):
    require(isinstance(expected_sha256,str) and rights.SHA.fullmatch(expected_sha256)
            and rights.sha(canonical(policy))==expected_sha256,"Untrusted policy digest")
    require(isinstance(policy,dict) and set(policy)=={"schema","membership_sha256",
            "valid_from","valid_until","reviewers"} and policy["schema"]==POLICY_SCHEMA
            and policy["membership_sha256"]==membership,"Policy scope drift")
    start,end=day(policy["valid_from"]),day(policy["valid_until"])
    now=day(as_of)
    require(start<=now<=end,"Policy outside validity interval")
    require(isinstance(policy["reviewers"],list) and 2<=len(policy["reviewers"])<=40,
            "Reviewer policy count")
    keys={}
    fingerprints=set()
    for row in policy["reviewers"]:
        require(isinstance(row,dict) and set(row)=={"reviewer","role","public_key_der_b64"},
                "Reviewer policy fields")
        name=row["reviewer"]
        require(isinstance(name,str) and rights.REVIEWER.fullmatch(name)
                and name not in keys and row["role"] in ROLES,"Duplicate or invalid reviewer")
        pub=decode_b64(row["public_key_der_b64"],44)
        require(pub.startswith(SPKI_PREFIX),"Not canonical Ed25519 SPKI")
        fp=rights.sha(pub)
        require(fp not in fingerprints,"Key reused across reviewer identities")
        fingerprints.add(fp)
        keys[name]=(row["role"],pub)
    require({role for role,_ in keys.values()}==set(ROLES),"Both reviewer roles required")
    return keys,start,now


def signing_message(packet, policy_sha256, reviewer, role):
    """Canonical, domain-separated bytes to be signed offline by each reviewer."""
    return canonical({"domain":DOMAIN,"policy_sha256":policy_sha256,
        "packet_sha256":rights.sha(canonical(packet)),
        "membership_sha256":packet["membership_sha256"],
        "inventory_sha256":packet["inventory_sha256"],
        "reviewer":reviewer,"role":role})


def verify_ed25519(pub, signature, message):
    # No shell, no untrusted filenames; use a trusted local OpenSSL install.
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name,raw in (("key.der",pub),("sig.bin",signature),("message.bin",message)):
            (root/name).write_bytes(raw)
        try:
            result=subprocess.run(["openssl","pkeyutl","-verify","-pubin",
                "-keyform","DER","-rawin","-inkey",str(root/"key.der"),
                "-in",str(root/"message.bin"),"-sigfile",str(root/"sig.bin")],
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,check=False)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise ValueError("Signature verifier unavailable") from exc
        require(result.returncode==0,"Invalid review signature")


def verify_packet(inv, packet, evidence_root, policy, expected_policy_sha256, signatures, as_of):
    """Verify all decisions against an externally pinned, role-separated policy.

    No automatic allow path; real authority and other readiness gates remain
    outside this function. The caller must obtain the pin and current date
    independently of untrusted submissions.
    """
    require(inv.get("membership_sha256")==rights.MEMBERSHIP,"Unexpected membership")
    structural=rights.validate_submission(inv,packet,evidence_root)
    require(structural["counts"]=={"rights":{"APPROVE":24},"semantics":{"APPROVE":16}},
            "Incomplete or rejected review packet")
    keys,start,now=policy_keys(policy,expected_policy_sha256,inv["membership_sha256"],as_of)
    needed={}
    for role in ROLES:
        for item in packet[role]:
            reviewer=item["reviewer"]
            require(reviewer in keys and keys[reviewer][0]==role,
                    "Reviewer not authorized for decision role")
            require(start<=day(item["review_date"])<=now,"Review date outside policy interval")
            needed[reviewer]=role
    require(isinstance(signatures,dict) and set(signatures)=={"schema","policy_sha256",
            "packet_sha256","signatures"} and signatures["schema"]==SIGNATURE_SCHEMA
            and signatures["policy_sha256"]==expected_policy_sha256
            and signatures["packet_sha256"]==rights.sha(canonical(packet)),
            "Signature envelope binding drift")
    entries=signatures["signatures"]
    require(isinstance(entries,list) and len(entries)==len(needed),"Signature coverage drift")
    seen=set()
    for entry in entries:
        require(isinstance(entry,dict) and set(entry)=={"reviewer","signature_b64"},
                "Signature fields")
        name=entry["reviewer"]
        require(isinstance(name,str) and name in needed and name not in seen,
                "Unknown or duplicate signer")
        signature=decode_b64(entry["signature_b64"],64)
        verify_ed25519(keys[name][1],signature,
            signing_message(packet,expected_policy_sha256,name,needed[name]))
        seen.add(name)
    require(seen==set(needed),"Missing signature")
    return {"status":"SIGNATURES_VALID_UNDER_SUPPLIED_PINNED_POLICY",
            "policy_sha256":expected_policy_sha256,"packet_sha256":rights.sha(canonical(packet)),
            "membership_sha256":inv["membership_sha256"],"verified_signatures":len(seen),
            "rights_decisions":24,"semantic_decisions":16,
            "human_identity_and_legal_authority":"NOT_ESTABLISHED_BY_CRYPTOGRAPHY",
            "maintainer_trust_pin_origin":"REQUIRES_EXTERNAL_VERIFICATION",
            "training_admission":"NOT_AUTHORIZED","training_performed":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("refinement","packet","evidence-dir","policy","signatures"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--expected-policy-sha256",required=True)
    p.add_argument("--as-of",required=True)
    p.add_argument("--require-training-admission",action="store_true")
    a=p.parse_args()
    inv=rights.inventory(rights.read_report(a.refinement))
    result=verify_packet(inv,read_json(a.packet),a.evidence_dir,read_json(a.policy),
                         a.expected_policy_sha256,read_json(a.signatures),a.as_of)
    print(json.dumps(result,sort_keys=True))
    if a.require_training_admission:
        raise SystemExit("Training NOT_AUTHORIZED: external trust and remaining gates required")


if __name__=="__main__":
    main()
