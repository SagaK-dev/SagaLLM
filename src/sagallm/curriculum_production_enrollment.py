"""Deployment trust enrollment for one exact production experiment.

No production manifest digest is enrolled. Adding one requires a reviewed
release change after all evidence, identities, platform and protocols are
approved. This is application-level enforcement, not a Python sandbox.
"""
from datetime import datetime, timezone
from pathlib import Path
import time

from .exposure_trace import canonical, digest, is_sha, require
from .java_curriculum_review_signatures import (read_json, decode_b64, SPKI_PREFIX,
    verify_ed25519)
from .curriculum_training_grant import EVIDENCE, ROLES, verify_grant
from .curriculum_production_adapter import TrainingNotAuthorized
from .curriculum_grant_reservation import verify_revocation

# Never derive this allowlist from a CLI argument, environment variable,
# unsigned candidate report, test key, or a locally supplied policy.
from .curriculum_enrolled_manifest_pins import ENROLLED_MANIFESTS
SCHEMA="sagallm-curriculum-deployment-enrollment-v1"
REQUEST_SCHEMA="sagallm-curriculum-production-execution-request-v1"
REVOCATION_DOMAIN="SagaLLM production revocation snapshot v1"


def release_digest(root):
    """Bind Python source bytes in the reviewed checkout; not a full OS lock."""
    root=Path(root)
    entries=[]
    for base in ("src/sagallm","scripts"):
        for path in sorted((root/base).rglob("*.py")):
            name=path.relative_to(root).as_posix()
            if name=="src/sagallm/curriculum_enrolled_manifest_pins.py":
                continue  # separate deployment trust anchor; avoid circular pin
            require(path.is_file() and not path.is_symlink() and path.stat().st_size<=4*1024*1024,
                    "Unsafe release source")
            entries.append({"path":name,"sha256":digest(path.read_bytes())})
    require(entries and len(entries)<=2000,"Release source coverage drift")
    return digest(canonical(entries))


def require_enrollment():
    if not ENROLLED_MANIFESTS:
        raise TrainingNotAuthorized("No reviewed production deployment enrolled")


def load_enrollment(path):
    require_enrollment()
    data=read_json(path)
    require(digest(canonical(data)) in ENROLLED_MANIFESTS,"Unenrolled deployment manifest")
    validate_manifest(data)
    return data


def validate_manifest(data):
    require(type(data) is dict and set(data)=={"schema","scope","request","policy","evidence",
            "revocation_key_der_b64","revocation_path","ledger_path","output_root","release_sha256"}
            and data["schema"]==SCHEMA and data["scope"]=="PRODUCTION",
            "Deployment manifest schema/scope drift")
    request=data["request"]
    require(type(request) is dict and set(request)=={"schema","approval_request_sha256",
            "contract_sha256","profile_sha256","validation_tensor_sha256","evaluation_proposal_sha256",
            "wheel_lock_sha256","release_sha256","platform_measurement_sha256"}
            and request["schema"]==REQUEST_SCHEMA
            and all(is_sha(v) for k,v in request.items() if k!="schema")
            and request["release_sha256"]==data["release_sha256"],"Deployment request drift")
    evidence=data["evidence"]
    require(type(evidence) is dict and set(evidence)==set(EVIDENCE)
            and all(is_sha(v) for v in evidence.values()),"Incomplete deployment evidence")
    policy=data["policy"]
    require(type(policy) is dict and type(policy.get("keys")) is dict
            and set(policy["keys"])==set(ROLES),"Invalid deployment grant keys")
    pub=decode_b64(data["revocation_key_der_b64"],44)
    require(pub.startswith(SPKI_PREFIX) and all(pub!=decode_b64(v,44) for v in policy["keys"].values()),
            "Revocation key must be distinct")
    for key in ("revocation_path","ledger_path","output_root"):
        v=data[key]
        require(type(v) is str and Path(v).is_absolute() and ".." not in Path(v).parts,
                "Deployment path must be absolute and fixed")
    return data


def verify_signed_revocations(envelope,key,*,now):
    """Short-lived independent signature; caller must secure the host clock."""
    require(type(envelope) is dict and set(envelope)=={"snapshot","issued_at","expires_at",
            "sequence","signature"},"Revocation envelope drift")
    issued,expires,seq=(envelope[k] for k in ("issued_at","expires_at","sequence"))
    require(type(now) is int and type(issued) is type(expires) is type(seq) is int
            and 0<=issued<=now<expires and 0<expires-issued<=300 and seq>=0,
            "Stale or invalid signed revocation interval")
    body={k:v for k,v in envelope.items() if k!="signature"}
    pub=decode_b64(key,44)
    require(pub.startswith(SPKI_PREFIX),"Invalid revocation key")
    verify_ed25519(pub,decode_b64(envelope["signature"],64),
                   canonical({"domain":REVOCATION_DOMAIN,"body":body}))
    today=datetime.fromtimestamp(now,timezone.utc).date().isoformat()
    snapshot=envelope["snapshot"]
    require(snapshot["as_of"]==today,"Revocation UTC date drift")
    return today,snapshot,digest(canonical(snapshot)),seq,digest(canonical(body))


class DeploymentRevocations:
    """Read signed snapshots at each boundary and reject in-session rollback."""
    def __init__(self,manifest):
        self.path=manifest["revocation_path"]
        self.key=manifest["revocation_key_der_b64"]
        self.previous=None
        self.last_clock=None

    def __call__(self):
        now=int(time.time())
        require(self.last_clock is None or now>=self.last_clock,"Deployment clock rollback")
        today,snapshot,pin,seq,body_pin=verify_signed_revocations(read_json(self.path),self.key,now=now)
        require(self.previous is None or seq>self.previous[0]
                or (seq==self.previous[0] and body_pin==self.previous[1]),
                "Revocation sequence rollback or equivocation")
        self.previous=(seq,body_pin)
        self.last_clock=now
        return today,snapshot,pin


class DeploymentSession:
    """A process-local checked grant; created only from enrolled exact bytes."""
    def __init__(self,manifest,grant,envelope,*,root):
        from copy import deepcopy
        require_enrollment()
        self.manifest,self.grant,self.envelope=deepcopy((manifest,grant,envelope))
        self.manifest_sha256=digest(canonical(self.manifest))
        require(self.manifest_sha256 in ENROLLED_MANIFESTS,"Unenrolled deployment manifest")
        validate_manifest(self.manifest)
        self.root=Path(root).resolve()
        require(release_digest(self.root)==self.manifest["release_sha256"],"Deployment release drift")
        self.request=self.manifest["request"]
        self.request_sha256=digest(canonical(self.request))
        self.policy=self.manifest["policy"]
        self.policy_sha256=digest(canonical(self.policy))
        self.revocations=DeploymentRevocations(self.manifest)
        self.ledger=self.manifest["ledger_path"]
        self.receipt=None
        self.checks={}
        self.verify()

    def _args(self):
        return {"trusted_policy_sha256":self.policy_sha256,
                "expected_request_sha256":self.request_sha256,
                "expected_contract_sha256":self.request["contract_sha256"],
                "expected_evidence":self.manifest["evidence"]}

    def verify(self):
        require_enrollment()
        require(digest(canonical(self.manifest))==self.manifest_sha256
                and self.manifest_sha256 in ENROLLED_MANIFESTS
                and digest(canonical(self.request))==self.request_sha256,"Deployment scope drift")
        today,snapshot,pin=self.revocations()
        verified=verify_grant(self.grant,self.envelope,self.policy,trusted_as_of=today,**self._args())
        verify_revocation(snapshot,expected_sha256=pin,trusted_as_of=today,verified=verified)
        return verified,today,pin

    def reserve(self):
        from .curriculum_grant_reservation import _reserve
        require(self.receipt is None,"Deployment already reserved")
        verified,today,pin=self.verify()
        self.receipt=_reserve(self.ledger,verified,pin,today)
        return digest(canonical(self.receipt))

    def check(self,stage,step):
        from .curriculum_signed_rehearsal import check_marker
        require(self.receipt is not None,"Deployment reservation missing")
        if stage=="before_completion":
            from .curriculum_platform_lock import verify_fresh
            require(release_digest(self.root)==self.manifest["release_sha256"],"Deployment release drift")
            verify_fresh(self.request["platform_measurement_sha256"])
        verified,_,_=self.verify()
        require(all(verified[k]==self.receipt[k] for k in
                    ("grant_sha256","policy_sha256","request_sha256","contract_sha256","evidence_sha256")),
                "Deployment reservation scope drift")
        check_marker(self.ledger,self.receipt)
        self.checks[stage]=self.checks.get(stage,0)+1

    def report(self):
        require(self.receipt is not None,"Deployment reservation missing")
        return {"scope":"PRODUCTION","manifest_sha256":self.manifest_sha256,
                "request_sha256":self.request_sha256,"reservation_sha256":digest(canonical(self.receipt)),
                "grant_sha256":self.receipt["grant_sha256"],"checks":dict(self.checks),
                "platform_measurement_sha256":self.request["platform_measurement_sha256"],
                "training_admission":"SCOPED_GRANT_VERIFIED_LOCALLY"}
