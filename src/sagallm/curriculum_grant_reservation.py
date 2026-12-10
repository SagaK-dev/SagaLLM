"""Local one-use grant reservation, not production authorization.

An externally enrolled policy, evidence pins, current clock and revocation
snapshot are still necessary. No enrollment ships in this revision.
Reservation is intentionally irreversible even after a crash.
"""
import os
import stat
from pathlib import Path

from .curriculum_training_grant import verify_grant
from .java_curriculum_review_signatures import canonical, day
from .exposure_trace import digest, is_sha, require
from .curriculum_production_adapter import TrainingNotAuthorized

# Actual enrollment requires a reviewed change and independently established
# identities, authority, evidence, revocation source and secure ledger.
ENROLLED_PRODUCTION_POLICIES=()


def verify_revocation(snapshot, *, expected_sha256, trusted_as_of, verified):
    require(is_sha(expected_sha256) and digest(canonical(snapshot))==expected_sha256,
            "Untrusted revocation snapshot")
    require(type(snapshot) is dict and set(snapshot)=={"schema","as_of","revoked_policies","revoked_grants"}
            and snapshot["schema"]=="sagallm-curriculum-revocations-v1"
            and day(snapshot["as_of"])==day(trusted_as_of),"Stale revocation snapshot")
    for key in ("revoked_policies","revoked_grants"):
        values=snapshot[key]
        require(type(values) is list and len(values)<=10000 and all(is_sha(v) for v in values)
                and values==sorted(set(values)),"Invalid revocation list")
    require(verified["policy_sha256"] not in snapshot["revoked_policies"]
            and verified["grant_sha256"] not in snapshot["revoked_grants"],"Grant or policy revoked")


def _reserve(ledger, verified, revocation_sha256, trusted_as_of):
    """Trusted local POSIX ledger only; not a distributed lease."""
    key=digest(canonical({"request_sha256":verified["request_sha256"],
                          "contract_sha256":verified["contract_sha256"]}))
    marker=key+".json"
    receipt={"schema":"sagallm-local-grant-reservation-v1",
             "status":"RESERVED_DO_NOT_REUSE","reservation_key":key,
             "grant_sha256":verified["grant_sha256"],"policy_sha256":verified["policy_sha256"],
             "request_sha256":verified["request_sha256"],
             "contract_sha256":verified["contract_sha256"],
             "evidence_sha256":verified["evidence_sha256"],"revocation_sha256":revocation_sha256,
             "as_of":trusted_as_of,"training_admission":"NOT_AUTHORIZED"}
    # Do not follow a final-component directory or marker symlink.
    # The caller must independently trust the ledger's ancestors/storage.
    fd=os.open(Path(ledger),os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        info=os.fstat(fd)
        require(stat.S_ISDIR(info.st_mode) and info.st_uid==os.geteuid()
                and stat.S_IMODE(info.st_mode)==0o700,"Unsafe reservation ledger")
        marker_fd=os.open(marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=fd)
        # No cleanup on failure: an ambiguous reservation remains consumed.
        with os.fdopen(marker_fd,"wb") as out:
            raw=canonical(receipt)+b"\n"
            require(out.write(raw)==len(raw),"Short reservation write")
            out.flush()
            os.fsync(out.fileno())
        os.fsync(fd)
    finally:
        os.close(fd)
    return receipt


def verify_and_reserve_local(grant,envelope,policy,revocations,ledger,*,
        trusted_policy_sha256,expected_request_sha256,expected_contract_sha256,
        expected_evidence,trusted_as_of,expected_revocation_sha256):
    """Verify and reserve a single contract; only synthetic keys in tests.

    Separate trusted enrollment and reviewed execution are mandatory.
    A successful reservation cannot authorize a model forward or update.
    """
    verified=verify_grant(grant,envelope,policy,
        trusted_policy_sha256=trusted_policy_sha256,
        expected_request_sha256=expected_request_sha256,
        expected_contract_sha256=expected_contract_sha256,
        expected_evidence=expected_evidence,trusted_as_of=trusted_as_of)
    verify_revocation(revocations,expected_sha256=expected_revocation_sha256,
                      trusted_as_of=trusted_as_of,verified=verified)
    return _reserve(ledger,verified,expected_revocation_sha256,trusted_as_of)


def reserve_production_grant(*args,**kwargs):
    # No public call may enroll its own policy or replace evidence pins.
    raise TrainingNotAuthorized("Production grant enrollment NOT_ESTABLISHED")
