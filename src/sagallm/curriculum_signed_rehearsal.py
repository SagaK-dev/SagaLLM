"""End-to-end signed execution rehearsal, strictly synthetic.

No CLI, production input loader, enrollment or authorization. Callers must
supply independently pinned fixture inputs, and a trusted revocation/clock
provider; CI uses only ephemeral test keys. This is not a security sandbox.
"""
from copy import deepcopy
import os
import stat
from pathlib import Path

from .curriculum_runtime import RuntimeGuard
from .curriculum_pilot_engine import execute_synthetic, validation_pin
from .curriculum_training_grant import verify_grant
from .curriculum_grant_reservation import verify_and_reserve_local, verify_revocation
from .java_curriculum_review_signatures import canonical, day
from .exposure_trace import digest, require

SCHEMA="sagallm-synthetic-signed-execution-request-v1"


def request_for(guard,validation,validation_hashes):
    require(type(guard) is RuntimeGuard and guard.contract["arm"]=="synthetic"
            and guard.profile["scope"]=="SYNTHETIC_ONLY"
            and guard.profile["initial_model"]["parameter_count"]<=10000
            and "parent_checkpoint_sha256" not in guard.contract,
            "Signed rehearsal requires tiny synthetic runtime")
    return {"schema":SCHEMA,"scope":"SYNTHETIC_ONLY",
            "contract_sha256":guard.contract_sha256,"profile_sha256":guard.profile_sha256,
            "validation_tensor_sha256":validation_pin(validation,validation_hashes),
            "training_admission":"NOT_AUTHORIZED"}


def check_marker(ledger,receipt):
    fd=os.open(Path(ledger),os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        meta=os.fstat(fd)
        require(stat.S_IMODE(meta.st_mode)==0o700 and meta.st_uid==os.geteuid(),
                "Unsafe reservation ledger")
        marker=receipt["reservation_key"]+".json"
        marker_fd=os.open(marker,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
        with os.fdopen(marker_fd,"rb") as f:
            m=os.fstat(f.fileno())
            require(stat.S_ISREG(m.st_mode) and stat.S_IMODE(m.st_mode)==0o600
                    and m.st_uid==os.geteuid() and m.st_size<=4096,"Unsafe reservation marker")
            require(f.read(4097)==canonical(receipt)+b"\n","Reservation marker drift")
    finally:
        os.close(fd)


def execute_signed_rehearsal(model,optimizer,guard,groups,hashes,validation,validation_hashes,
        output,*,grant,envelope,policy,ledger,trusted_policy_sha256,expected_request_sha256,
        expected_evidence,trusted_revocation_provider):
    """Exercise real signatures/reservation + continuous checks + synthetic training."""
    require(model is guard.model and optimizer is guard.optimizer,"Signed runtime identity drift")
    request=request_for(guard,validation,validation_hashes)
    require(digest(canonical(request))==expected_request_sha256,"Signed request scope drift")
    grant,envelope,policy,expected_evidence=deepcopy((grant,envelope,policy,expected_evidence))
    # Do not create a reservation for an existing output.
    require(not Path(output).exists() and not Path(output).is_symlink(),"Output already exists")
    clock,rev,pin=trusted_revocation_provider()
    args={"trusted_policy_sha256":trusted_policy_sha256,
          "expected_request_sha256":expected_request_sha256,
          "expected_contract_sha256":guard.contract_sha256,
          "expected_evidence":expected_evidence}
    verified=verify_grant(grant,envelope,policy,trusted_as_of=clock,**args)
    receipt=verify_and_reserve_local(grant,envelope,policy,rev,ledger,
        trusted_as_of=clock,expected_revocation_sha256=pin,**args)
    # Scope is fixed, local ledger is durable, but production remains denied.
    previous=day(clock)
    stages={}
    def lifecycle(stage,step):
        nonlocal previous
        today,snapshot,expected_pin=trusted_revocation_provider()
        now=day(today)
        require(previous<=now,"Trusted clock moved backwards")
        require(day(policy["valid_from"])<=now<=day(policy["valid_until"])
                and day(grant["valid_from"])<=now<=day(grant["valid_until"]),
                "Grant expired during execution")
        verify_revocation(snapshot,expected_sha256=expected_pin,trusted_as_of=today,
                          verified=verified)
        check_marker(ledger,receipt)
        require(request_for(guard,validation,validation_hashes)==request,
                "Signed execution scope changed")
        previous=now
        stages[stage]=stages.get(stage,0)+1
    def lifecycle_report():
        return {"scope":"SYNTHETIC_ONLY","reservation_sha256":digest(canonical(receipt)),
                "request_sha256":expected_request_sha256,"checks":dict(stages),
                "training_admission":"NOT_AUTHORIZED"}
    result=execute_synthetic(model,optimizer,guard,groups,hashes,validation,
                             validation_hashes,output,lifecycle=lifecycle,lifecycle_report=lifecycle_report)
    return {"engine":result,"reservation_sha256":digest(canonical(receipt)),
            "request_sha256":expected_request_sha256,"checks":stages,
            "synthetic_only":True,"training_admission":"NOT_AUTHORIZED"}
