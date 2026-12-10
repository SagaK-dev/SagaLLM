"""Read-only production runtime binding; no grant enrollment in this release.

Do not reinterpret a production contract as synthetic. The public update
check remains deny-first. The preflight check shares the model and AdamW
invariants with the synthetic RuntimeGuard.
"""
from copy import deepcopy
from pathlib import Path
import os

import torch

from .curriculum_runtime import (contract_digest, profile_pin, environment, seed_state,
    current_rng, model_snapshot, check_optimizer, optimizer_state_pin, check_live_state)
from .curriculum_update_trace import plan_pin, prepared_entry
from .exposure_trace import canonical, digest, is_sha, require
from .curriculum_production_adapter import TrainingNotAuthorized

ARMS=("canonical_only_control","canonical_with_replacement_treatment","token_matched_control")
SEEDS=(17,29,43)
PARENT="9802e848f0abea9979623f461b5e63cd7aed838acd087d06b20d747db1e2a0fc"
STATE="cea5e2017b62ae42b16cd44b2368f7530b71c8915a52e56027aa72f76dd842ed"
TOPOLOGY="d073c85030639f84e7879412825b9fe2fb1bcdba2b9eb1631a85f0906bc2f57b"
TOKENIZER="186566808cb03e328cac9a6b7b384a8d0aefc54ccb83fbe97782a751726682fe"
MANIFEST="1e9c0ff933c5096cf2d633e81ec0c90498006fab45397a28a4c073fbf181a23a"
SCHEMA="sagallm-production-runtime-v1"
PARAMETERS=1722048
CONTEXT=384
VOCABULARY=2048


def hardware_record():
    fields={}
    p=Path("/proc/cpuinfo")
    if p.is_file():
        wanted={"vendor_id","cpu family","model","model name","stepping","flags"}
        for line in p.read_text().splitlines():
            if not line.strip():break
            k,sep,v=line.partition(":")
            if sep and k.strip() in wanted:fields[k.strip()]=v.strip()
    require(set(fields)=={"vendor_id","cpu family","model","model name","stepping","flags"},
            "CPU identity not established")
    return {"cpu":fields,"cpu_capability":torch.backends.cpu.get_cpu_capability(),
            "torch_build":torch.__config__.show(),"torch_parallel":torch.__config__.parallel_info(),
            "dispatch_environment":{k:os.environ.get(k) for k in
                ("ATEN_CPU_CAPABILITY","MKL_CBWR","MKL_ENABLE_INSTRUCTIONS","ONEDNN_MAX_CPU_ISA",
                 "DNNL_MAX_CPU_ISA","OMP_DYNAMIC","MKL_DYNAMIC")}}

def hardware_pin():
    return digest(canonical(hardware_record()))


class ProductionRuntimeGuard:
    """Bind exact production inputs at update zero, not an execution permit."""
    def __init__(self, model, optimizer, contract, profile, *, expected_contract_sha256,
                 expected_profile_sha256):
        require(is_sha(expected_contract_sha256) and
                contract_digest(contract)==contract["contract_sha256"]==expected_contract_sha256,
                "Production contract pin drift")
        require(is_sha(expected_profile_sha256) and profile_pin(profile)==expected_profile_sha256,
                "Production profile pin drift")
        require(set(profile)=={"schema","scope","contract_sha256","parent_checkpoint_sha256",
                "initial_model","rng","environment","hardware_sha256","training_admission"}
                and profile["schema"]==SCHEMA and profile["scope"]=="PREPARATION_ONLY"
                and profile["contract_sha256"]==expected_contract_sha256
                and profile["training_admission"]=="NOT_AUTHORIZED"
                and is_sha(profile["hardware_sha256"]),"Production profile scope drift")
        require(contract["arm"] in ARMS and type(contract["seed"]) is int and contract["seed"] in SEEDS
                and contract["training_admission"]=="NOT_AUTHORIZED"
                and contract["parent_checkpoint_sha256"]==profile["parent_checkpoint_sha256"]==PARENT
                and contract["tokenizer_sha256"]==TOKENIZER and contract["data_manifest_sha256"]==MANIFEST
                and contract["device"]=="cpu" and contract["dtype"]=="float32"
                and contract["context"]==CONTEXT and contract["tokenizer_vocab_size"]==VOCABULARY
                and model.config.max_position_embeddings==CONTEXT
                and model.config.vocab_size==VOCABULARY
                and len(contract["trace_plan"])==64 and plan_pin(contract["trace_plan"])==contract["trace_plan_sha256"]
                and contract["per_update_lr"]==[0.00004]*64,"Production contract scope drift")
        initial=profile["initial_model"]
        require(initial["state_sha256"]==STATE and initial["topology_sha256"]==TOPOLOGY
                and initial["parameter_count"]==PARAMETERS,"Production initial fingerprint drift")
        self.model,self.optimizer=model,optimizer
        self.contract,self.profile=deepcopy(contract),deepcopy(profile)
        self.contract_sha256,self.profile_sha256=expected_contract_sha256,expected_profile_sha256
        self.next_update=0
        self.poisoned=False
        self.state_sha256=STATE
        self.optimizer_sha256=optimizer_state_pin(model,optimizer,0)
        self.preflight()

    def preflight(self):
        """Check every update-zero invariant; no forward or step."""
        require(not self.poisoned and self.next_update==0,"Production guard is not fresh")
        require(contract_digest(self.contract)==self.contract_sha256
                and profile_pin(self.profile)==self.profile_sha256,"Production guard pin drift")
        require(self.profile["hardware_sha256"]==hardware_pin(),"Production hardware fingerprint drift")
        require(self.profile["environment"]==environment()
                and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()
                and torch.get_default_dtype()==torch.float32
                and torch.get_float32_matmul_precision()=="highest"
                and torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
                and not torch.is_autocast_enabled("cpu"),"Production runtime environment drift")
        require(current_rng()==self.profile["rng"]==seed_state(self.contract["seed"]),
                "Production seed/RNG drift")
        require(model_snapshot(self.model)==self.profile["initial_model"],
                "Production model state drift")
        self.inspect_live(self.model,self.optimizer,0,before_forward=True)
        options=check_optimizer(self.model,self.optimizer,self.contract["optimizer"],
                                self.contract["per_update_lr"][0],fresh=True)
        require(optimizer_state_pin(self.model,self.optimizer,0)==self.optimizer_sha256,
                "Production optimizer state drift")
        return {"contract_sha256":self.contract_sha256,"profile_sha256":self.profile_sha256,
                "model_state_sha256":self.state_sha256,"optimizer_state_sha256":self.optimizer_sha256,
                "optimizer_options":options,"training_admission":"NOT_AUTHORIZED"}

    def inspect_live(self,model,optimizer,index,*,before_forward,after_step=False):
        """Read-only state invariant check; not an authorization to update."""
        require(self.profile["hardware_sha256"]==hardware_pin(),
                "Production hardware fingerprint drift")
        return check_live_state(self,model,optimizer,index,
                                before_forward=before_forward,after_step=after_step)

    def validate_group(self,index,rows,row_hashes):
        require(type(index) is int and 0<=index<64,"Invalid production update index")
        e=self.contract["trace_plan"][index]
        require(prepared_entry(rows,row_hashes,e["microbatch_size"])[0]==e,
                "Production group binding drift")

    def check(self,*args,**kwargs):
        # traced_update calls this BEFORE_FORWARD and again before step.
        # No bypass via locally fabricated grants or synthetic profiles.
        raise TrainingNotAuthorized("Production runtime NOT_AUTHORIZED")

    def returned(self,*args,**kwargs):
        raise TrainingNotAuthorized("Production runtime NOT_AUTHORIZED")


class EnrolledProductionGuard(ProductionRuntimeGuard):
    """Continuous live checks for a separately enrolled and reserved grant.

    The base guard's profile remains immutable preparation evidence; the
    deployment request separately binds that exact profile to authorization.
    """
    def __init__(self,model,optimizer,contract,profile,*,session):
        from .curriculum_production_enrollment import DeploymentSession
        require(type(session) is DeploymentSession,"Expected enrolled deployment session")
        require(session.receipt is not None,"Production reservation missing")
        self.session=session
        super().__init__(model,optimizer,contract,profile,
            expected_contract_sha256=session.request["contract_sha256"],
            expected_profile_sha256=session.request["profile_sha256"])
        self.reservation_sha256=digest(canonical(session.receipt))

    def verify_binding(self):
        require(self.session.request["contract_sha256"]==self.contract_sha256
                and self.session.request["profile_sha256"]==self.profile_sha256
                and digest(canonical(self.session.receipt))==self.reservation_sha256,
                "Production grant/runtime binding drift")

    def check(self,model,optimizer,index,*,before_forward,after_step=False):
        self.verify_binding()
        stage="guard_after_optimizer" if after_step else ("guard_before_forward" if before_forward else "guard_before_optimizer")
        self.session.check(stage,index)
        return self.inspect_live(model,optimizer,index,before_forward=before_forward,
                                 after_step=after_step)

    def returned(self,model,optimizer,index):
        actual=self.check(model,optimizer,index,before_forward=False,after_step=True)
        self.state_sha256=actual["state_sha256"]
        self.optimizer_sha256=optimizer_state_pin(model,optimizer,index+1)
        self.next_update+=1
        return {"model_state_sha256":self.state_sha256,"optimizer_state_sha256":self.optimizer_sha256}
