"""Prospective CPU runtime checks. No checkpoint loading or admission.

An independently pinned profile describes expected local initial state.
Synthetic tests exercise it; historical state authenticity is not inferred.
"""
from copy import deepcopy
import hashlib
from importlib.metadata import version
import os
import platform
import random
import struct
import sys

import torch

from .config import ModelConfig
from .model import SagaTransformer
from .exposure_trace import canonical, digest, is_sha, require
from .curriculum_response_accumulation import MAX_PARAMETERS

SCHEMA = "sagallm-curriculum-runtime-profile-v1"


def environment():
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "torch": str(torch.__version__), "tokenizers": version("tokenizers"),
            "platform": platform.system(), "machine": platform.machine(),
            "byteorder": sys.byteorder, "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "default_dtype": str(torch.get_default_dtype()),
            "mkldnn_enabled": torch.backends.mkldnn.enabled}


def seed_state(seed):
    """Expected fresh Python/CPU torch RNG state, without global mutation."""
    require(type(seed) is int and 0 <= seed < 2**63, "Invalid runtime seed")
    return {"python_sha256": digest(canonical(random.Random(seed).getstate())),
            "torch_cpu_sha256": digest(bytes(torch.Generator(device="cpu").manual_seed(seed)
                                               .get_state().tolist()))}


def current_rng():
    return {"python_sha256": digest(canonical(random.getstate())),
            "torch_cpu_sha256": digest(bytes(torch.get_rng_state().tolist()))}


def _hash_fp32(h, header, value):
    """Preserve the length-prefixed header and little-endian float32 byte order."""
    h.update(struct.pack("<I", len(header)))
    h.update(header)
    flat = value.detach().contiguous().view(-1)
    for i in range(0, flat.numel(), 65536):
        chunk = flat[i:i+65536].tolist()
        h.update(struct.pack(f"<{len(chunk)}f", *chunk))


def model_snapshot(model):
    require(type(model) is SagaTransformer and type(model.config) is ModelConfig,
            "Unexpected model class/configuration")
    params = list(model.parameters())
    count = sum(p.numel() for p in params)
    require(params and model.config.parameter_count() == count
            and 0 < count <= MAX_PARAMETERS
            and all(p.device.type == "cpu" and p.dtype == torch.float32
                    and p.requires_grad for p in params), "Invalid model parameters")
    require(all(m.training for m in model.modules()), "Model not in training mode")
    require((model.embedding.weight is model.lm_head.weight) == model.config.tie_word_embeddings,
            "Embedding alias drift")
    # Include duplicate state_dict keys to bind the expected named tensor
    # layout; separately record aliases, which state bytes alone cannot show.
    h = hashlib.sha256(b"sagallm-model-fp32-le-v1\0")
    layout = []
    for name, value in sorted(model.state_dict().items()):
        require(value.device.type == "cpu" and value.dtype == torch.float32
                and bool(torch.isfinite(value).all()), "Invalid model state tensor")
        desc = {"name": name, "shape": list(value.shape), "dtype": "float32"}
        _hash_fp32(h, canonical(desc), value)
        layout.append(desc)
    aliases = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(p), []).append(name)
    topology = {"layout": layout, "aliases": sorted(sorted(v) for v in aliases.values()),
                "modules": [[name, type(m).__module__+"."+type(m).__qualname__,
                             {k:getattr(m,k) for k in ("heads","kv_heads","head_dim",
                                 "max_context","rope_theta","eps","in_features","out_features",
                                 "num_embeddings","embedding_dim") if hasattr(m,k)}]
                            for name,m in model.named_modules()]}
    return {"config": model.config.to_dict(), "parameter_count": count,
            "topology_sha256": digest(canonical(topology)), "state_sha256": h.hexdigest()}


def check_optimizer(model, optimizer, spec, lr, *, fresh=False):
    require(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups)==1
            and spec["name"] == "AdamW" and spec["gradient_clip_norm"] == 1.0
            and spec["fresh_optimizer_state"] is True, "Unexpected optimizer contract")
    group = optimizer.param_groups[0]
    expected = {"lr": lr, "betas": tuple(spec["betas"]), "eps": spec["eps"],
                "weight_decay": spec["weight_decay"]}
    for k in ("amsgrad", "maximize", "foreach", "fused", "capturable", "differentiable"):
        expected[k] = spec[k]
    # Recent PyTorch AdamW exposes this flag; older versions implement
    # decoupled decay directly. Unknown group options fail closed.
    if "decoupled_weight_decay" in group:
        expected["decoupled_weight_decay"] = True
    require(set(group) == set(expected)|{"params"}, "Unexpected AdamW option set")
    require(all(type(group[k]) is type(v) and group[k]==v for k,v in expected.items()),
            "AdamW option drift")
    require([id(p) for p in group["params"]] == [id(p) for p in model.parameters()],
            "AdamW parameter order/identity drift")
    if fresh:
        require(not optimizer.state and all(p.grad is None for p in model.parameters()),
                "Expected fresh optimizer and clean gradients")
    return {k: list(v) if isinstance(v,tuple) else v for k,v in expected.items()}


def optimizer_state_pin(model, optimizer, step):
    """Bounded finite CPU AdamW moment/state digest, in parameter order."""
    params=list(model.named_parameters())
    require(set(optimizer.state).issubset({p for _,p in params}), "Foreign optimizer state")
    if step==0:
        require(not optimizer.state, "Expected empty optimizer state")
        return digest(b"sagallm-adamw-empty-v1")
    h=hashlib.sha256(b"sagallm-adamw-state-v1\0")
    for name,p in params:
        state=optimizer.state.get(p,{})
        require(set(state)=={"step","exp_avg","exp_avg_sq"}, "AdamW moment keys drift")
        counter=state["step"]
        require(isinstance(counter,torch.Tensor) and counter.device.type=="cpu"
                and counter.numel()==1 and float(counter)==step, "AdamW state step drift")
        for key in ("exp_avg","exp_avg_sq"):
            value=state[key]
            require(isinstance(value,torch.Tensor) and value.device.type=="cpu"
                    and value.dtype==torch.float32 and value.shape==p.shape
                    and bool(torch.isfinite(value).all()), "Invalid AdamW moment")
            if key=="exp_avg_sq":
                require(bool((value>=0).all()), "Negative AdamW second moment")
            _hash_fp32(h, canonical([name, key, list(value.shape), step]), value)
    return h.hexdigest()


def contract_digest(contract):
    import json
    body = {k:v for k,v in contract.items() if k != "contract_sha256"}
    return digest((json.dumps(body, sort_keys=True, indent=2)+"\n").encode("utf-8"))


def profile_pin(profile):
    return digest(canonical(profile))


class RuntimeGuard:
    """Local checked runtime, bound to an externally supplied profile pin.

    Snapshot checks are not a sandbox or an authorization mechanism. A caller
    must independently establish the profile and checkpoint provenance.
    """
    def __init__(self, model, optimizer, contract, profile, *, expected_contract_sha256,
                 expected_profile_sha256):
        require(is_sha(expected_contract_sha256) and contract_digest(contract)==
                contract["contract_sha256"]==expected_contract_sha256,
                "Runtime contract digest drift")
        require(is_sha(expected_profile_sha256) and profile_pin(profile)==expected_profile_sha256,
                "Runtime profile digest drift")
        require(set(profile)=={"schema","contract_sha256","environment","initial_model","rng",
                               "scope"}
                and profile["schema"]==SCHEMA and profile["contract_sha256"]==expected_contract_sha256
                and profile["scope"]=="SYNTHETIC_ONLY"
                and contract["arm"]=="synthetic" and "parent_checkpoint_sha256" not in contract
                and contract["training_admission"]=="NOT_AUTHORIZED"
                and contract["device"]=="cpu" and contract["dtype"]=="float32",
                "Runtime profile scope drift")
        require(profile["environment"]==environment()
                and torch.are_deterministic_algorithms_enabled()
                and not torch.is_deterministic_algorithms_warn_only_enabled()
                and torch.get_default_dtype()==torch.float32
                and torch.get_float32_matmul_precision()=="highest",
                "Runtime environment drift")
        require(profile["rng"]==seed_state(contract["seed"])==current_rng(), "Initial RNG drift")
        actual=model_snapshot(model)
        require(actual==profile["initial_model"] and
                model.config.max_position_embeddings==contract["context"] and
                model.config.vocab_size==contract["tokenizer_vocab_size"],
                "Initial model state/configuration drift")
        from .curriculum_update_trace import plan_pin
        plan_pin(contract["trace_plan"])
        require(type(contract["per_update_lr"]) is list and
                len(contract["per_update_lr"])==len(contract["trace_plan"])
                and all(type(v) is float and 0<v<=0.001 for v in contract["per_update_lr"]),
                "Runtime LR coverage drift")
        opts=check_optimizer(model,optimizer,contract["optimizer"],
                             contract["per_update_lr"][0],fresh=True)
        self.model,self.optimizer=model,optimizer
        self.contract,self.profile=deepcopy(contract),deepcopy(profile)
        self.contract_sha256,self.profile_sha256=expected_contract_sha256,expected_profile_sha256
        self.initial_report={"contract_sha256":self.contract_sha256,
                             "runtime_profile_sha256":self.profile_sha256,
                             "initial_model_sha256":actual["state_sha256"],
                             "optimizer_options":opts,"rng":deepcopy(profile["rng"]),
                             "historical_checkpoint_loaded":False,
                             "training_admission":"NOT_AUTHORIZED"}
        self.state_sha256=actual["state_sha256"]
        self.optimizer_sha256=optimizer_state_pin(model,optimizer,0)
        self.next_update=0
        self.poisoned=False

    def check(self, model, optimizer, index, *, before_forward, after_step=False):
        return check_live_state(self,model,optimizer,index,
                                before_forward=before_forward,after_step=after_step)

    def returned(self, model, optimizer, index):
        return record_optimizer_return(self, model, optimizer, index)


def record_optimizer_return(guard, model, optimizer, index):
    # Dispatch through the concrete guard, including enrolled session checks.
    actual = guard.check(model, optimizer, index, before_forward=False, after_step=True)
    optimizer_sha = optimizer_state_pin(model, optimizer, index + 1)
    guard.state_sha256 = actual["state_sha256"]
    guard.optimizer_sha256 = optimizer_sha
    guard.next_update += 1
    return {"model_state_sha256": guard.state_sha256, "optimizer_state_sha256": optimizer_sha}


def check_live_state(self, model, optimizer, index, *, before_forward, after_step=False):
    require(not self.poisoned and model is self.model and optimizer is self.optimizer
            and index==self.next_update and 0<=index<len(self.contract["per_update_lr"]),
            "Runtime guard identity/update drift")
    require(contract_digest(self.contract)==self.contract_sha256
            and profile_pin(self.profile)==self.profile_sha256,
            "Runtime guard pin drift")
    require(environment()==self.profile["environment"] and torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled("cpu"), "Runtime environment drift")
    check_optimizer(model,optimizer,self.contract["optimizer"],
                    self.contract["per_update_lr"][index],fresh=(index==0 and before_forward))
    require(current_rng()==self.profile["rng"], "Runtime RNG drift")
    actual=model_snapshot(model)
    require(all(actual[k]==self.profile["initial_model"][k]
                for k in ("config","parameter_count","topology_sha256")),
            "Runtime model topology drift")
    if not after_step:
        require(actual["state_sha256"]==self.state_sha256,
                "Model state drift between updates")
        require(optimizer_state_pin(model,optimizer,index)==self.optimizer_sha256,
                "AdamW moment state drift")
    return actual

