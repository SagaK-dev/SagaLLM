"""Bounded CPU response-gradient accumulation primitive.

Not connected to any curriculum training entry point. Tests exercise only
randomly initialized tiny models and synthetic token tensors. The caller
must separately establish authorization before using real training data.
"""
import math

import torch
from torch.nn import functional as F

from .java_instruction_sft import pack

MAX_ROWS = 6
MAX_CONTEXT = 384
MAX_PARAMETERS = 3_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def backward_response_group(model, rows, *, expected_tokens, microbatch_size=4):
    """Accumulate sum CE / total supervised labels, without an optimizer step.

    Requires clean gradients, CPU float32 parameters, and explicit expected
    label count. All input rows are validated before forward/backward.
    Any failure after accumulation begins clears partial gradients. The
    caller owns optimizer stepping, clipping, tracing and admission.
    """
    require(isinstance(rows,(tuple,list)) and 1<=len(rows)<=MAX_ROWS,
            "Update group outside row bound")
    require(type(microbatch_size) is int and 1<=microbatch_size<=4,
            "Invalid microbatch size")
    require(type(expected_tokens) is int and expected_tokens>0,
            "Invalid expected token count")
    params=list(model.parameters())
    require(model.training and params and
            sum(p.numel() for p in params)<=MAX_PARAMETERS and
            all(p.device.type=="cpu" and p.dtype==torch.float32 for p in params),
            "Expected bounded CPU float32 training model")
    require(all(p.grad is None for p in params),"Clear gradients before update group")
    require(not torch.is_inference_mode_enabled() and torch.is_grad_enabled(),
            "Gradients must be enabled")
    require(not torch.is_autocast_enabled("cpu"),"CPU autocast is not supported")
    context=model.config.max_position_embeddings
    vocab=model.config.vocab_size
    require(type(context) is int and 1<=context<=MAX_CONTEXT and
            type(vocab) is int and vocab>0,"Invalid bounded model configuration")
    observed=0
    for row in rows:
        require(isinstance(row,dict) and "x" in row and "y" in row,"Missing encoded row")
        x,y=row["x"],row["y"]
        require(all(isinstance(t,torch.Tensor) and t.ndim==1 and
                    t.dtype==torch.long and t.device.type=="cpu" for t in (x,y))
                and x.shape==y.shape and 1<=len(x)<=context,"Invalid encoded shape")
        require(bool(((x>=0)&(x<vocab)).all()) and
                bool(((y==-100)|((y>=0)&(y<vocab))).all()),"Token outside vocabulary")
        n=int((y!=-100).sum())
        require(n>0 and bool((y[:-n]==-100).all()) and
                bool((y[-n:]!=-100).all()),"Invalid response-only suffix mask")
        # All supervised labels except the final one have a visible
        # successor in x. A suffix mask/count alone cannot establish this.
        require(bool((y[:-1][y[:-1]!=-100]==x[1:][y[:-1]!=-100]).all()),
                "Shifted response label drift")
        if "response_tokens" in row:
            require(type(row["response_tokens"]) is int and row["response_tokens"]==n,
                    "Declared response count drift")
        observed+=n
    require(observed==expected_tokens,"Update response token count drift")
    total_loss=0.0
    padded=0
    steps=0
    try:
        for i in range(0,len(rows),microbatch_size):
            x,y=pack(rows[i:i+microbatch_size])
            logits=model(x).logits
            require(logits.shape==(*x.shape,vocab),"Unexpected logits shape")
            loss=F.cross_entropy(logits.reshape(-1,vocab).float(),y.reshape(-1),
                                 ignore_index=-100,reduction="sum")
            require(bool(torch.isfinite(loss)),"Nonfinite response loss")
            total_loss+=float(loss.detach())
            (loss/observed).backward()
            padded+=x.numel()
            steps+=1
        grads=[p.grad for p in params if p.requires_grad]
        require(grads and all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
                and math.isfinite(total_loss),"Missing or nonfinite gradients")
    except BaseException:
        model.zero_grad(set_to_none=True)
        raise
    return {"rows":len(rows),"supervised_tokens":observed,
            "microbatches":steps,"padded_positions":padded,
            "response_loss":total_loss/observed,"optimizer_steps":0}
