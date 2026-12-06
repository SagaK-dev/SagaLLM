"""Bounded CPU response-gradient accumulation primitive.

Not connected to any curriculum training entry point. Tests exercise only
randomly initialized tiny models and synthetic token tensors. The caller
must separately establish authorization before using real training data.
"""
import hashlib
import json
import math
import re

import torch
from torch.nn import functional as F

from .java_instruction_sft import encode_row, pack
from .tokenization import FastBPETokenizer

MAX_ROWS = 6
MAX_CONTEXT = 384
MAX_PARAMETERS = 3_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def backward_response_group(model, rows, *, expected_tokens, microbatch_size=4,
                            _observe_microbatch=None):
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
            if _observe_microbatch is not None:
                _observe_microbatch(x, y)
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


def prepare_scheduled_group(raw_rows, *, schedule, expected_schedule_sha256,
                            update_index, tokenizer, expected_eos_id):
    """Re-encode ordered raw rows against a caller-pinned prospective schedule.

    Schedule is the d3 list of groups of measured row metadata, serialized
    exactly as pilot.digest. The caller must obtain the pin and tokenizer
    from the independently verified replay, not from untrusted input.
    No model, optimizer, file loading, or authorization is involved.
    """
    require(type(expected_schedule_sha256) is str and
            re.fullmatch(r"[0-9a-f]{64}", expected_schedule_sha256),
            "Invalid schedule pin")
    require(type(schedule) is list and 1 <= len(schedule) <= 64,
            "Invalid schedule length")
    require(type(update_index) is int and 0 <= update_index < len(schedule),
            "Invalid update index")
    seen = set()
    for group in schedule:
        require(type(group) is list and 1 <= len(group) <= MAX_ROWS,
                "Invalid scheduled group")
        for entry in group:
            require(type(entry) is dict and set(entry) ==
                    {"row_sha256", "family", "positions", "supervised"},
                    "Invalid scheduled row metadata")
            h = entry["row_sha256"]
            require(type(h) is str and re.fullmatch(r"[0-9a-f]{64}", h)
                    and h not in seen, "Invalid or repeated scheduled row")
            require(type(entry["family"]) is str and 0 < len(entry["family"]) <= 240
                    and type(entry["positions"]) is int
                    and type(entry["supervised"]) is int
                    and 0 < entry["supervised"] <= entry["positions"] <= MAX_CONTEXT,
                    "Invalid scheduled row dimensions")
            seen.add(h)
    digest = hashlib.sha256(
        (json.dumps(schedule, sort_keys=True, indent=2) + "\n").encode("utf-8")
    ).hexdigest()
    require(digest == expected_schedule_sha256, "Schedule digest drift")
    group = schedule[update_index]
    require(type(raw_rows) in (list, tuple) and len(raw_rows) == len(group),
            "Scheduled row count drift")
    require(type(expected_eos_id) is int and expected_eos_id >= 0
            and tokenizer.SPECIAL["<eos>"] == expected_eos_id
            and tokenizer.SPECIAL["<bos>"] != expected_eos_id,
            "Tokenizer EOS drift")
    encoded = []
    for raw, entry in zip(raw_rows, group):
        require(type(raw) is dict, "Invalid raw row")
        # Byte-compatible with java_algorithm_curriculum.canonical.
        h = hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
        require(h == entry["row_sha256"] and raw.get("family") == entry["family"],
                "Scheduled row identity drift")
        row = encode_row(raw, tokenizer, MAX_CONTEXT)
        require(row is not None, "Scheduled row exceeds context")
        x, y = row["x"], row["y"]
        n = int((y != -100).sum())
        require(len(x) == len(y) == entry["positions"]
                and n == row["response_tokens"] == entry["supervised"]
                and bool((y[:-n] == -100).all())
                and bool((y[-n:] != -100).all()),
                "Scheduled response dimensions drift")
        require(int(y[-1]) == expected_eos_id
                and not bool((x == expected_eos_id).any()),
                "Terminal EOS integrity drift")
        require(bool((y[:-1][y[:-1] != -100] ==
                      x[1:][y[:-1] != -100]).all()),
                "Scheduled shifted label drift")
        # Do not return prompt/source text or caller-owned encoded tensors.
        encoded.append({"x": x, "y": y, "response_tokens": n})
    return encoded, {"schedule_sha256": digest, "update_index": update_index,
                     "row_sha256": [entry["row_sha256"] for entry in group],
                     "supervised_tokens": sum(entry["supervised"] for entry in group),
                     "sequence_positions": sum(entry["positions"] for entry in group)}


# Historical v0.18 artifact 14743051466, run 44994208434.
# Do not accept a caller-selected replacement pin or backend.
V018_TOKENIZER_SHA256 = "186566808cb03e328cac9a6b7b384a8d0aefc54ccb83fbe97782a751726682fe"
MAX_TOKENIZER_BYTES = 8 * 1024 * 1024
EXPECTED_SPECIAL = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate tokenizer JSON key")
        result[key] = value
    return result


def _invalid_json_constant(value):
    raise ValueError("Invalid tokenizer JSON constant")


def _load_v018_tokenizer(raw):
    """Verify immutable bytes before parsing; no file reread or fallback."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_TOKENIZER_BYTES,
            "Invalid tokenizer byte snapshot")
    digest = hashlib.sha256(raw).hexdigest()
    require(digest == V018_TOKENIZER_SHA256, "Historical tokenizer digest drift")
    payload = json.loads(raw.decode("utf-8"),
                         object_pairs_hook=_unique_json_object,
                         parse_constant=_invalid_json_constant)
    require(type(payload) is dict and set(payload) == {"type", "engine"}
            and payload["type"] == "hf_byte_bpe_v1"
            and type(payload["engine"]) is dict,
            "Unexpected historical tokenizer format")
    engine = payload["engine"]
    require(engine.get("truncation") is None and engine.get("padding") is None,
            "Tokenizer truncation or padding configured")
    tokenizer = FastBPETokenizer.from_payload(payload)
    vocab = tokenizer.vocab_size
    require(tokenizer.SPECIAL == EXPECTED_SPECIAL
            and all(tokenizer.engine.token_to_id(k) == v
                    for k, v in EXPECTED_SPECIAL.items())
            and type(vocab) is int and 260 <= vocab <= 262144,
            "Historical tokenizer special IDs or vocabulary drift")
    # Smoke probes are not historical golden vectors and cannot prove
    # equivalence for every input or across native library versions.
    for probe in ("public class Main {}\n", "日本語と Java 17\n", "  a\t b\n"):
        ids = tokenizer.encode(probe)
        require(bool(ids) and all(type(i) is int and 4 <= i < vocab for i in ids)
                and tokenizer.decode(ids) == probe, "Tokenizer probe drift")
    return tokenizer, digest


def prepare_v018_scheduled_group(raw_rows, *, schedule, expected_schedule_sha256,
                                 update_index, tokenizer_bytes):
    """Pinned-byte preparation only; does not authorize or perform training.

    The caller still must verify the schedule's artifact/arm/seed provenance.
    A freshly constructed native tokenizer is used internally and is not
    returned. The digest covers the actual x/y tensors before any optimizer
    or forward call; it is not proof of subsequent exposure.
    """
    from importlib.metadata import version

    tokenizer, digest = _load_v018_tokenizer(tokenizer_bytes)
    rows, report = prepare_scheduled_group(
        raw_rows, schedule=schedule, expected_schedule_sha256=expected_schedule_sha256,
        update_index=update_index, tokenizer=tokenizer, expected_eos_id=2)
    vocab = tokenizer.vocab_size
    encoded_snapshot = []
    for row in rows:
        x, y = row["x"], row["y"]
        require(int(x[0]) == 1 and int(y[-1]) == 2
                and bool(((x[1:] >= 4) & (x[1:] < vocab)).all())
                and bool(((y[:-1] == -100) |
                          ((y[:-1] >= 4) & (y[:-1] < vocab))).all()),
                "Unexpected special or out-of-vocabulary token")
        encoded_snapshot.append({"x": x.tolist(), "y": y.tolist()})
    encoded_bytes = json.dumps(encoded_snapshot, sort_keys=True,
                               separators=(",", ":")).encode("utf-8")
    report.update({"tokenizer_sha256": digest, "tokenizer_format": "hf_byte_bpe_v1",
                   "tokenizer_runtime_version": version("tokenizers"),
                   "tokenizer_vocab_size": vocab, "eos_id": 2,
                   "encoded_group_sha256": hashlib.sha256(encoded_bytes).hexdigest(),
                   "actual_optimizer_exposure": "NOT_RUN",
                   "training_admission": "NOT_AUTHORIZED"})
    return rows, report
