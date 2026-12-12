"""Single-device pretraining, validation, and resumable checkpoints."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import time
import torch
from .config import ModelConfig
from .model import SagaTransformer
from .tokenization import ByteBPETokenizer, load_tokenizer
from .shards import TokenShardDataset

TEXT_SAMPLER_VERSION = 2


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    if device.type == "mps" and not (hasattr(torch.backends,"mps") and torch.backends.mps.is_available()):
        raise ValueError("MPS is not available")
    return device


def load_tokens(path: str | Path, tokenizer: ByteBPETokenizer) -> tuple[torch.Tensor, str]:
    raw = Path(path).read_bytes()
    data = tokenizer.encode(raw.decode("utf-8"), add_eos=True)
    if len(data) < 2:
        raise ValueError("Dataset is too short")
    return torch.tensor(data, dtype=torch.long), hashlib.sha256(raw).hexdigest()


def sample_batch(tokens: torch.Tensor | TokenShardDataset, block_size: int, batch_size: int,
                 generator: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw aligned inputs and next-token labels, including the last valid window."""
    if isinstance(tokens, TokenShardDataset):
        return tokens.sample(generator, batch_size, device)
    if len(tokens) <= block_size:
        raise ValueError("Dataset must contain at least block_size + 1 tokens")
    windows = tokens.unfold(0, block_size + 1, 1)
    starts = torch.randint(len(windows), (batch_size,), generator=generator)
    batch = windows[starts].to(device)
    return batch[:, :-1], batch[:, 1:]


def _validation_loss(model: SagaTransformer, validation: TokenShardDataset,
                     *, batch_size: int, batches: int, device: torch.device, seed: int) -> float:
    generator = torch.Generator(device='cpu').manual_seed(seed)
    was_training = model.training
    model.eval()
    total = 0.0
    try:
        with torch.inference_mode():
            for _ in range(batches):
                x, y = validation.sample(generator, batch_size, device)
                total += float(model(x, labels=y).loss.item())
    finally:
        model.train(was_training)
    return total / batches


def verify_checkpoint_tokenizer(checkpoint_state: dict, tokenizer_file: str | Path) -> None:
    """Reject a token vocabulary that differs from the vocabulary used in training."""
    expected = checkpoint_state.get('train_state', {}).get('tokenizer_sha256')
    if expected is not None and expected != hashlib.sha256(Path(tokenizer_file).read_bytes()).hexdigest():
        raise ValueError('Checkpoint tokenizer SHA-256 does not match the tokenizer file')


def checkpoint_save(path: str | Path, model: SagaTransformer, optimizer: torch.optim.Optimizer,
                    step: int, config: ModelConfig, train_state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
             "config": config.to_dict(), "train_state": train_state, "cpu_rng_state": torch.get_rng_state(),
             "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "mps_rng_state": torch.mps.get_rng_state() if hasattr(torch, "mps") and torch.backends.mps.is_available() else None}
    torch.save(state, temporary)
    temporary.replace(path)


def checkpoint_load(path: str | Path, model: SagaTransformer,
                    optimizer: torch.optim.Optimizer | None = None) -> dict:
    # Checkpoints are still trusted input only; never accept untrusted files.
    state = torch.load(path, map_location="cpu", weights_only=True)
    restore_checkpoint(state, model, optimizer)
    return state


def restore_checkpoint(state: dict, model: SagaTransformer,
                       optimizer: torch.optim.Optimizer | None = None) -> None:
    """Use the same checkpoint whose configuration and provenance were checked."""
    if state["config"] != model.config.to_dict():
        raise ValueError("Checkpoint model configuration mismatch")
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])


def pretrain(model_config: ModelConfig, tokenizer_path: str | Path, dataset_path: str | Path,
             checkpoint_path: str | Path, *, steps: int = 8, batch_size: int = 2,
             block_size: int = 32, grad_accum: int = 1, lr: float = 3e-4,
             warmup_steps: int = 1, seed: int = 42, device_name: str = 'auto',
             resume: bool = False, allow_large: bool = False, log_path: str | Path | None = None,
             schedule_steps: int | None = None, checkpoint_every: int = 0,
             validate_every: int = 0, validation_batches: int = 2) -> dict:
    """Reproducible single-device training on text or disk-backed binary shards.

    `steps` is the absolute final optimizer step. Fix `schedule_steps` at the
    start of an interrupted run so extending a run cannot silently change LR.
    """
    if model_config.parameter_count() > 200_000_000 and not allow_large:
        raise ValueError('Models above 200M parameters require explicit --allow-large')
    if steps < 1 or batch_size < 1 or grad_accum < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid training hyperparameters')
    if warmup_steps < 0 or checkpoint_every < 0 or validate_every < 0 or validation_batches < 1:
        raise ValueError('Invalid schedule or checkpoint intervals')
    if not 1 <= block_size <= model_config.max_position_embeddings:
        raise ValueError('Invalid block_size')
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.vocab_size > model_config.vocab_size:
        raise ValueError('Tokenizer vocabulary exceeds model vocabulary')
    dataset_path = Path(dataset_path)
    if dataset_path.is_dir():
        tokens = TokenShardDataset(dataset_path, split='train', block_size=block_size,
                                  tokenizer_path=tokenizer_path)
        validation = None
        if validate_every:
            validation = TokenShardDataset(dataset_path, split='validation', block_size=block_size,
                                           tokenizer_path=tokenizer_path)
        data_sha = tokens.data_sha + ':' + tokens.manifest['tokenizer_sha256']
    else:
        tokens, data_sha = load_tokens(dataset_path, tokenizer)
        validation = None
    token_sha = hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()
    loaded = torch.load(checkpoint_path, map_location='cpu', weights_only=True) if resume else None
    previous = loaded['train_state'] if resume else None
    if schedule_steps is None:
        schedule_steps = int(previous['schedule_total_steps']) if resume else steps
    if schedule_steps < steps:
        raise ValueError('schedule_steps cannot be shorter than final steps')
    settings = {
        'dataset_sha256': data_sha, 'tokenizer_sha256': token_sha,
        'base_lr': lr, 'schedule_total_steps': schedule_steps,
        'warmup_steps': warmup_steps, 'batch_size': batch_size,
        'block_size': block_size, 'grad_accum': grad_accum,
    }
    device = resolve_device(device_name)
    torch.manual_seed(seed)
    random_generator = torch.Generator(device='cpu').manual_seed(seed)
    model = SagaTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    starting_step = 0
    if resume:
        for key, expected in settings.items():
            if previous.get(key) != expected:
                raise ValueError(f'Cannot resume: {key} changed ({previous.get(key)!r} != {expected!r})')
        restore_checkpoint(loaded, model, optimizer)
        random_generator.set_state(previous['data_rng_state'])
        torch.set_rng_state(loaded['cpu_rng_state'])
        if device.type == 'cuda' and loaded.get('cuda_rng_state_all') is not None:
            torch.cuda.set_rng_state_all(loaded['cuda_rng_state_all'])
        if device.type == 'mps' and loaded.get('mps_rng_state') is not None:
            torch.mps.set_rng_state(loaded['mps_rng_state'])
        starting_step = int(loaded['step'])
        if starting_step >= steps:
            raise ValueError('Requested steps must exceed checkpoint step')
    if isinstance(tokens, torch.Tensor):
        # Earlier checkpoints excluded the final label. Preserve their RNG-to-window mapping.
        version = previous.get('text_sampler_version', 1) if resume else TEXT_SAMPLER_VERSION
        if version == 1:
            tokens = tokens[:-1]
        elif version != TEXT_SAMPLER_VERSION:
            raise ValueError('Unknown text sampler version')
        settings['text_sampler_version'] = version
    del loaded
    logs = []
    start_time = time.monotonic()
    model.train()
    for step in range(starting_step, steps):
        rate = min(1.0, (step + 1) / max(warmup_steps, 1))
        if step >= warmup_steps:
            rate = 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) /
                                        max(1, schedule_steps - warmup_steps)))
        for group in optimizer.param_groups:
            group['lr'] = lr * rate
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(grad_accum):
            x, y = sample_batch(tokens, block_size, batch_size, random_generator, device)
            loss = model(x, labels=y).loss
            (loss / grad_accum).backward()
            losses.append(float(loss.item()))
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        elapsed = max(time.monotonic() - start_time, 1e-6)
        metrics = {
            'step': step + 1, 'loss': sum(losses) / len(losses),
            'lr': optimizer.param_groups[0]['lr'], 'grad_norm': grad_norm,
            'tokens_seen': (step+1)*batch_size*block_size*grad_accum,
            'steps_per_second': (step+1-starting_step) / elapsed, 'device': str(device),
        }
        if validation and ((step + 1) % validate_every == 0 or step + 1 == steps):
            metrics['validation_loss'] = _validation_loss(
                model, validation, batch_size=batch_size, batches=validation_batches,
                device=device, seed=seed)
        if log_path:
            logs.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False), flush=True)
        if step + 1 == steps or (checkpoint_every and (step + 1) % checkpoint_every == 0):
            state = {**settings, 'data_rng_state': random_generator.get_state()}
            checkpoint_save(checkpoint_path, model, optimizer, step + 1, model_config, state)
    if log_path:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            for item in logs:
                stream.write(json.dumps(item) + '\n')
    return {
        'checkpoint': str(checkpoint_path), 'final_loss': metrics['loss'], 'steps': steps,
        'device': str(device), 'duration_sec': time.monotonic()-start_time,
        'validation_loss': metrics.get('validation_loss'),
    }
