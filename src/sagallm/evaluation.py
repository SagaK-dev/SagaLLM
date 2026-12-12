"""Basic held-out language-model validation; not a standardized benchmark suite."""
from __future__ import annotations
import math
from pathlib import Path
import torch
from .config import ModelConfig
from .model import SagaTransformer
from .tokenization import load_tokenizer
from .training import (TEXT_SAMPLER_VERSION, load_tokens, resolve_device, restore_checkpoint,
                       sample_batch, verify_checkpoint_tokenizer)
from .shards import TokenShardDataset


@torch.inference_mode()
def evaluate_language_model(checkpoint: str | Path, tokenizer_file: str | Path, data_file: str | Path,
                            *, block_size: int = 64, batches: int = 4, batch_size: int = 2,
                            device_name: str = "auto", seed: int = 42,
                            split: str = "validation", allow_training_data: bool = False) -> dict:
    if batches < 1 or batch_size < 1:
        raise ValueError("batches and batch_size must be positive")
    tokenizer = load_tokenizer(tokenizer_file)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**state["config"])
    verify_checkpoint_tokenizer(state, tokenizer_file)
    if tokenizer.vocab_size > config.vocab_size:
        raise ValueError("Tokenizer and checkpoint vocabulary mismatch")
    if not 1 <= block_size <= config.max_position_embeddings:
        raise ValueError("Invalid block size")
    device = resolve_device(device_name)
    model = SagaTransformer(config)
    source_training_sha = state.get('train_state', {}).get('dataset_sha256')
    restore_checkpoint(state, model)
    del state
    model.to(device).eval()
    if Path(data_file).is_dir():
        dataset = TokenShardDataset(data_file, split=split, block_size=block_size,
                                    tokenizer_path=tokenizer_file)
        digest = dataset.data_sha + ':' + dataset.manifest['tokenizer_sha256']
        if split == 'train' and not allow_training_data:
            raise ValueError('Training split cannot be reported as held-out evaluation')
    else:
        dataset, digest = load_tokens(data_file, tokenizer)
    if not allow_training_data and digest == source_training_sha:
        raise ValueError('Evaluation data matches the checkpoint training data; use held-out data')
    generator = torch.Generator().manual_seed(seed)
    total_loss = 0.0
    correct = 0
    count = 0
    for _ in range(batches):
        x, y = sample_batch(dataset, block_size, batch_size, generator, device)
        result = model(x, labels=y)
        count += y.numel()
        total_loss += float(result.loss.item()) * y.numel()
        correct += int((result.logits.argmax(dim=-1) == y).sum().item())
    average = total_loss / count
    return {"loss": average, "perplexity": math.exp(min(average, 80)),
            "next_token_accuracy": correct/count, "evaluated_tokens": count,
            "data_sha256": digest, "model_checkpoint": str(checkpoint),
            "device": str(device), "evaluation_type": "next_token_" + ("training_data_smoke" if allow_training_data else "heldout"),
            "split": split if isinstance(dataset, TokenShardDataset) else "file",
            "text_sampler_version": TEXT_SAMPLER_VERSION if isinstance(dataset, torch.Tensor) else None,
            "sampled_with_replacement": True}
