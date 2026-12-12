from unittest.mock import patch

import pytest
import torch
from sagallm.config import ModelConfig
from sagallm.model import SagaTransformer
from sagallm.tokenization import ByteBPETokenizer
from sagallm.training import pretrain, checkpoint_load, sample_batch
from sagallm.post_training import sft_train


def test_pretrain_resume_checkpoint(tmp_path):
    tok = ByteBPETokenizer.train(['hello hello hello' * 30], vocab_size=300)
    tpath = tmp_path / 'tokens.json'
    tok.save(tpath)
    corpus = tmp_path / 'corpus.txt'
    corpus.write_text('hello hello world ' * 80, encoding='utf8')
    checkpoint = tmp_path / 'model.pt'
    cfg = ModelConfig.load('configs/model/tiny.yaml')
    first = pretrain(cfg, tpath, corpus, checkpoint, steps=2, batch_size=1, block_size=8, schedule_steps=3)
    with patch.object(torch, 'load', wraps=torch.load) as load, patch.object(torch, 'save', wraps=torch.save) as save:
        second = pretrain(cfg, tpath, corpus, checkpoint, steps=3, batch_size=1, block_size=8,
                          checkpoint_every=1, resume=True)
        load.assert_called_once()
        save.assert_called_once()
    assert first['steps'] == 2 and second['steps'] == 3
    model = SagaTransformer(cfg)
    state = checkpoint_load(checkpoint, model)
    assert state['step'] == 3
    assert state['train_state']['text_sampler_version'] == 2


def test_text_sampling_includes_final_label():
    rng = torch.Generator().manual_seed(0)
    x, y = sample_batch(torch.arange(5), 4, 1, rng, 'cpu')
    assert x.tolist() == [[0, 1, 2, 3]]
    assert y.tolist() == [[1, 2, 3, 4]]
    with pytest.raises(ValueError, match='Dataset'):
        sample_batch(torch.arange(4), 4, 1, rng, 'cpu')


@pytest.mark.parametrize('lr', [float('nan'), float('inf')])
def test_nonfinite_lr_rejected_before_loading_data(lr):
    with pytest.raises(ValueError, match='hyperparameters'):
        pretrain(ModelConfig.load('configs/model/tiny.yaml'), '', '', '', lr=lr)
    with pytest.raises(ValueError, match='lr'):
        sft_train('', '', '', '', lr=lr)


def test_one_batch_overfit():
    torch.manual_seed(9)
    cfg = ModelConfig(vocab_size=300,hidden_size=32,num_layers=1,num_heads=4,num_kv_heads=2,intermediate_size=64,max_position_embeddings=16)
    model = SagaTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    x = torch.tensor([[4, 10, 12, 4, 10, 12]], dtype=torch.long)
    y = torch.tensor([[10, 12, 4, 10, 12, 4]], dtype=torch.long)
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss = model(x, labels=y).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
