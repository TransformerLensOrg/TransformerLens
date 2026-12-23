"""train() step counting, checkpointing, and batch attention_mask forwarding."""

import copy
import os

import torch
from torch import nn
from torch.utils.data import Dataset

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.tools.training import TrainConfig, train


class _Samples(Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {"tokens": torch.zeros(4, dtype=torch.long)}


class _MaskedSamples(Dataset):
    def __init__(self, tokens: torch.Tensor, attention_mask: torch.Tensor) -> None:
        self.tokens = tokens
        self.attention_mask = attention_mask

    def __len__(self):
        return self.tokens.shape[0]

    def __getitem__(self, idx):
        return {
            "tokens": self.tokens[idx],
            "attention_mask": self.attention_mask[idx],
        }


class _CountingLM(nn.Module):
    """Minimal train() model that counts its forward calls (one per training step)."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.head = nn.Linear(4, 8)
        self.calls = 0

    def forward(self, tokens, return_type="loss"):
        self.calls += 1
        logits = self.head(self.embed(tokens))
        return nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 8), tokens[:, 1:].reshape(-1))


class _MaskRecordingLM(nn.Module):
    """Minimal train() model that records every attention_mask passed to forward."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.head = nn.Linear(4, 8)
        self.seen_masks: list[torch.Tensor | None] = []

    def forward(self, tokens, return_type="loss", attention_mask=None):
        self.seen_masks.append(attention_mask)
        logits = self.head(self.embed(tokens))
        return nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 8), tokens[:, 1:].reshape(-1))


def _cfg(**kwargs) -> TrainConfig:
    return TrainConfig(batch_size=1, device="cpu", print_every=None, **kwargs)


def test_max_steps_runs_exactly_that_many_steps_per_epoch():
    model = _CountingLM()
    train(model, _cfg(num_epochs=2, max_steps=3), _Samples(8))
    assert model.calls == 2 * 3


def test_max_steps_zero_skips_training():
    model = _CountingLM()
    train(model, _cfg(num_epochs=1, max_steps=0), _Samples(8))
    assert model.calls == 0


def test_max_steps_above_dataset_length_runs_full_epoch():
    model = _CountingLM()
    train(model, _cfg(num_epochs=1, max_steps=100), _Samples(5))
    assert model.calls == 5


def _checkpoints(path):
    return sorted(os.listdir(path), key=lambda f: int(f[6:-3]))


def test_checkpoints_from_later_epochs_do_not_overwrite_earlier_ones(tmp_path):
    # 6 batches per epoch is not a multiple of save_every, so per-epoch and
    # across-epoch counting give different files.
    model = _CountingLM()
    train(model, _cfg(num_epochs=2, save_every=4, save_dir=str(tmp_path)), _Samples(6))
    assert model.calls == 12
    assert _checkpoints(tmp_path) == ["model_4.pt", "model_8.pt", "model_12.pt"]


def test_run_ending_on_save_every_boundary_saves_final_weights(tmp_path):
    model = _CountingLM()
    train(model, _cfg(num_epochs=1, max_steps=4, save_every=4, save_dir=str(tmp_path)), _Samples(8))
    assert model.calls == 4
    assert _checkpoints(tmp_path) == ["model_4.pt"]
    saved = torch.load(tmp_path / "model_4.pt")
    for name, value in model.state_dict().items():
        assert torch.equal(saved[name], value)


def test_train_forwards_attention_mask_when_present():
    tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
    model = _MaskRecordingLM()
    train(model, _cfg(num_epochs=1, seed=0), _MaskedSamples(tokens, mask))
    assert len(model.seen_masks) == 2
    assert all(m is not None for m in model.seen_masks)
    expected = {tuple(row.tolist()) for row in mask}
    actual = {tuple(m.squeeze(0).tolist()) for m in model.seen_masks if m is not None}
    assert actual == expected


def test_train_ignores_masked_padding_tokens_on_bridge():
    cfg = TransformerBridgeConfig(
        d_model=16,
        d_head=8,
        n_heads=2,
        n_layers=1,
        n_ctx=8,
        d_vocab=16,
        act_fn="relu",
        normalization_type="LN",
        device="cpu",
    )
    torch.manual_seed(0)
    bridge_a = TransformerBridge.boot_native(cfg)
    bridge_b = copy.deepcopy(bridge_a)

    mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.long)
    ds_a = _MaskedSamples(torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long), mask)
    ds_b = _MaskedSamples(torch.tensor([[1, 2, 3, 9, 10, 11]], dtype=torch.long), mask)

    train_cfg = TrainConfig(
        num_epochs=1, batch_size=1, lr=1e-2, seed=0, device="cpu", print_every=None
    )
    train(bridge_a, train_cfg, ds_a)
    train(bridge_b, train_cfg, ds_b)

    for (name, param_a), (_, param_b) in zip(
        bridge_a.named_parameters(), bridge_b.named_parameters()
    ):
        assert torch.allclose(param_a, param_b, atol=1e-6), f"Parameter {name} diverged on padding"
