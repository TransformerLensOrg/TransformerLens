"""train() step counting: max_steps per epoch and checkpoint names across epochs."""

import os

import torch
from torch import nn
from torch.utils.data import Dataset

from transformer_lens.tools.training import TrainConfig, train


class _Samples(Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {"tokens": torch.zeros(4, dtype=torch.long)}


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
