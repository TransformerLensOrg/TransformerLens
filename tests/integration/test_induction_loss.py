"""Induction evaluation on native models with small vocabularies."""

import pytest
import torch

from transformer_lens import TransformerBridge
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.evals import induction_loss


@pytest.mark.parametrize("d_vocab, d_vocab_out", [(64, -1), (512, -1), (20000, 64)])
def test_induction_loss_uses_valid_input_and_target_tokens(d_vocab: int, d_vocab_out: int) -> None:
    cfg = TransformerBridgeConfig(
        d_model=16,
        d_head=8,
        n_heads=2,
        n_layers=1,
        n_ctx=8,
        d_vocab=d_vocab,
        d_vocab_out=d_vocab_out,
        d_mlp=32,
        act_fn="relu",
        normalization_type="LN",
        seed=0,
        device="cpu",
    )
    model = TransformerBridge.boot_native(cfg).eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        loss = induction_loss(model, batch_size=1, subseq_len=3, prepend_bos=False)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
