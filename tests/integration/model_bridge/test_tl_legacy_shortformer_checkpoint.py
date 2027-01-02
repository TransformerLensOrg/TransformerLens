"""The released shortformer checkpoint on the bridge, against a forward written
from its raw ``.pth``: positions feed the q/k inputs after ln1 and never the
residual stream or the values."""

from __future__ import annotations

import pytest
import torch
from huggingface_hub import hf_hub_download

from transformer_lens.model_bridge.bridge import TransformerBridge

REPO = "NeelNanda/Attn-Only-2L512W-Shortformer-6B-big-lr"
PROMPT = "The quick brown fox jumps over the lazy dog because it was in a hurry."


def _reference_logits(sd: dict, tokens: torch.Tensor, n_layers: int, d_head: int) -> torch.Tensor:
    """Attention-only, no-norm shortformer forward on the raw TL-format state dict."""
    seq = tokens.shape[1]
    resid = sd["embed.W_E"][tokens]
    pos = sd["pos_embed.W_pos"][:seq]
    future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    for layer in range(n_layers):
        p = f"blocks.{layer}.attn."
        qk_input = resid + pos
        q = torch.einsum("bpd,hde->bphe", qk_input, sd[p + "W_Q"]) + sd[p + "b_Q"]
        k = torch.einsum("bpd,hde->bphe", qk_input, sd[p + "W_K"]) + sd[p + "b_K"]
        v = torch.einsum("bpd,hde->bphe", resid, sd[p + "W_V"]) + sd[p + "b_V"]
        scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / d_head**0.5
        pattern = scores.masked_fill(future, float("-inf")).softmax(-1)
        z = torch.einsum("bhqk,bkhe->bqhe", pattern, v)
        resid = resid + torch.einsum("bqhe,hed->bqd", z, sd[p + "W_O"]) + sd[p + "b_O"]
    logits = resid @ sd["unembed.W_U"]
    return logits + sd["unembed.b_U"] if "unembed.b_U" in sd else logits


@pytest.fixture(scope="module")
def bridge() -> TransformerBridge:
    return TransformerBridge.boot_tl_legacy(REPO, device="cpu")


@pytest.fixture(scope="module")
def raw_state_dict() -> dict:
    path = hf_hub_download(REPO, "model_final.pth")
    return torch.load(path, map_location="cpu", weights_only=True)


def test_logits_match_a_forward_from_the_raw_checkpoint(bridge, raw_state_dict):
    cfg = bridge.cfg
    assert cfg.positional_embedding_type == "shortformer"
    assert cfg.normalization_type is None and cfg.attn_only
    tokens = bridge.to_tokens(PROMPT)
    with torch.no_grad():
        logits = bridge(tokens, return_type="logits")
        expected = _reference_logits(raw_state_dict, tokens, cfg.n_layers, cfg.d_head)
        no_positions = _reference_logits(
            {
                **raw_state_dict,
                "pos_embed.W_pos": torch.zeros_like(raw_state_dict["pos_embed.W_pos"]),
            },
            tokens,
            cfg.n_layers,
            cfg.d_head,
        )
    # Positions move these logits by ~22; the fp32 gap to the reference is ~2e-5 (3e-14 in fp64).
    assert (no_positions - expected).abs().max() > 1.0
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-4)
