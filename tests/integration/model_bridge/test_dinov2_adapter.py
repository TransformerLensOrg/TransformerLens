"""Real-weight DINOv2 parity: the bridge against an independently loaded HF model.

Slow-marked: the checkpoints are not in the CI cache allowlist; test_dinov2_tiny.py
keeps the same surfaces in CI on random weights.
"""

import pytest
import torch
from transformers import AutoModel

from transformer_lens.model_bridge import TransformerBridge

pytestmark = pytest.mark.slow

MODELS = ["facebook/dinov2-small", "facebook/dinov2-with-registers-small"]
# 224 interpolates the position embeddings; 518 is the grid they were trained on.
SIZES = [224, 518]
ATOL = 1e-5

# Bridge hook in block i -> (HF module under encoder.layer.{i}, whether its input or output).
BLOCK_HOOKS = {
    "hook_resid_pre": ("", "input"),
    "ln1.hook_out": ("norm1", "output"),
    "attn.hook_q": ("attention.attention.query", "output"),
    "attn.hook_k": ("attention.attention.key", "output"),
    "attn.hook_v": ("attention.attention.value", "output"),
    "attn.hook_z": ("attention.output.dense", "input"),
    "attn.hook_out": ("attention", "output"),
    "hook_attn_out": ("layer_scale1", "output"),
    "hook_resid_mid": ("norm2", "input"),
    "ln2.hook_out": ("norm2", "output"),
    "mlp.hook_out": ("mlp", "output"),
    "hook_mlp_out": ("layer_scale2", "output"),
    "hook_resid_post": ("", "output"),
}
# transformers 5.18 flattened Dinov2Attention into q_proj/k_proj/v_proj/o_proj.
FLAT_ATTENTION_HOOKS = {
    "attn.hook_q": ("attention.q_proj", "output"),
    "attn.hook_k": ("attention.k_proj", "output"),
    "attn.hook_v": ("attention.v_proj", "output"),
    "attn.hook_z": ("attention.o_proj", "input"),
}


@pytest.fixture(scope="module", params=MODELS)
def models(request):
    bridge = TransformerBridge.boot_transformers(request.param, device="cpu", dtype=torch.float32)
    reference = AutoModel.from_pretrained(
        request.param, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    return bridge, reference


def _path(layer: int, sub: str) -> str:
    return f"encoder.layer.{layer}" + (f".{sub}" if sub else "")


def _block_hooks(reference) -> dict[str, tuple[str, str]]:
    if hasattr(reference.encoder.layer[0].attention, "q_proj"):
        return {**BLOCK_HOOKS, **FLAT_ATTENTION_HOOKS}
    return BLOCK_HOOKS


@pytest.fixture(scope="module", params=SIZES)
def outputs(request, models):
    bridge, reference = models
    pixel_values = torch.randn(
        2, 3, request.param, request.param, generator=torch.Generator().manual_seed(0)
    )
    expected = {}

    def record(path):
        def hook(module, args, output):
            expected[(path, "input")] = args[0]
            expected[(path, "output")] = output[0] if isinstance(output, tuple) else output

        return hook

    paths = {
        _path(i, sub)
        for i in range(bridge.cfg.n_layers)
        for sub, _ in _block_hooks(reference).values()
    }
    handles = [reference.get_submodule(p).register_forward_hook(record(p)) for p in paths]
    with torch.no_grad():
        reference_out = reference(pixel_values=pixel_values, output_attentions=True)
        out, cache = bridge.run_with_cache(pixel_values)
    for handle in handles:
        handle.remove()
    return out, cache, reference_out, expected


class TestDinov2ForwardEquivalence:
    def test_last_hidden_state_matches_hf(self, outputs):
        out, _, reference_out, _ = outputs
        torch.testing.assert_close(out, reference_out.last_hidden_state, rtol=0, atol=ATOL)

    def test_pooler_output_is_cls_row_of_ln_final(self, outputs):
        _, cache, reference_out, _ = outputs
        torch.testing.assert_close(
            cache["ln_final.hook_out"][:, 0], reference_out.pooler_output, rtol=0, atol=ATOL
        )


class TestDinov2HookShapes:
    def test_block_hooks_match_hf_modules(self, outputs, models):
        _, cache, _, expected = outputs
        bridge, reference = models
        for i in range(bridge.cfg.n_layers):
            for hook, (sub, side) in _block_hooks(reference).items():
                want = expected[(_path(i, sub), side)]
                # q/k/v and z are split per head on the bridge side.
                got = cache[f"blocks.{i}.{hook}"].reshape(want.shape)
                torch.testing.assert_close(got, want, rtol=0, atol=ATOL, msg=f"blocks.{i}.{hook}")


class TestDinov2AttentionPattern:
    def test_hook_pattern_matches_hf_attentions(self, outputs, models):
        _, cache, reference_out, _ = outputs
        bridge, _ = models
        for i in range(bridge.cfg.n_layers):
            torch.testing.assert_close(
                cache[f"blocks.{i}.attn.hook_pattern"],
                reference_out.attentions[i],
                rtol=0,
                atol=ATOL,
            )
