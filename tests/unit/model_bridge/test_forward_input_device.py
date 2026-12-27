"""forward() moves CPU token ids and attention masks onto the model's device, as HookedTransformer did.

HookedTransformer.input_to_embed moved token input and the attention mask to the first block's device, so
`model(tokens)` worked with tokens left on the CPU. TransformerBridge.forward passed them through unchanged, so a
model on CUDA raised "Expected all tensors to be on the same device". generate() already moves its input (#1508);
this covers forward() and the run_with_cache / run_with_hooks calls that go through it.
"""

import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")


def _native_model(device: str) -> TransformerBridge:
    cfg = TransformerBridgeConfig(
        n_layers=1,
        d_model=16,
        d_head=4,
        n_heads=4,
        n_ctx=32,
        d_vocab=20,
        attn_only=True,
        device=device,
    )
    return TransformerBridge.boot_native(cfg, device=device)


@needs_cuda
def test_forward_cpu_tokens_cuda_native_model():
    model = _native_model("cuda")
    tokens = torch.randint(0, 20, (2, 6))  # deliberately left on the CPU

    logits = model(tokens)

    assert logits.device.type == "cuda"
    torch.testing.assert_close(logits, model(tokens.cuda()))


@needs_cuda
def test_forward_cpu_1d_tokens_and_loss():
    model = _native_model("cuda")
    tokens = torch.randint(0, 20, (6,))

    loss = model(tokens, return_type="loss")

    torch.testing.assert_close(loss, model(tokens.cuda(), return_type="loss"))


@needs_cuda
def test_forward_cpu_attention_mask():
    model = _native_model("cuda")
    tokens = torch.randint(0, 20, (2, 6))
    attention_mask = torch.ones(2, 6, dtype=torch.long)
    attention_mask[1, :2] = 0  # row 1 is left-padded

    logits = model(tokens, attention_mask=attention_mask)

    torch.testing.assert_close(logits, model(tokens.cuda(), attention_mask=attention_mask.cuda()))


@needs_cuda
def test_run_with_cache_and_run_with_hooks_cpu_tokens():
    model = _native_model("cuda")
    tokens = torch.randint(0, 20, (2, 6))

    logits, cache = model.run_with_cache(tokens)

    assert logits.device.type == "cuda"
    assert len(cache) > 0 and all(value.device.type == "cuda" for value in cache.values())

    hook_name = next(iter(cache.keys()))
    seen = []
    model.run_with_hooks(
        tokens, fwd_hooks=[(hook_name, lambda value, hook: seen.append(value.device.type))]
    )
    assert seen == ["cuda"]


@needs_cuda
def test_forward_cpu_tokens_cuda_hf_model():
    model = TransformerBridge.boot_transformers("gpt2", device="cuda")
    tokens = model.to_tokens("Hello world", move_to_device=False)
    assert tokens.device.type == "cpu"

    torch.testing.assert_close(model(tokens), model(tokens.cuda()))


def test_forward_cpu_tokens_cpu_model():
    model = _native_model("cpu")
    tokens = torch.randint(0, 20, (2, 6))

    assert model(tokens).device.type == "cpu"
