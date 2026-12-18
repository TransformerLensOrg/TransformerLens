"""Jacobian Scopes through real TransformerBridge hooks and independent HF forwards."""

import pytest
import torch

from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.tools.analysis import jacobian_scopes


@pytest.mark.parametrize("architecture", ["llama", "qwen2", "gemma3_text", "gpt2"])
def test_scopes_match_raw_huggingface_embedding_gradients(architecture):
    """Cover the paper's model families, plus a LayerNorm decoder with a tied head."""
    from transformers import AutoConfig, AutoModelForCausalLM

    extra = {} if architecture == "gpt2" else {"num_key_value_heads": 2, "intermediate_size": 32}
    if architecture == "gemma3_text":
        extra.update(head_dim=4, query_pre_attn_scalar=4)
    config = AutoConfig.for_model(
        architecture,
        vocab_size=37,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=architecture != "llama",
        **extra,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        hf = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    final_norm = hf.transformer.ln_f if architecture == "gpt2" else hf.model.norm
    with torch.no_grad():
        final_norm.weight.copy_(torch.linspace(0.5, 1.5, 16))
    if architecture == "llama":
        hf.requires_grad_(False)
    tokens = torch.tensor([[1, 7, 4, 7, 8]])
    target = 8
    x = hf.get_input_embeddings()(tokens).detach().requires_grad_()
    output = hf(inputs_embeds=x, use_cache=False, output_hidden_states=True)
    y = output.hidden_states[-1][0, -2]
    logits = output.logits[0, -2]

    # The Fisher matrix is also the Hessian of the log-partition function.
    hessian = torch.autograd.functional.hessian(lambda h: hf.lm_head(h).logsumexp(0), y)
    values, vectors = torch.linalg.eigh(hessian)
    objectives = [logits[target], y.norm(), y @ vectors[:, -1]]
    expected = [
        torch.autograd.grad(objective, x, retain_graph=True)[0].norm(dim=-1)
        for objective in objectives
    ]

    bridge = build_bridge_from_module(
        hf,
        type(hf).__name__,
        hf_config=config,
        dtype=torch.float32,
        device="cpu",
        model_name=f"tiny-{architecture}-jacobian-scopes",
    )
    result = jacobian_scopes(bridge, tokens, position=-2, target=target)
    for actual, reference in zip((result.semantic, result.temperature, result.fisher), expected):
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
        assert actual[0, -1] == 0
        assert actual[0, 1] > 0
    torch.testing.assert_close(result.fisher_eigenvalue[0], values[-1])
    assert all(p.grad is None for p in bridge.parameters())


def test_gpt2_text_batch_matches_individual_prompts(gpt2_bridge):
    prompts = ["The capital of France is", "I live in"]
    result = jacobian_scopes(gpt2_bridge, prompts, target=" Paris", scopes="semantic")
    for i, prompt in enumerate(prompts):
        tokens = gpt2_bridge.to_tokens(prompt)
        single = jacobian_scopes(gpt2_bridge, tokens, target=" Paris", scopes="semantic")
        end = result.positions[i].item() + 1
        start = end - tokens.shape[1]
        torch.testing.assert_close(result.tokens[i, start:end], tokens[0])
        torch.testing.assert_close(
            result.semantic[i, start:end], single.semantic[0], rtol=2e-4, atol=2e-5
        )
        assert result.semantic[i, :start].count_nonzero() == 0
        assert result.semantic[i, end:].count_nonzero() == 0
