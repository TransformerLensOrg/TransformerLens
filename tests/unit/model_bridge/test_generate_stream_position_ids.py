"""generate_stream() honours explicit prompt positions exactly as generate() does."""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 2, 3], [4, 5, 6]])
POSITIONS = torch.tensor([[0, 5, 6], [3, 4, 11]])
MASKS = {
    "none": None,
    "left": torch.tensor([[0, 1, 1], [1, 1, 1]]),
    "right": torch.tensor([[1, 1, 0], [1, 1, 1]]),
}
SETTINGS = dict(max_new_tokens=4, do_sample=False, stop_at_eos=False, verbose=False)


def _build(name):
    # A wide init lets these positions move the greedy choice in every case below.
    if name == "gpt2":
        config = GPT2Config(
            vocab_size=32, n_positions=32, n_embd=16, n_layer=2, n_head=2, initializer_range=0.5
        )
        model_class = GPT2LMHeadModel
    else:
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            initializer_range=0.5,
        )
        model_class = LlamaForCausalLM
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(1)
        model = model_class(config).eval()
    return build_bridge_from_module(
        model, model_class.__name__, hf_config=config, dtype=torch.float32, device="cpu"
    ).eval()


@pytest.fixture(scope="module", params=["gpt2", "llama"])
def bridge(request):
    return _build(request.param)


def _stream(bridge, tokens, **kwargs):
    chunks = list(bridge.generate_stream(tokens, max_tokens_per_yield=2, **SETTINGS, **kwargs))
    return torch.cat(chunks, dim=-1)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("mask_kind", list(MASKS))
def test_stream_matches_generate_with_explicit_positions(bridge, cached, mask_kind):
    kwargs = dict(attention_mask=MASKS[mask_kind], use_past_kv_cache=cached)
    expected = bridge.generate(TOKENS, position_ids=POSITIONS, **SETTINGS, **kwargs)
    streamed = _stream(bridge, TOKENS, position_ids=POSITIONS, **kwargs)
    assert torch.equal(streamed, expected)
    assert not torch.equal(streamed, _stream(bridge, TOKENS, **kwargs))


def _errors(bridge, monkeypatch, tokens, positions):
    def fail(*args, **kwargs):
        pytest.fail("invalid positions must be rejected before forward")

    monkeypatch.setattr(bridge, "forward", fail)
    with pytest.raises(Exception) as from_generate:
        bridge.generate(tokens, position_ids=positions, verbose=False)
    with pytest.raises(Exception) as from_stream:
        next(bridge.generate_stream(tokens, position_ids=positions, verbose=False))
    return from_generate.value, from_stream.value


@pytest.mark.parametrize(
    "positions",
    [
        torch.tensor([7, 8, 9]),
        torch.ones(1, 1, 3, dtype=torch.long),
        torch.ones(2, 3, dtype=torch.long),
        torch.tensor([[7, 8]]),
        torch.tensor([[7.0, 8.0, 9.0]]),
        torch.tensor([[True, False, True]]),
    ],
)
def test_invalid_positions_raise_as_generate_does(positions, monkeypatch):
    bridge = _build("gpt2")
    from_generate, from_stream = _errors(bridge, monkeypatch, torch.tensor([[1, 2, 3]]), positions)
    assert isinstance(from_generate, ValueError)
    assert type(from_stream) is type(from_generate)
    assert str(from_stream) == str(from_generate)


@pytest.mark.parametrize("kind", ["encoder_decoder", "stateful", "embeds"])
def test_unsupported_inputs_raise_as_generate_does(kind, monkeypatch):
    bridge = _build("gpt2")
    tokens = torch.tensor([[1, 2, 3]])
    if kind == "encoder_decoder":
        monkeypatch.setattr(bridge.original_model.config, "is_encoder_decoder", True)
    elif kind == "stateful":
        monkeypatch.setattr(bridge.cfg, "is_stateful", True)
    else:
        tokens = torch.zeros(1, 3, 16)
    from_generate, from_stream = _errors(bridge, monkeypatch, tokens, torch.tensor([[7, 8, 9]]))
    assert isinstance(from_generate, NotImplementedError)
    assert type(from_stream) is type(from_generate)
    assert str(from_stream) == str(from_generate).replace(" generate()", " generate_stream()", 1)
