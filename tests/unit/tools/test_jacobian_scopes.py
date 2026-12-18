"""Compare token-level Jacobian Scopes with the defining full Jacobians."""

import pytest
import torch
from torch import nn

from tests.unit.tools.conftest import D_MODEL, D_VOCAB, _ToyBridge
from transformer_lens.hook_points import HookPoint
from transformer_lens.tools.analysis import jacobian_scopes
from transformer_lens.tools.analysis.jacobian_scopes import _principal_fisher


class _ScopeBridge(_ToyBridge):
    """A causal network with position mixing and a non-isotropic final norm."""

    def __init__(self, dtype=torch.float64):
        super().__init__(dtype=dtype, causal_final_block=True)
        self.embed.hook_out = HookPoint()
        self.embed.hook_out.name = "embed.hook_out"
        self.ln_final = nn.LayerNorm(D_MODEL, dtype=dtype)
        self.ln_final.hook_out = HookPoint()
        self.ln_final.hook_out.name = "ln_final.hook_out"
        with torch.no_grad():
            self.ln_final.weight.copy_(torch.linspace(0.4, 1.8, D_MODEL))
        self.adapter.output_logits_scale = lambda: 1.0
        self.calls = 0
        self.eval()

    @property
    def hook_dict(self):
        return {
            **super().hook_dict,
            "embed.hook_out": self.embed.hook_out,
            "ln_final.hook_out": self.ln_final.hook_out,
        }

    def hidden(self, x, attention_mask=None):
        if attention_mask is not None:
            x = x * attention_mask.unsqueeze(-1)
        for block in self.blocks:
            x = block(x).tanh()
        return self.ln_final(x)

    def forward(self, tokens, attention_mask=None, use_cache=False):
        self.calls += 1
        x = self.embed.hook_out(self.embed(tokens))
        y = self.ln_final.hook_out(self.hidden(x, attention_mask))
        return self.adapter.apply_output_logits_transform(
            self.unembed(y) * self.adapter.output_logits_scale()
        )


@pytest.mark.parametrize("scale", [1.0, 0.125])
def test_three_scopes_match_explicit_jacobian_and_full_vocabulary_fisher(scale):
    model = _ScopeBridge()
    model.adapter.output_logits_scale = lambda: scale
    tokens = torch.tensor([[4, 1, 4, 3, 2], [0, 3, 2, 1, 0]])
    targets = torch.tensor([5, 7])
    result = jacobian_scopes(model, tokens, position=-2, target=targets, fisher_chunk_size=3)
    assert model.calls == 1
    assert result.positions.tolist() == [3, 3]
    assert torch.equal(result.target_ids, targets)
    for scores in (result.semantic, result.temperature, result.fisher):
        assert scores.shape == tokens.shape
        assert not scores.requires_grad
        assert scores.dtype == torch.float64
        assert torch.equal(scores[:, 4], torch.zeros_like(scores[:, 4]))
    for i, row in enumerate(tokens):
        x = model.embed(row).detach()

        def prediction(embeddings):
            return model.hidden(embeddings.unsqueeze(0))[0, 3]

        jacobian = torch.autograd.functional.jacobian(prediction, x)
        y = prediction(x)
        w = model.unembed.weight.detach() * scale
        p = (w @ y).softmax(dim=0)
        fisher = w.T @ (torch.diag(p) - torch.outer(p, p)) @ w
        eigenvalues, eigenvectors = torch.linalg.eigh(fisher)
        for direction, scores in (
            (w[targets[i]], result.semantic),
            (y / y.norm(), result.temperature),
            (eigenvectors[:, -1], result.fisher),
        ):
            expected = torch.einsum("d,dte->te", direction, jacobian).norm(dim=-1)
            torch.testing.assert_close(scores[i], expected, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(result.fisher_eigenvalue[i], eigenvalues[-1])
        # Eq. 6 gives the norm, distinct from the rank-one term in Eq. 8.
        assert not torch.allclose(result.fisher[i], eigenvalues[-1] * result.fisher[i].square())


def test_fisher_retains_small_tail_when_the_winning_probability_rounds_to_one():
    logits = torch.tensor([0.0, -40.0])
    weights = torch.tensor([[1.0, 2.0], [4.0, -2.0]])
    direction, value = _principal_fisher(logits, weights, chunk_size=1)
    # A two-point distribution has exactly one direction of variation.
    delta = weights[1] - weights[0]
    torch.testing.assert_close((direction @ delta).abs(), delta.norm())
    torch.testing.assert_close(
        value, logits.softmax(0).prod() * delta.square().sum(), atol=0, rtol=1e-6
    )


def test_fisher_preserves_probability_mass_over_a_large_vocabulary():
    logits = torch.full((32768,), -15.0)
    logits[:2] = 0
    weights = torch.zeros(len(logits), 2)
    weights[0, 0], weights[1, 0] = 1, -1
    # Opposite, equally likely rows give zero mean and variance p[0] + p[1].
    expected = logits.double().softmax(0)[:2].sum().float()
    _, value = _principal_fisher(logits, weights, chunk_size=4096)
    torch.testing.assert_close(value, expected, atol=0, rtol=3e-6)


def test_fisher_rejects_tied_principal_directions():
    weights = torch.cat((torch.eye(2), -torch.eye(2)))
    with pytest.raises(ValueError, match="unique"):
        _principal_fisher(torch.zeros(4), weights, chunk_size=2)


def test_fisher_rejects_nonfinite_weights_before_eigendecomposition():
    weights = torch.tensor([[1.0, float("inf")], [2.0, 3.0]])
    with pytest.raises(ValueError, match="finite"):
        _principal_fisher(torch.zeros(2), weights, chunk_size=1)


def test_reduced_precision_uses_float32_for_norms_and_fisher():
    model = _ScopeBridge(dtype=torch.bfloat16)
    result = jacobian_scopes(model, torch.tensor([2, 3, 5]))
    for score in (result.semantic, result.fisher, result.temperature, result.fisher_eigenvalue):
        assert score.dtype == torch.float32
        assert score.isfinite().all()


def test_single_scope_and_implicit_target():
    model = _ScopeBridge()
    prompt = "example"
    tokens = model.to_tokens(prompt)
    expected = model(tokens)[0, -1].argmax()
    result = jacobian_scopes(model, prompt, scopes="semantic")
    assert torch.equal(result.tokens, tokens)
    assert result.target_ids.tolist() == [expected.item()]
    assert result.temperature is result.fisher is result.fisher_eigenvalue is None
    explicit = jacobian_scopes(model, tokens[0], scopes=["semantic"], target=expected.item())
    torch.testing.assert_close(result.semantic, explicit.semantic)


def test_masked_positions_and_batch_agree_with_unpadded_prompts():
    model = _ScopeBridge()
    tokens = torch.tensor([[0, 1, 2, 3], [1, 2, 0, 0]])
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    result = jacobian_scopes(model, tokens, target="word", attention_mask=mask)
    assert result.positions.tolist() == [3, 1]
    assert result.target_ids.tolist() == [model.to_single_token("word")] * 2
    for i in range(2):
        single = jacobian_scopes(model, tokens[i, mask[i]], target="word")
        for scope in ("semantic", "temperature", "fisher"):
            scores = getattr(result, scope)[i]
            assert scores[~mask[i]].count_nonzero() == 0
            torch.testing.assert_close(scores[mask[i]], getattr(single, scope)[0])


def test_position_counts_unmasked_tokens_and_singleton_axes_are_preserved():
    model = _ScopeBridge()
    result = jacobian_scopes(
        model,
        torch.tensor([1, 3, 2, 4]),
        position=0,
        attention_mask=torch.tensor([0, 1, 0, 1]),
        scopes=("temperature", "fisher"),
    )
    first = jacobian_scopes(model, torch.tensor([3]))
    assert result.positions.tolist() == [1]
    assert result.semantic is result.target_ids is None
    for scope in ("temperature", "fisher"):
        single = getattr(first, scope)
        assert single.shape == (1, 1)
        torch.testing.assert_close(getattr(result, scope)[:, 1:2], single)
        assert getattr(result, scope)[:, [0, 2, 3]].count_nonzero() == 0


def test_frozen_parameters_existing_grads_and_caller_hooks_are_preserved():
    model = _ScopeBridge()
    model.requires_grad_(False)
    model.unembed.weight.grad = torch.ones_like(model.unembed.weight)
    seen = []

    def observe(x, hook):
        seen.append(hook.name)

    with torch.no_grad(), model.hooks(fwd_hooks=[("embed.hook_out", observe)]):
        result = jacobian_scopes(model, torch.tensor([1, 1, 2]))
        assert not torch.is_grad_enabled()
        assert len(model.embed.hook_out.fwd_hooks) == 1
        assert not model.ln_final.hook_out.fwd_hooks
        assert seen == ["embed.hook_out"]
    assert result.semantic.sum() > 0
    assert all(not param.requires_grad for param in model.parameters())
    assert model.embed.weight.grad is None
    assert torch.all(model.unembed.weight.grad == 1)


def test_forward_failure_removes_only_scopes_hooks():
    model = _ScopeBridge()

    def fail(x, hook):
        raise RuntimeError("interrupted forward")

    with model.hooks(fwd_hooks=[("blocks.1.hook_out", fail)]):
        with pytest.raises(RuntimeError, match="interrupted forward"):
            jacobian_scopes(model, torch.tensor([0, 1, 2]))
        assert not model.embed.hook_out.fwd_hooks
        assert not model.ln_final.hook_out.fwd_hooks
        assert len(model.blocks[1].hook_out.fwd_hooks) == 1


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda x, hook: x.detach(), "differentiable"),
        (lambda x, hook: x[:, -1], "shape"),
    ],
)
def test_refuses_final_norm_hooks_that_break_the_gradient_path(edit, message):
    model = _ScopeBridge()
    with model.hooks(fwd_hooks=[("ln_final.hook_out", edit)]):
        with pytest.raises(ValueError, match=message):
            jacobian_scopes(model, torch.tensor([1, 2, 3]))


def test_refuses_disconnected_embeddings_even_when_final_norm_has_parameters():
    model = _ScopeBridge()
    with model.hooks(fwd_hooks=[("blocks.1.hook_out", lambda x, hook: x.detach())]):
        with pytest.raises(ValueError, match="disconnected"):
            jacobian_scopes(model, torch.tensor([1, 2, 3]), scopes="temperature")


@pytest.mark.parametrize(
    "path, message",
    [
        ("shared_embedding", "only once"),
        ("bypass_norm", "ln_final.hook_out"),
        ("last_logit_only", "per input token"),
    ],
)
def test_refuses_ambiguous_prediction_alignment(path, message):
    class OtherReadout(_ScopeBridge):
        def forward(self, tokens, **kwargs):
            if path == "shared_embedding":
                self.embed.hook_out(self.embed(tokens))
            if path == "bypass_norm":
                return self.unembed(self.embed.hook_out(self.embed(tokens)))
            return super().forward(tokens, **kwargs)[:, -1:]

    with pytest.raises(ValueError, match=message):
        jacobian_scopes(OtherReadout(), torch.tensor([1, 2, 3]))


@pytest.mark.parametrize("scope", ["semantic", "fisher"])
def test_nonfinite_logits_cannot_silently_select_a_target_or_direction(scope):
    model = _ScopeBridge()
    model.adapter.apply_output_logits_transform = lambda logits: logits + torch.nan
    with pytest.raises(ValueError, match="finite logits"):
        jacobian_scopes(model, torch.tensor([1, 2, 3]), scopes=scope)


def test_nonfinite_gradients_fail_loudly():
    model = _ScopeBridge()

    def poison_backward(x, hook):
        x.register_hook(lambda grad: grad * torch.nan)

    with model.hooks(fwd_hooks=[("blocks.1.hook_out", poison_backward)]):
        with pytest.raises(ValueError, match="Non-finite semantic"):
            jacobian_scopes(model, torch.tensor([1, 2, 3]), scopes="semantic")


def test_requires_eval_and_autograd():
    model = _ScopeBridge()
    tokens = torch.tensor([1, 2])
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        jacobian_scopes(model, tokens)
    model.blocks[1].train()
    with pytest.raises(ValueError, match="evaluation mode"):
        jacobian_scopes(model, tokens)
    assert model.calls == 0
    assert model.blocks[1].training


def test_nonlinear_readout_does_not_change_the_temperature_objective():
    model = _ScopeBridge()
    tokens = torch.tensor([1, 2])
    baseline = jacobian_scopes(model, tokens, scopes="temperature")
    model.cfg.output_logits_soft_cap = 2.0
    for scope in ("semantic", "fisher"):
        with pytest.raises(ValueError, match="soft cap"):
            jacobian_scopes(model, tokens, scopes=scope)
    result = jacobian_scopes(model, tokens, scopes="temperature")
    torch.testing.assert_close(result.temperature, baseline.temperature)
    assert result.target_ids is result.semantic is result.fisher is None


@pytest.mark.parametrize("flag", ["compatibility_mode", "_weights_processed"])
def test_rejects_changed_weight_basis(flag):
    model = _ScopeBridge()
    setattr(model, flag, True)
    with pytest.raises(ValueError, match="freshly booted"):
        jacobian_scopes(model, torch.tensor([1, 2]))
    assert model.calls == 0


@pytest.mark.parametrize(
    "tokens",
    [
        torch.tensor([]),
        torch.tensor([1.5]),
        torch.tensor([-1]),
        torch.tensor([D_VOCAB]),
        torch.tensor([[[1]]]),
    ],
)
def test_invalid_input_ids_fail_before_forward(tokens):
    model = _ScopeBridge()
    with pytest.raises(ValueError, match="input"):
        jacobian_scopes(model, tokens)
    assert model.calls == 0


def test_text_requires_a_prompt_and_uses_its_own_mask():
    model = _ScopeBridge()
    with pytest.raises(ValueError, match="prompt"):
        jacobian_scopes(model, [])
    with pytest.raises(ValueError, match="attention_mask"):
        jacobian_scopes(model, "test", attention_mask=torch.ones(1, 1))
    assert model.calls == 0


@pytest.mark.parametrize(
    "options, message",
    [
        ({"scopes": []}, "scopes"),
        ({"scopes": "entropy"}, "scopes"),
        ({"scopes": ["fisher", "fisher"]}, "scopes"),
        ({"target": 1, "scopes": "temperature"}, "target"),
        ({"target": -1}, "range"),
        ({"target": D_VOCAB}, "range"),
        ({"target": torch.tensor([1, 2])}, "target"),
        ({"position": 3}, "position"),
        ({"position": -4}, "position"),
        ({"position": True}, "position"),
        ({"attention_mask": torch.tensor([[0, 0, 0]])}, "position"),
        ({"attention_mask": torch.tensor([[1, 1]])}, "attention_mask"),
        ({"attention_mask": torch.tensor([[1, 1, 2]])}, "attention_mask"),
        ({"fisher_chunk_size": 0}, "fisher_chunk_size"),
    ],
)
def test_invalid_requests_fail_before_forward(options, message):
    model = _ScopeBridge()
    with pytest.raises(ValueError, match=message):
        jacobian_scopes(model, torch.tensor([[1, 2, 3]]), **options)
    assert model.calls == 0


def test_undefined_directions_fail_without_leaking_hooks():
    model = _ScopeBridge()
    tokens = torch.tensor([[1, 2, 3]])
    model.adapter.output_logits_scale = lambda: 0.0
    with pytest.raises(ValueError, match="zero logit scale"):
        jacobian_scopes(model, tokens, scopes="fisher")
    model.adapter.output_logits_scale = lambda: 1.0
    with torch.no_grad():
        model.unembed.weight.fill_(0.7)
    with pytest.raises(ValueError, match="Fisher"):
        jacobian_scopes(model, tokens, scopes="fisher")
    with torch.no_grad():
        model.ln_final.weight.zero_()
    with pytest.raises(ValueError, match="zero"):
        jacobian_scopes(model, tokens, scopes="temperature")
    assert not model.embed.hook_out.fwd_hooks
    assert not model.ln_final.hook_out.fwd_hooks
