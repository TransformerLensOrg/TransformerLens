"""The shared phase helper matches the phase logic each verify_models call site needs."""

import pytest

from transformer_lens.tools.model_registry.verify_models import (
    _default_phases_for_architecture,
    _effective_and_runnable_phases,
    _phases_to_run,
)

ARCHS = [
    "GPT2LMHeadModel",
    "VaultGemmaForCausalLM",  # applicable_phases [1, 2, 4]
    "BD3LM",  # applicable_phases [1, 2, 3]
    "WhisperForConditionalGeneration",  # applicable_phases [1]
    "RWKV7ForCausalLM",  # applicable_phases []
]
EXPLICIT = [None, [1], [1, 2, 3, 4], [3, 4], [2, 7, 8]]


@pytest.mark.parametrize("arch", ARCHS)
@pytest.mark.parametrize("phases", EXPLICIT)
def test_matches_inline_logic(arch, phases):
    expected_eff = phases if phases is not None else _default_phases_for_architecture(arch)
    expected_run = _phases_to_run(arch, expected_eff)
    assert _effective_and_runnable_phases(arch, phases) == (expected_eff, expected_run)


def test_restricted_architecture_prunes_unsupported_phase():
    assert _effective_and_runnable_phases("VaultGemmaForCausalLM", [1, 2, 3, 4])[1] == [1, 2, 4]


def test_explicit_phases_win_over_architecture_default():
    assert _effective_and_runnable_phases("GPT2LMHeadModel", [2])[0] == [2]


def test_default_uses_architecture_default_and_is_not_none():
    eff, run = _effective_and_runnable_phases("GPT2LMHeadModel", None)
    assert eff == _default_phases_for_architecture("GPT2LMHeadModel") and run
