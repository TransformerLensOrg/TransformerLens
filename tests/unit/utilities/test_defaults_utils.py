from types import SimpleNamespace

import pytest

from transformer_lens.utilities import LocallyOverridenDefaults


def _model():
    return SimpleNamespace(
        cfg=SimpleNamespace(default_prepend_bos=True),
        tokenizer=SimpleNamespace(padding_side="right"),
    )


def test_overrides_apply_and_restore():
    model = _model()
    with LocallyOverridenDefaults(model, prepend_bos=False, padding_side="left"):
        assert model.cfg.default_prepend_bos is False
        assert model.tokenizer.padding_side == "left"
    assert model.cfg.default_prepend_bos is True
    assert model.tokenizer.padding_side == "right"


def test_invalid_override_leaves_defaults_untouched():
    # __exit__ never runs when __enter__ raises, so an earlier valid override must not leak.
    model = _model()
    with pytest.raises(AssertionError, match="padding_side"):
        with LocallyOverridenDefaults(model, prepend_bos=False, padding_side="middle"):
            pass
    assert model.cfg.default_prepend_bos is True
    assert model.tokenizer.padding_side == "right"
