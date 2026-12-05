"""The TYPE_CHECKING boot stubs must mirror the signatures of the functions attached at import."""
import ast
import inspect
from pathlib import Path
from typing import Callable

import pytest

import transformer_lens.model_bridge.sources.native  # noqa: F401
import transformer_lens.model_bridge.sources.tl_legacy  # noqa: F401
import transformer_lens.model_bridge.sources.transformers  # noqa: F401  (attaches boot_transformers etc.)
import transformer_lens.model_bridge.transformer_bridge as bridge_mod
from transformer_lens.model_bridge import TransformerBridge

ATTACHED = (
    "boot_transformers",
    "boot_native",
    "boot_tl_legacy",
    "list_supported_models",
    "check_model_support",
)

_Param = tuple[str, "inspect._ParameterKind", object]


def _stubs() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(Path(bridge_mod.__file__).read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TransformerBridge"
    )
    stubs: dict[str, ast.FunctionDef] = {}
    for node in cls.body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            stubs.update({fn.name: fn for fn in node.body if isinstance(fn, ast.FunctionDef)})
    return stubs


def _stub_params(fn: ast.FunctionDef) -> list[_Param]:
    a = fn.args
    empty = inspect.Parameter.empty

    def value(node: ast.expr | None) -> object:
        return empty if node is None else eval(ast.unparse(node), vars(bridge_mod))

    positional = [*a.posonlyargs, *a.args]
    pos_defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    out: list[_Param] = []
    for i, (arg, default) in enumerate(zip(positional, pos_defaults)):
        kind = (
            inspect.Parameter.POSITIONAL_ONLY
            if i < len(a.posonlyargs)
            else inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        out.append((arg.arg, kind, value(default)))
    if a.vararg:
        out.append((a.vararg.arg, inspect.Parameter.VAR_POSITIONAL, empty))
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        out.append((arg.arg, inspect.Parameter.KEYWORD_ONLY, value(default)))
    if a.kwarg:
        out.append((a.kwarg.arg, inspect.Parameter.VAR_KEYWORD, empty))
    return out


def _runtime_params(fn: Callable) -> list[_Param]:
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


@pytest.mark.parametrize("name", ATTACHED)
def test_stub_signature_matches_attached_function(name):
    stubs = _stubs()
    assert name in stubs, f"TransformerBridge has no TYPE_CHECKING stub for {name}"
    assert _stub_params(stubs[name]) == _runtime_params(getattr(TransformerBridge, name))
