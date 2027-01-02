from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CHECKS_WORKFLOW = REPOSITORY_ROOT / ".github" / "workflows" / "checks.yml"


def _checks_workflow() -> str:
    return CHECKS_WORKFLOW.read_text(encoding="utf-8")


def _notebook_job(workflow: str) -> str:
    return workflow.split("  notebook-checks:\n", 1)[1].split("\n  build-docs:", 1)[0]


def test_ci_uses_environment_token_without_repeated_hf_login() -> None:
    workflow = _checks_workflow()

    assert "huggingface_hub import login" not in workflow
    assert "login(token=" not in workflow


def test_notebook_checks_wait_for_shared_cache_producers() -> None:
    notebook_job = _notebook_job(_checks_workflow())

    assert "      - compatibility-checks" in notebook_job
    assert "      - coverage-test" in notebook_job
    assert "      - benchmark-checks" in notebook_job
    assert "max-parallel: 2" in notebook_job
    assert "always()" in notebook_job


def test_notebook_checks_restore_the_shared_model_cache() -> None:
    notebook_job = _notebook_job(_checks_workflow())

    assert "key: ${{ runner.os }}-huggingface-models-v6" in notebook_job
    assert "restore-keys:" in notebook_job


def test_gated_llama_demo_is_not_in_the_automatic_notebook_matrix() -> None:
    notebook_job = _notebook_job(_checks_workflow())

    assert '- "LLaMA"' not in notebook_job
    assert "gated meta-llama repo" in notebook_job
