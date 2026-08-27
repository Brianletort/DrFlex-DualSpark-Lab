from pathlib import Path

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def test_ci_secret_gate_fails_on_detected_results() -> None:
    workflow = WORKFLOW.read_text()
    assert "git ls-files -z" in workflow
    assert "if findings:" in workflow
    assert "tests/**" in workflow


def test_ci_license_gate_uses_locked_environment_and_explicit_policy() -> None:
    workflow = WORKFLOW.read_text()
    assert "uv sync --locked --all-groups" in workflow
    assert "uv run pip-licenses --from=mixed" in workflow
    assert "--allow-only=" in workflow
    assert "MIT" in workflow
    assert "Apache-2.0" in workflow
