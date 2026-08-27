from pathlib import Path

import pytest

from drflex_lab.security_gate import fail_if_findings

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def test_ci_secret_gate_fails_on_detected_results() -> None:
    workflow = WORKFLOW.read_text()
    assert "git ls-files -z" in workflow
    assert "uv run python -m drflex_lab.security_gate" in workflow
    assert "':!tests/**'" not in workflow
    assert "':!.env.example'" not in workflow
    assert "--exclude" not in workflow


def test_secret_gate_fails_for_scan_result_without_secret_literal() -> None:
    with pytest.raises(SystemExit, match="Potential secrets"):
        fail_if_findings({"results": {"sample.txt": [{"type": "SyntheticPattern"}]}})


def test_ci_license_gate_uses_locked_environment_and_explicit_policy() -> None:
    workflow = WORKFLOW.read_text()
    assert "uv sync --locked --all-groups" in workflow
    assert "uv run pip-licenses --from=mixed" in workflow
    assert "--allow-only=" in workflow
    assert "MIT" in workflow
    assert "Apache-2.0" in workflow
