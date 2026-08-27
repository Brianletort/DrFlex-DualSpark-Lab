import json
from pathlib import Path

import pytest

from drflex_lab.security_gate import check_scan, fail_if_findings

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"
BASELINE = Path(__file__).parents[1] / ".secrets.baseline"


def test_ci_secret_gate_fails_on_detected_results() -> None:
    workflow = WORKFLOW.read_text()
    assert "git ls-files -z" in workflow
    assert "xargs -0 uv run detect-secrets scan --force-use-all-plugins" in workflow
    assert "python -m drflex_lab.security_gate /tmp/secrets.json .secrets.baseline" in workflow
    assert "scan --baseline" not in workflow
    assert ">" in workflow
    assert ".secrets.baseline" in workflow
    assert "':!tests/**'" not in workflow
    assert "':!.env.example'" not in workflow
    assert "--exclude" not in workflow


def test_secret_gate_fails_for_scan_result_without_secret_literal() -> None:
    with pytest.raises(SystemExit, match="Potential secrets"):
        fail_if_findings({"results": {"sample.txt": [{"type": "SyntheticPattern"}]}})


def test_secret_gate_allows_only_exact_public_profile_pins() -> None:
    baseline = json.loads(BASELINE.read_text())
    assert "profiles/ds4-flash-0731.yaml" in baseline["results"]
    with pytest.raises(SystemExit, match="Potential secrets"):
        fail_if_findings(
            {
                "results": {
                    "profiles/ds4-flash-0731.yaml": [
                        {
                            "type": "Hex High Entropy String",
                            "line_number": 6,
                            "hashed_secret": "f" * 40,
                        }
                    ]
                }
            }
        )


def test_secret_gate_requires_nonempty_scan_and_audited_false_finding(tmp_path: Path) -> None:
    current = tmp_path / "current.json"
    baseline = tmp_path / "baseline.json"
    finding = {
        "type": "Hex High Entropy String",
        "hashed_secret": "known",
        "line_number": 1,
    }
    baseline.write_text(json.dumps({"results": {"x": [{**finding, "is_secret": False}]}}))
    current.write_text(json.dumps({"results": {"x": [finding]}}))
    check_scan(current, baseline)

    current.write_text("")
    with pytest.raises(SystemExit, match="empty"):
        check_scan(current, baseline)

    current.write_text(json.dumps({"results": {"x": [{**finding, "hashed_secret": "new"}]}}))
    with pytest.raises(SystemExit, match="Unaudited"):
        check_scan(current, baseline)


def test_ci_license_gate_uses_locked_environment_and_explicit_policy() -> None:
    workflow = WORKFLOW.read_text()
    assert "uv sync --locked --all-groups" in workflow
    assert "uv run pip-licenses --from=mixed" in workflow
    assert "--allow-only=" in workflow
    assert "MIT" in workflow
    assert "Apache-2.0" in workflow
