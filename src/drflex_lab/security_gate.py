"""Failing gate for detect-secrets scan results."""

import json
import sys
from pathlib import Path


def _load_scan(path: Path) -> dict[str, object]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise SystemExit(f"Invalid empty detect-secrets scan: {path}")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid detect-secrets JSON: {path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), dict):
        raise SystemExit(f"Invalid detect-secrets results: {path}")
    return payload


def _fingerprint(path: str, finding: object) -> tuple[object, ...]:
    if not isinstance(finding, dict):
        raise SystemExit("Invalid detect-secrets finding")
    return (
        path,
        finding.get("type"),
        finding.get("hashed_secret"),
        finding.get("line_number"),
    )


def check_scan(current_path: Path, baseline_path: Path) -> None:
    """Require every current candidate to be audited false in the baseline."""
    current = _load_scan(current_path)
    baseline = _load_scan(baseline_path)
    baseline_results = baseline["results"]
    assert isinstance(baseline_results, dict)
    audited: set[tuple[object, ...]] = set()
    for path, findings in baseline_results.items():
        if not isinstance(findings, list):
            raise SystemExit("Invalid detect-secrets baseline findings")
        for finding in findings:
            if not isinstance(finding, dict) or finding.get("is_secret") is not False:
                raise SystemExit(f"Unaudited baseline entry: {path}")
            audited.add(_fingerprint(path, finding))
    current_results = current["results"]
    assert isinstance(current_results, dict)
    new = [
        (path, finding)
        for path, findings in current_results.items()
        if isinstance(findings, list)
        for finding in findings
        if _fingerprint(path, finding) not in audited
    ]
    if new:
        raise SystemExit(f"Unaudited detect-secrets findings: {new}")


def fail_if_findings(payload: object) -> None:
    """Fail when a detect-secrets result contains any candidate findings."""
    if not isinstance(payload, dict):
        raise SystemExit("Invalid detect-secrets JSON payload")
    results = payload.get("results")
    if not isinstance(results, dict):
        raise SystemExit("Invalid detect-secrets results")
    findings = {path: secrets for path, secrets in results.items() if secrets}
    if findings:
        raise SystemExit(f"Potential secrets found in tracked files: {findings}")


def main(path: Path) -> None:
    """Check a detect-secrets JSON result file."""
    content = path.read_text(encoding="utf-8").strip()
    if content:
        fail_if_findings(json.loads(content))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: security_gate CURRENT_SCAN BASELINE")
    check_scan(Path(sys.argv[1]), Path(sys.argv[2]))
