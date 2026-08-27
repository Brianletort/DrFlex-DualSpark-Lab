"""Failing gate for detect-secrets scan results."""

import json
import re
import sys
from pathlib import Path


def _is_public_pin(path: str, finding: object) -> bool:
    """Allow only known pin-shaped values in the committed public profile."""
    if not path.startswith("profiles/") or not isinstance(finding, dict):
        return False
    if finding.get("type") != "Hex High Entropy String":
        return False
    line_number = finding.get("line_number")
    if not isinstance(line_number, int):
        return False
    try:
        line = Path(path).read_text(encoding="utf-8").splitlines()[line_number - 1]
    except (OSError, IndexError):
        return False
    return bool(re.search(r"(revision|digest):\s*[0-9a-f]{40,64}\b", line))


def fail_if_findings(payload: object) -> None:
    """Fail when a detect-secrets result contains any candidate findings."""
    if not isinstance(payload, dict):
        raise SystemExit("Invalid detect-secrets JSON payload")
    results = payload.get("results")
    if not isinstance(results, dict):
        raise SystemExit("Invalid detect-secrets results")
    findings = {
        path: [
            finding
            for finding in secrets
            if not _is_public_pin(path, finding)
        ]
        for path, secrets in results.items()
        if secrets
    }
    findings = {path: secrets for path, secrets in findings.items() if secrets}
    if findings:
        raise SystemExit(f"Potential secrets found in tracked files: {findings}")


def main(path: Path) -> None:
    """Check a detect-secrets JSON result file."""
    fail_if_findings(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
