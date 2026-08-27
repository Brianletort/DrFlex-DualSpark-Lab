"""Failing gate for detect-secrets scan results."""

import json
import sys
from pathlib import Path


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
    main(Path(sys.argv[1]))
