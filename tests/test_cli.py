import subprocess
from pathlib import Path

from typer.testing import CliRunner

from drflex_lab.cli import app


def test_validate_and_render_commands(tmp_path: Path) -> None:
    profile = Path(__file__).parents[1] / "profiles" / "ds4-flash-0731.yaml"
    result = CliRunner().invoke(app, ["profile", "validate", str(profile)])
    assert result.exit_code == 0
    assert "valid" in result.stdout.lower()

    rendered = CliRunner().invoke(app, ["profile", "render", str(profile)])
    assert rendered.exit_code == 0
    assert "rank-0" in rendered.stdout
    syntax = subprocess.run(
        ["bash", "-n"], input=rendered.stdout, text=True, capture_output=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr
