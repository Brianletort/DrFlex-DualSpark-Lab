"""Command-line interface for side-effect-free profile operations."""

from pathlib import Path

import typer

from .profiles import ProfileError, validate_profile
from .render import render_profile

app = typer.Typer(no_args_is_help=True)
profile_app = typer.Typer(no_args_is_help=True)
app.add_typer(profile_app, name="profile")


@profile_app.command("validate")
def validate(path: Path) -> None:
    """Validate a YAML profile."""
    try:
        profile = validate_profile(path)
    except ProfileError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"valid: {profile.model.name} ({profile.status})")


@profile_app.command("render")
def render(path: Path) -> None:
    """Render deterministic rank commands without executing them."""
    try:
        profile = validate_profile(path)
    except ProfileError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(render_profile(profile), nl=False)


def main() -> None:
    """Run labctl."""
    app()
