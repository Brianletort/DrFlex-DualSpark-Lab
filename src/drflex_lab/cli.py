"""Command-line interface for side-effect-free profile operations."""

import json
import os
from pathlib import Path
from typing import Annotated

import typer

from .inventory import Inventory, InventoryError, NodeRef, load_inventory
from .lifecycle import LifecycleError, Orchestrator, ordered_plan
from .profiles import Profile, ProfileError, validate_profile
from .render import render_profile
from .state import StateError, StateStore

app = typer.Typer(no_args_is_help=True)
profile_app = typer.Typer(no_args_is_help=True)
app.add_typer(profile_app, name="profile")

InventoryOption = Annotated[Path, typer.Option("--inventory", exists=True, dir_okay=False)]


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


def _inputs(profile_path: Path, inventory_path: Path) -> tuple[Profile, Inventory]:
    try:
        profile = validate_profile(profile_path)
        inventory = load_inventory(inventory_path, os.environ)
        return profile, inventory
    except (ProfileError, InventoryError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc


def _failure(exc: Exception) -> None:
    typer.echo(str(exc), err=True)
    raise typer.Exit(code=1) from exc


def _dry_run(action: str, profile_path: Path | None = None) -> None:
    typer.echo(f"DRY-RUN {action}: no processes, network, locks, state, or artifacts")
    typer.echo("safety gates and exact ordered plan:")
    phases: tuple[str, ...]
    if action == "rollback":
        phases = (
            "resolve unchanged healthy rollback target",
            "refuse draft, changed, unpinned, or missing target",
            "apply activation safety gates",
        )
    else:
        if profile_path is None:
            raise typer.BadParameter("profile is required")
        try:
            phases = ordered_plan(validate_profile(profile_path), action)
        except (ProfileError, LifecycleError) as exc:
            _failure(exc)
    for index, phase in enumerate(phases, start=1):
        typer.echo(f"{index}. {phase}")


@app.command("preflight")
def preflight(profile: Path, inventory: InventoryOption) -> None:
    """Run bounded read-only safety checks on both nodes."""
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    try:
        state = Orchestrator(
            loaded_inventory, loaded_profile, profile_ref=str(profile)
        ).preflight()
    except (LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(
        json.dumps(
            {
                "operation_id": state.operation_id,
                "run_id": state.run_id,
                "state": state.state,
                "commands": len(state.receipts),
                "timed_out": sum(
                    receipt.get("timed_out") is True for receipt in state.receipts
                ),
            },
            sort_keys=True,
        )
    )
    typer.echo("preflighted: both node references passed; resolved targets redacted")


@app.command("fetch")
def fetch(
    profile: Path,
    inventory: InventoryOption,
    execute: Annotated[bool, typer.Option("--execute")] = False,
) -> None:
    """Review or execute immutable per-node fetch commands."""
    if not execute:
        _dry_run("fetch", profile)
        return
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    try:
        receipts = Orchestrator(
            loaded_inventory, loaded_profile, profile_ref=str(profile)
        ).fetch(execute=True)
    except (LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(f"fetch complete: {len(receipts)} redacted receipts")


@app.command("activate")
def activate(
    profile: Path,
    inventory: InventoryOption,
    execute: Annotated[bool, typer.Option("--execute")] = False,
) -> None:
    """Review or execute fail-closed worker-first activation."""
    if not execute:
        _dry_run("activate", profile)
        return
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    orchestrator = Orchestrator(
        loaded_inventory, loaded_profile, profile_ref=str(profile)
    )
    try:
        orchestrator.preflight()
        state = orchestrator.activate(execute=True, preflight_ok=None, hold_active=True)
    except (LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(f"healthy: operation {state.operation_id}")


@app.command("stop")
def stop(
    profile: Path,
    inventory: InventoryOption,
    execute: Annotated[bool, typer.Option("--execute")] = False,
) -> None:
    """Review or stop both ranks after confirming the remote hold."""
    if not execute:
        _dry_run("stop", profile)
        return
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    orchestrator = Orchestrator(
        loaded_inventory, loaded_profile, profile_ref=str(profile)
    )
    try:
        orchestrator.preflight()
        state = orchestrator.stop(execute=True, hold_active=True)
    except (LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(f"stopped: operation {state.operation_id}")


@app.command("status")
def status(profile: Path, inventory: InventoryOption) -> None:
    """Read bounded status from both ranks without taking the operation lock."""
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    try:
        receipts = Orchestrator(loaded_inventory, loaded_profile).status()
    except (LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(f"status: {len(receipts)} redacted receipts")


@app.command("logs")
def logs(
    profile: Path,
    inventory: InventoryOption,
    rank: Annotated[NodeRef | None, typer.Option("--rank")] = None,
) -> None:
    """Read bounded redacted logs without taking the operation lock."""
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    try:
        receipts = Orchestrator(loaded_inventory, loaded_profile).logs(rank)
    except (LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(f"logs: {len(receipts)} redacted receipts")


@app.command("rollback")
def rollback(
    inventory: InventoryOption,
    execute: Annotated[bool, typer.Option("--execute")] = False,
) -> None:
    """Review rollback; execution resolves only trusted persisted state."""
    if not execute:
        _dry_run("rollback")
        return
    try:
        loaded_inventory = load_inventory(inventory, os.environ)
        state = StateStore(loaded_inventory.state_directory).read()
        if state is None or state.rollback_profile is None:
            raise LifecycleError("no last known healthy rollback target")
        active_profile = validate_profile(Path(state.rollback_profile))
        result = Orchestrator(
            loaded_inventory,
            active_profile,
            profile_ref=state.rollback_profile,
        ).rollback(execute=True, profile_loader=validate_profile)
    except (InventoryError, ProfileError, LifecycleError, StateError) as exc:
        _failure(exc)
    typer.echo(f"healthy rollback: operation {result.operation_id}")


def main() -> None:
    """Run labctl."""
    app()
