"""Command-line interface for side-effect-free profile operations."""

import json
import os
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from .executor import ExecutionError
from .inventory import (
    Inventory,
    InventoryError,
    NodeRef,
    load_inventory,
    load_inventory_layout,
)
from .lifecycle import LifecycleError, Orchestrator, ordered_plan, profile_digest
from .profiles import Profile, ProfileError, validate_profile
from .render import render_profile
from .state import OperationLock, StateError, StateStore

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


def _failure(exc: Exception, inventory: Inventory | None = None) -> None:
    message = str(exc)
    if inventory is not None:
        sensitive: set[str] = set(inventory.sensitive_values)
        for value in tuple(sensitive):
            if "@" in value:
                sensitive.update(value.rsplit("@", 1))
        for value in sorted(sensitive, key=len, reverse=True):
            message = message.replace(value, "[REDACTED]")
    typer.echo(f"runtime error: {message}", err=True)
    raise typer.Exit(code=1) from exc


def _dry_run(action: str, profile_path: Path | None = None) -> None:
    typer.echo(f"DRY-RUN {action}: no processes, network, locks, state, or artifacts")
    typer.echo("safety gates and exact ordered plan:")
    phases: tuple[str, ...]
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
    except (LifecycleError, StateError, ExecutionError, OSError, UnicodeError) as exc:
        _failure(exc, loaded_inventory)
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
    except (LifecycleError, StateError, ExecutionError, OSError, UnicodeError) as exc:
        _failure(exc, loaded_inventory)
    if receipts is None:
        raise typer.Exit(code=1)
    typer.echo(f"fetch complete: receipt {receipts.receipt_id}")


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
    try:
        orchestrator = Orchestrator(
            loaded_inventory, loaded_profile, profile_ref=str(profile)
        )
        orchestrator.preflight()
        state = orchestrator.activate(execute=True)
    except (LifecycleError, StateError, ExecutionError, OSError, UnicodeError) as exc:
        _failure(exc, loaded_inventory)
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
    try:
        orchestrator = Orchestrator(
            loaded_inventory, loaded_profile, profile_ref=str(profile)
        )
        orchestrator.preflight()
        state = orchestrator.stop(execute=True)
    except (LifecycleError, StateError, ExecutionError, OSError, UnicodeError) as exc:
        _failure(exc, loaded_inventory)
    typer.echo(f"stopped: operation {state.operation_id}")


@app.command("status")
def status(profile: Path, inventory: InventoryOption) -> None:
    """Read bounded status from both ranks without taking the operation lock."""
    loaded_profile, loaded_inventory = _inputs(profile, inventory)
    try:
        receipts = Orchestrator(
            loaded_inventory, loaded_profile, profile_ref=profile
        ).status()
    except (LifecycleError, StateError, ExecutionError, OSError, UnicodeError) as exc:
        _failure(exc, loaded_inventory)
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
        receipts = Orchestrator(
            loaded_inventory, loaded_profile, profile_ref=profile
        ).logs(rank)
    except (LifecycleError, StateError, ExecutionError, OSError, UnicodeError) as exc:
        _failure(exc, loaded_inventory)
    typer.echo(f"logs: {len(receipts)} redacted receipts")


@app.command("rollback")
def rollback(
    inventory: InventoryOption,
    execute: Annotated[bool, typer.Option("--execute")] = False,
) -> None:
    """Review rollback; execution resolves only trusted persisted state."""
    if not execute:
        try:
            layout = load_inventory_layout(inventory, os.environ)
            state = StateStore(
                layout.state_directory,
                expected_identity=layout.state_directory_identity,
            ).read()
            if state is None or state.rollback_profile is None:
                raise LifecycleError("no rollback state or target")
            target_path = Path(state.rollback_profile)
            if (
                not target_path.is_absolute()
                or target_path.is_symlink()
                or not target_path.is_relative_to(layout.allowed_profile_root)
            ):
                raise LifecycleError("rollback target path is unsafe")
            target = validate_profile(target_path)
            if target.status == "draft":
                raise LifecycleError("draft rollback target is forbidden")
            if state.rollback_profile_digest != profile_digest(target):
                raise LifecycleError("rollback target changed since it was healthy")
            typer.echo(
                "DRY-RUN rollback: no environment resolution, network, locks, "
                "artifacts, or writes"
            )
            typer.echo("safety gates and exact ordered target activation plan:")
            for index, phase in enumerate(ordered_plan(target, "activate"), start=1):
                typer.echo(f"{index}. {phase}")
        except (
            InventoryError,
            ProfileError,
            LifecycleError,
            StateError,
            ExecutionError,
            OSError,
            UnicodeError,
            ValidationError,
        ) as exc:
            _failure(exc)
        return
    loaded_inventory: Inventory | None = None
    try:
        loaded_inventory = load_inventory(inventory, os.environ)
        state = StateStore(
            loaded_inventory.state_directory,
            expected_identity=loaded_inventory.state_directory_identity,
        ).read()
        if state is None or state.rollback_profile is None:
            raise LifecycleError("no last known healthy rollback target")
        active_profile = validate_profile(Path(state.rollback_profile))
        result = Orchestrator(
            loaded_inventory,
            active_profile,
            profile_ref=state.rollback_profile,
        ).rollback(execute=True, profile_loader=validate_profile)
    except (
        InventoryError,
        ProfileError,
        LifecycleError,
        StateError,
        ExecutionError,
        OSError,
        UnicodeError,
        ValidationError,
    ) as exc:
        _failure(exc, loaded_inventory)
    typer.echo(f"healthy rollback: operation {result.operation_id}")


@app.command("recover")
def recover(
    inventory: InventoryOption,
    acknowledge_unknown_rank_state: Annotated[
        bool, typer.Option("--acknowledge-unknown-rank-state")
    ] = False,
) -> None:
    """Explicitly acknowledge stale failed/in-progress local state."""
    if not acknowledge_unknown_rank_state:
        _failure(
            StateError(
                "--acknowledge-unknown-rank-state is required; verify ranks out of band"
            )
        )
    try:
        layout = load_inventory_layout(inventory, os.environ)
        store = StateStore(
            layout.state_directory,
            expected_identity=layout.state_directory_identity,
        )
        with OperationLock(
            layout.state_directory / "operation.lock",
            operation_id="operator-recovery",
            expected_directory_identity=layout.state_directory_identity,
        ):
            state = store.recover("unknown rank state explicitly acknowledged")
    except (InventoryError, StateError, OSError, UnicodeError) as exc:
        _failure(exc)
    typer.echo(f"recovered local state at revision {state.revision}; run preflight next")


def main() -> None:
    """Run labctl."""
    app()
