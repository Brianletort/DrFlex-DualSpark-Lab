"""Explicit lifecycle transitions, atomic state, and exclusive operation locking."""

import fcntl
import json
import os
import stat
import uuid
from datetime import datetime
from pathlib import Path
from typing import IO, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

StateName = Literal[
    "idle",
    "preflighted",
    "stopping",
    "stopped",
    "starting_worker",
    "starting_leader",
    "verifying",
    "healthy",
    "failed",
]
ALL_STATES: tuple[StateName, ...] = (
    "idle",
    "preflighted",
    "stopping",
    "stopped",
    "starting_worker",
    "starting_leader",
    "verifying",
    "healthy",
    "failed",
)
_ALLOWED: dict[StateName, frozenset[StateName]] = {
    "idle": frozenset(("preflighted", "failed")),
    "preflighted": frozenset(("stopping", "failed")),
    "stopping": frozenset(("stopped", "failed")),
    "stopped": frozenset(("starting_worker", "failed")),
    "starting_worker": frozenset(("starting_leader", "failed")),
    "starting_leader": frozenset(("verifying", "failed")),
    "verifying": frozenset(("healthy", "failed")),
    "healthy": frozenset(),
    "failed": frozenset(),
}


class StateError(RuntimeError):
    """Raised when persisted orchestration state cannot be trusted."""


class LifecycleState(BaseModel):
    """Persisted fail-closed lifecycle state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1"] = "1"
    revision: int = Field(default=0, ge=0)
    operation_id: str
    run_id: str
    state: StateName
    active_profile: str | None = None
    active_profile_digest: str | None = None
    rollback_profile: str | None = None
    rollback_profile_digest: str | None = None
    target_profile: str | None = None
    target_profile_digest: str | None = None
    inventory_digest: str | None = None
    preflight_expires_at: datetime | None = None
    recovery_acknowledged: bool = False
    hold_confirmed: bool = False
    hold_preserved: bool = True
    receipts: tuple[dict[str, object], ...] = ()
    failure: str | None = None

    @classmethod
    def new(
        cls,
        *,
        state: StateName,
        active_profile: str | None = None,
        active_profile_digest: str | None = None,
        rollback_profile: str | None = None,
        rollback_profile_digest: str | None = None,
        target_profile: str | None = None,
        target_profile_digest: str | None = None,
        inventory_digest: str | None = None,
        preflight_expires_at: datetime | None = None,
        recovery_acknowledged: bool = False,
        hold_confirmed: bool = False,
    ) -> "LifecycleState":
        return cls(
            operation_id=uuid.uuid4().hex,
            run_id=uuid.uuid4().hex,
            state=state,
            active_profile=active_profile,
            active_profile_digest=active_profile_digest,
            rollback_profile=rollback_profile,
            rollback_profile_digest=rollback_profile_digest,
            target_profile=target_profile,
            target_profile_digest=target_profile_digest,
            inventory_digest=inventory_digest,
            preflight_expires_at=preflight_expires_at,
            recovery_acknowledged=recovery_acknowledged,
            hold_confirmed=hold_confirmed,
        )


def transition_state(current: LifecycleState, target: StateName) -> LifecycleState:
    """Apply exactly one permitted state transition."""
    if target == current.state:
        return current
    if target not in _ALLOWED[current.state]:
        raise StateError(f"invalid lifecycle transition: {current.state} -> {target}")
    return current.model_copy(update={"state": target, "revision": current.revision + 1})


class StateStore:
    """Read and atomically replace one versioned state document."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "state.json"

    def read(self) -> LifecycleState | None:
        try:
            descriptor = os.open(
                self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            )
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StateError("state file could not be opened safely") from exc
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.getuid()
                or stat.S_IMODE(metadata.st_mode) & 0o077
            ):
                raise StateError("state file owner/type/mode is unsafe")
            with os.fdopen(descriptor, encoding="utf-8") as stream:
                descriptor = -1
                raw = json.load(stream)
            if not isinstance(raw, dict) or raw.get("schema_version") != "1":
                raise StateError("incompatible lifecycle state schema")
            return LifecycleState.model_validate(raw)
        except StateError:
            raise
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise StateError(f"incompatible or corrupt lifecycle state: {exc}") from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)

    def write(self, state: LifecycleState) -> None:
        current = self.read()
        if current is not None:
            if state.revision != current.revision + 1:
                raise StateError("stale lifecycle state revision")
            if state.run_id == current.run_id:
                if state.state not in _ALLOWED[current.state]:
                    raise StateError(
                        f"invalid lifecycle transition: {current.state} -> {state.state}"
                    )
                identities = (
                    "operation_id",
                    "target_profile",
                    "target_profile_digest",
                    "inventory_digest",
                )
                if any(getattr(state, name) != getattr(current, name) for name in identities):
                    raise StateError("lifecycle run identity changed during transition")
            elif state.state != "idle" or (
                current.state
                in (
                    "stopping",
                    "starting_worker",
                    "starting_leader",
                    "verifying",
                    "failed",
                )
                and not state.recovery_acknowledged
            ):
                raise StateError("explicit operator recovery required before a new run")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        descriptor = -1
        try:
            descriptor = os.open(
                temporary,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                descriptor = -1
                json.dump(state.model_dump(mode="json"), stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            directory_fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            temporary.unlink(missing_ok=True)

    def recover(self, acknowledgement: str) -> LifecycleState:
        """Explicitly acknowledge unknown rank state after an interrupted run."""
        if not acknowledgement.strip() or any(ord(char) < 32 for char in acknowledgement):
            raise StateError("operator recovery acknowledgement is required")
        current = self.read()
        if current is None or current.state not in (
            "stopping",
            "starting_worker",
            "starting_leader",
            "verifying",
            "failed",
        ):
            raise StateError("state does not require operator recovery")
        recovered = LifecycleState.new(
            state="idle",
            rollback_profile=current.rollback_profile,
            rollback_profile_digest=current.rollback_profile_digest,
            recovery_acknowledged=True,
        ).model_copy(
            update={
                "revision": current.revision + 1,
                "receipts": current.receipts,
                "failure": f"operator recovery: {acknowledgement}",
            }
        )
        self.write(recovered)
        return recovered


class OperationLock:
    """Non-blocking local advisory lock with sanitized holder metadata."""

    def __init__(self, path: Path, *, operation_id: str) -> None:
        self.path = path
        self.operation_id = operation_id
        self._stream: IO[str] | None = None

    def __enter__(self) -> "OperationLock":
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(
                self.path,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
        except OSError as exc:
            raise StateError("operation lock could not be opened safely") from exc
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            os.close(descriptor)
            raise StateError("operation lock owner/type/mode is unsafe")
        stream = os.fdopen(descriptor, "r+", encoding="utf-8")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.seek(0)
            holder = stream.read().strip() or "unknown holder"
            stream.close()
            raise StateError(f"operation lock held by {holder}") from exc
        stream.seek(0)
        stream.truncate()
        json.dump(
            {
                "operation_id": self.operation_id,
                "pid": os.getpid(),
            },
            stream,
            sort_keys=True,
        )
        stream.flush()
        os.fsync(stream.fileno())
        self._stream = stream
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._stream is None:
            return
        fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        self._stream.close()
        self._stream = None
