"""Explicit lifecycle transitions, atomic state, and exclusive operation locking."""

import fcntl
import json
import os
import socket
import uuid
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
        if not self.path.exists():
            return None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("schema_version") != "1":
                raise StateError("incompatible lifecycle state schema")
            return LifecycleState.model_validate(raw)
        except StateError:
            raise
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise StateError(f"incompatible or corrupt lifecycle state: {exc}") from exc

    def write(self, state: LifecycleState) -> None:
        current = self.read()
        if current is not None and state.revision <= current.revision:
            raise StateError("stale lifecycle state revision")
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as stream:
                os.chmod(temporary, 0o600)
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
            temporary.unlink(missing_ok=True)


class OperationLock:
    """Non-blocking local advisory lock with sanitized holder metadata."""

    def __init__(self, path: Path, *, operation_id: str) -> None:
        self.path = path
        self.operation_id = operation_id
        self._stream: IO[str] | None = None

    def __enter__(self) -> "OperationLock":
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stream = self.path.open("a+", encoding="utf-8")
        os.chmod(self.path, 0o600)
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
                "host": socket.gethostname(),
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
        self.path.unlink(missing_ok=True)
        self._stream = None
