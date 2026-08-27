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
    preflight_evidence: dict[str, object] = Field(default_factory=dict)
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
        preflight_evidence: dict[str, object] | None = None,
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
            preflight_evidence=preflight_evidence or {},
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

    def __init__(
        self,
        directory: Path,
        *,
        expected_identity: tuple[int, int] | None = None,
    ) -> None:
        self.directory = directory
        self.path = directory / "state.json"
        self.expected_identity = expected_identity
        self._directory_fd: int | None = None
        self._open_directory(create=False)

    def _open_directory(self, *, create: bool) -> int | None:
        if self._directory_fd is not None:
            return self._directory_fd
        if create:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            descriptor = os.open(
                self.directory,
                os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
            )
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise StateError("state directory could not be opened safely") from exc
        metadata = os.fstat(descriptor)
        identity = (metadata.st_dev, metadata.st_ino)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) & 0o077
            or self.expected_identity is not None
            and identity != self.expected_identity
        ):
            os.close(descriptor)
            raise StateError("state directory identity/owner/type/mode changed")
        self._directory_fd = descriptor
        return descriptor

    def __del__(self) -> None:
        if self._directory_fd is not None:
            os.close(self._directory_fd)
            self._directory_fd = None

    def read(self) -> LifecycleState | None:
        directory_fd = self._open_directory(create=False)
        if directory_fd is None:
            return None
        try:
            descriptor = os.open(
                "state.json",
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=directory_fd,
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
        directory_fd = self._open_directory(create=True)
        if directory_fd is None:
            raise StateError("state directory could not be created safely")
        temporary_name = f".state.json.{uuid.uuid4().hex}.tmp"
        descriptor = -1
        try:
            descriptor = os.open(
                temporary_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=directory_fd,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                descriptor = -1
                json.dump(state.model_dump(mode="json"), stream, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(
                temporary_name,
                "state.json",
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
            os.fsync(directory_fd)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass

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

    def __init__(
        self,
        path: Path,
        *,
        operation_id: str,
        expected_directory_identity: tuple[int, int] | None = None,
    ) -> None:
        self.path = path
        self.operation_id = operation_id
        self.expected_directory_identity = expected_directory_identity
        self._stream: IO[str] | None = None
        self._directory_fd: int | None = None

    def __enter__(self) -> "OperationLock":
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory_fd = -1
        try:
            directory_fd = os.open(
                self.path.parent,
                os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
            )
            directory_metadata = os.fstat(directory_fd)
            directory_identity = (
                directory_metadata.st_dev,
                directory_metadata.st_ino,
            )
            if (
                self.expected_directory_identity is not None
                and directory_identity != self.expected_directory_identity
            ):
                os.close(directory_fd)
                raise StateError("operation lock directory identity changed")
            descriptor = os.open(
                self.path.name,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=directory_fd,
            )
        except OSError as exc:
            if directory_fd >= 0:
                os.close(directory_fd)
            raise StateError("operation lock could not be opened safely") from exc
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) != 0o600
        ):
            os.close(descriptor)
            os.close(directory_fd)
            raise StateError("operation lock owner/type/mode is unsafe")
        stream = os.fdopen(descriptor, "r+", encoding="utf-8")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.seek(0)
            holder = stream.read().strip() or "unknown holder"
            stream.close()
            os.close(directory_fd)
            raise StateError(f"operation lock held by {holder}") from exc
        try:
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
        except BaseException:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()
            os.close(directory_fd)
            raise
        self._stream = stream
        self._directory_fd = directory_fd
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self._stream is None:
            return
        fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
        self._stream.close()
        self._stream = None
        if self._directory_fd is not None:
            os.close(self._directory_fd)
            self._directory_fd = None
