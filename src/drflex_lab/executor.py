"""Bounded, redacting command execution across local and SSH boundaries."""

import hashlib
import os
import shlex
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from .inventory import NodeRef


class ExecutionError(ValueError):
    """Raised when an unsafe command request is constructed."""


class CommandRequest(BaseModel):
    """One tokenized command request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_ref: NodeRef | None
    argv: tuple[str, ...] = Field(min_length=1)
    target: str | None = Field(default=None, exclude=True)


class CommandReceipt(BaseModel):
    """Sanitized result of one command boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    node_ref: NodeRef | None
    argv_fingerprint: str
    started_at: datetime
    ended_at: datetime
    exit_code: int | None
    timed_out: bool
    stdout: str
    stderr: str
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    truncated: bool = False
    dry_run: bool = False

    @property
    def succeeded(self) -> bool:
        return not self.timed_out and self.exit_code == 0


class Executor(Protocol):
    def run_remote(self, request: CommandRequest) -> CommandReceipt:
        """Run one remote command."""

    def run_local(self, request: CommandRequest) -> CommandReceipt:
        """Run one local command."""


def _validate_argv(argv: tuple[str, ...]) -> None:
    unsafe = not argv or any(
        not token or any(ord(char) < 32 or ord(char) == 127 for char in token)
        for token in argv
    )
    if unsafe:
        raise ExecutionError("argv tokens must be non-empty and contain no control characters")


def _fingerprint(argv: tuple[str, ...]) -> str:
    payload = b"\0".join(token.encode("utf-8") for token in argv)
    return hashlib.sha256(payload).hexdigest()


class SubprocessExecutor:
    """Execute tokenized commands with no local shell and a strict SSH wrapper."""

    def __init__(
        self,
        *,
        ssh_executable: str = "ssh",
        connect_timeout: float = 10,
        command_timeout: float = 60,
        output_limit: int = 64 * 1024,
        sensitive_values: tuple[str, ...] = (),
        artifact_directory: Path | None = None,
    ) -> None:
        self.ssh_executable = ssh_executable
        self.connect_timeout = connect_timeout
        self.command_timeout = command_timeout
        self.output_limit = output_limit
        self.sensitive_values = tuple(value for value in sensitive_values if value)
        self.artifact_directory = artifact_directory

    def _redact(self, value: str) -> str:
        for sensitive in sorted(self.sensitive_values, key=len, reverse=True):
            value = value.replace(sensitive, "[REDACTED]")
        return value

    def _run(
        self, process_argv: list[str], request: CommandRequest, *, fingerprint: tuple[str, ...]
    ) -> CommandReceipt:
        started_at = datetime.now(UTC)
        timed_out = False
        exit_code: int | None
        stdout = ""
        stderr = ""
        try:
            completed = subprocess.run(
                process_argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
                check=False,
            )
            exit_code = completed.returncode
            stdout = completed.stdout
            stderr = completed.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = None
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else exc.stdout or ""
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else exc.stderr or ""
        ended_at = datetime.now(UTC)
        stdout = self._redact(stdout)
        stderr = self._redact(stderr)
        truncated = len(stdout) > self.output_limit or len(stderr) > self.output_limit
        stdout = stdout[: self.output_limit]
        stderr = stderr[: self.output_limit]
        stdout_path = self._write_output(stdout, "stdout")
        stderr_path = self._write_output(stderr, "stderr")
        return CommandReceipt(
            node_ref=request.node_ref,
            argv_fingerprint=_fingerprint(fingerprint),
            started_at=started_at,
            ended_at=ended_at,
            exit_code=exit_code,
            timed_out=timed_out,
            stdout=stdout,
            stderr=stderr,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            truncated=truncated,
        )

    def _write_output(self, output: str, stream_name: str) -> Path | None:
        if self.artifact_directory is None:
            return None
        self.artifact_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.artifact_directory / f"{uuid.uuid4().hex}.{stream_name}.txt"
        with path.open("x", encoding="utf-8") as stream:
            os.chmod(path, 0o600)
            stream.write(output)
            stream.flush()
            os.fsync(stream.fileno())
        return path

    def run_local(self, request: CommandRequest) -> CommandReceipt:
        """Run local argv directly with shell disabled."""
        _validate_argv(request.argv)
        return self._run(list(request.argv), request, fingerprint=request.argv)

    def run_remote(self, request: CommandRequest) -> CommandReceipt:
        """Run validated argv through strict OpenSSH with one quoted remote command."""
        _validate_argv(request.argv)
        if request.node_ref is None or request.target is None:
            raise ExecutionError("remote commands require node_ref and target")
        process_argv = [
            self.ssh_executable,
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"ConnectTimeout={max(1, int(self.connect_timeout))}",
            "--",
            request.target,
            shlex.join(request.argv),
        ]
        return self._run(process_argv, request, fingerprint=request.argv)


class DryRunExecutor:
    """Return deterministic receipts without filesystem, process, or network effects."""

    _EPOCH = datetime(2000, 1, 1, tzinfo=UTC)

    def _receipt(self, request: CommandRequest) -> CommandReceipt:
        _validate_argv(request.argv)
        return CommandReceipt(
            node_ref=request.node_ref,
            argv_fingerprint=_fingerprint(request.argv),
            started_at=self._EPOCH,
            ended_at=self._EPOCH,
            exit_code=0,
            timed_out=False,
            stdout="",
            stderr="",
            dry_run=True,
        )

    def run_local(self, request: CommandRequest) -> CommandReceipt:
        return self._receipt(request)

    def run_remote(self, request: CommandRequest) -> CommandReceipt:
        return self._receipt(request)
