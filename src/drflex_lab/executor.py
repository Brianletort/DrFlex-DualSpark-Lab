"""Bounded, redacting command execution across local and SSH boundaries."""

import hashlib
import os
import selectors
import shlex
import subprocess
import time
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
    stdout: str = Field(exclude=True)
    stderr: str = Field(exclude=True)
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
        expanded: set[str] = {value for value in sensitive_values if value}
        for value in tuple(expanded):
            if "@" in value:
                user, host = value.rsplit("@", 1)
                expanded.update((user, host))
        self.sensitive_values = tuple(
            sorted((value for value in expanded if value), key=len, reverse=True)
        )
        self.artifact_directory = artifact_directory

    def _redact(self, value: str) -> str:
        for sensitive in sorted(self.sensitive_values, key=len, reverse=True):
            value = value.replace(sensitive, "[REDACTED]")
        return value

    def _run(
        self, process_argv: list[str], request: CommandRequest, *, fingerprint: tuple[str, ...]
    ) -> CommandReceipt:
        started_at = datetime.now(UTC)
        process = subprocess.Popen(
            process_argv,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        if process.stdout is None or process.stderr is None:
            process.kill()
            raise ExecutionError("subprocess pipes were not created")
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        retained = {"stdout": bytearray(), "stderr": bytearray()}
        truncated_streams: set[str] = set()
        deadline = time.monotonic() + self.command_timeout
        timed_out = False
        terminated_at: float | None = None
        while selector.get_map():
            now = time.monotonic()
            if not timed_out and now >= deadline:
                timed_out = True
                process.terminate()
                terminated_at = now
            elif (
                timed_out
                and terminated_at is not None
                and process.poll() is None
                and now - terminated_at >= 0.2
            ):
                process.kill()
                terminated_at = None
            events = selector.select(0.02)
            for key, _ in events:
                chunk = os.read(key.fd, 64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                stream_name = key.data
                remaining = self.output_limit - len(retained[stream_name])
                if remaining > 0:
                    retained[stream_name].extend(chunk[:remaining])
                if len(chunk) > max(remaining, 0):
                    truncated_streams.add(stream_name)
            if process.poll() is not None and not events:
                for key in list(selector.get_map().values()):
                    chunk = os.read(key.fd, 64 * 1024)
                    if not chunk:
                        selector.unregister(key.fileobj)
        process.wait()
        exit_code = None if timed_out else process.returncode
        marker = b"\n[TRUNCATED]\n"
        stdout_bytes = bytes(retained["stdout"])
        stderr_bytes = bytes(retained["stderr"])
        if "stdout" in truncated_streams:
            stdout_bytes += marker
        if "stderr" in truncated_streams:
            stderr_bytes += marker
        stdout = stdout_bytes.decode("utf-8")
        stderr = stderr_bytes.decode("utf-8")
        ended_at = datetime.now(UTC)
        stdout = self._redact(stdout)
        stderr = self._redact(stderr)
        truncated = bool(truncated_streams)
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
        artifact_id = f"{uuid.uuid4().hex}.{stream_name}.txt"
        path = self.artifact_directory / artifact_id
        descriptor = os.open(
            path,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(output)
            stream.flush()
            os.fsync(stream.fileno())
        directory_fd = os.open(self.artifact_directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return Path(artifact_id)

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
