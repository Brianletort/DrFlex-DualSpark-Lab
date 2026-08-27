"""Strict loading of local, gitignored orchestration inventory."""

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

NodeRef = Literal["node-0", "node-1"]
_NODE_REFS: tuple[NodeRef, NodeRef] = ("node-0", "node-1")
_SAFE_TARGET = re.compile(
    r"^(?:[A-Za-z0-9][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._:-]*$"
)
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_API_URL = re.compile(
    r"https?://[A-Za-z0-9][A-Za-z0-9._:-]*"
    r"(?:/[A-Za-z0-9._~!$&'()*+,;=:@%/-]*)?"
)


class InventoryError(ValueError):
    """Raised when local connection inventory is unsafe or incomplete."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NodeConfig(_StrictModel):
    ssh_target_env: str
    roce_interfaces: tuple[str, ...] = Field(min_length=1)

    @field_validator("ssh_target_env")
    @classmethod
    def validate_env_name(cls, value: str) -> str:
        if not _ENV_NAME.fullmatch(value):
            raise ValueError("SSH target environment variable name is invalid")
        return value

    @field_validator("roce_interfaces")
    @classmethod
    def validate_interfaces(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not _SAFE_TARGET.fullmatch(value) or _CONTROL.search(value) for value in values):
            raise ValueError("RoCE interface contains unsafe characters")
        return values


class InventoryFile(_StrictModel):
    schema_version: Literal["1"]
    nodes: dict[NodeRef, NodeConfig]
    connection_timeout_seconds: float = Field(gt=0, le=60)
    command_timeout_seconds: float = Field(gt=0, le=3600)
    expected_architecture: Literal["aarch64"]
    preflight_ttl_seconds: int = Field(default=60, ge=1, le=300)
    health_poll_attempts: int = Field(default=5, ge=1, le=30)
    health_poll_interval_seconds: float = Field(default=1, ge=0, le=10)
    state_directory: Path | None = None
    artifact_directory: Path | None = None
    api_base_url_env: str
    allowed_profile_root: Path
    ssh_executable: str = "ssh"

    @field_validator("nodes")
    @classmethod
    def exactly_two_nodes(cls, value: dict[NodeRef, NodeConfig]) -> dict[NodeRef, NodeConfig]:
        if set(value) != {"node-0", "node-1"}:
            raise ValueError("nodes must contain exactly node-0 and node-1")
        return value

    @field_validator("api_base_url_env")
    @classmethod
    def validate_api_env_name(cls, value: str) -> str:
        if not _ENV_NAME.fullmatch(value):
            raise ValueError("API environment variable name is invalid")
        return value

    @field_validator("state_directory", "artifact_directory", "allowed_profile_root")
    @classmethod
    def reject_path_traversal(cls, value: Path | None) -> Path | None:
        if value is not None and (
            not value.is_absolute()
            or ".." in value.parts
            or _CONTROL.search(str(value))
            or Path(os.path.normpath(value)) != value
        ):
            if not value.is_absolute():
                raise ValueError("configured paths must be absolute")
            raise ValueError("path traversal or control characters are not allowed")
        return value

    @field_validator("ssh_executable")
    @classmethod
    def validate_executable(cls, value: str) -> str:
        if _CONTROL.search(value):
            raise ValueError("SSH executable contains control characters")
        return value


class ResolvedNode(_StrictModel):
    ssh_target: str
    roce_interfaces: tuple[str, ...]


class Inventory(_StrictModel):
    nodes: dict[NodeRef, ResolvedNode]
    connection_timeout_seconds: float
    command_timeout_seconds: float
    expected_architecture: Literal["aarch64"]
    preflight_ttl_seconds: int
    health_poll_attempts: int
    health_poll_interval_seconds: float
    state_directory: Path
    artifact_directory: Path
    api_base_url: str
    allowed_profile_root: Path
    ssh_executable: str
    sensitive_values: tuple[str, ...]
    digest: str
    state_directory_identity: tuple[int, int]
    artifact_directory_identity: tuple[int, int]


class InventoryLayout(_StrictModel):
    state_directory: Path
    allowed_profile_root: Path
    state_directory_identity: tuple[int, int] | None = None


def _xdg_path(environment: Mapping[str, str], variable: str, fallback: str) -> Path:
    base = environment.get(variable)
    if base:
        return Path(base) / "drflex-lab"
    return Path.home() / fallback / "drflex-lab"


def _required_env(environment: Mapping[str, str], name: str) -> str:
    value = environment.get(name)
    if not value:
        raise InventoryError(f"missing environment variable: {name}")
    if _CONTROL.search(value):
        raise InventoryError(f"unsafe SSH target or control characters in {name}")
    return value


def _read_private_file(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise InventoryError("inventory open failed (symlink/nofollow or permissions)") from exc
    try:
        metadata = os.fstat(descriptor)
        mode = stat.S_IMODE(metadata.st_mode)
        if not stat.S_ISREG(metadata.st_mode):
            raise InventoryError("inventory must be a regular file, not a symlink")
        if metadata.st_uid != os.getuid():
            raise InventoryError("inventory must be owned by the current user")
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise InventoryError("inventory permissions must be owner-only (0600)")
        chunks: list[bytes] = []
        size = 0
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > 1024 * 1024:
                raise InventoryError("inventory exceeds the size limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _ensure_private_directory(path: Path, label: str) -> tuple[int, int]:
    for parent in (path, *path.parents):
        if parent.exists() and parent.is_symlink():
            raise InventoryError(f"{label} directory must not contain symlinks")
    try:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(
            path,
            os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
        )
    except OSError as exc:
        raise InventoryError(f"{label} directory could not be opened safely") from exc
    try:
        metadata = os.fstat(descriptor)
        mode = stat.S_IMODE(metadata.st_mode)
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise InventoryError(f"{label} directory owner/type is unsafe")
        if mode & 0o077 or mode & 0o700 != 0o700:
            raise InventoryError(f"{label} directory mode must be 0700 or stricter")
        return metadata.st_dev, metadata.st_ino
    finally:
        os.close(descriptor)


def load_inventory(path: Path, environment: Mapping[str, str] | None = None) -> Inventory:
    """Load and resolve a private inventory without exposing resolved targets."""
    env = os.environ if environment is None else environment
    try:
        contents = _read_private_file(path)
        raw = yaml.safe_load(contents.decode("utf-8"))
        if not isinstance(raw, dict):
            raise InventoryError("inventory root must be a mapping")
        source = InventoryFile.model_validate(raw)
    except InventoryError:
        raise
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise InventoryError(f"invalid inventory: {exc}") from exc

    resolved_nodes: dict[NodeRef, ResolvedNode] = {}
    sensitive: list[str] = []
    for node_ref in ("node-0", "node-1"):
        config = source.nodes[node_ref]
        target = _required_env(env, config.ssh_target_env)
        if not _SAFE_TARGET.fullmatch(target) or target.startswith("-"):
            raise InventoryError(f"unsafe SSH target in {config.ssh_target_env}")
        sensitive.append(target)
        resolved_nodes[node_ref] = ResolvedNode(
            ssh_target=target, roce_interfaces=config.roce_interfaces
        )

    api_base_url = _required_env(env, source.api_base_url_env)
    if not _SAFE_API_URL.fullmatch(api_base_url):
        raise InventoryError("API base URL is unsafe")
    sensitive.append(api_base_url)
    state_directory = source.state_directory or _xdg_path(env, "XDG_STATE_HOME", ".local/state")
    artifact_directory = source.artifact_directory or _xdg_path(
        env, "XDG_DATA_HOME", ".local/share"
    )
    directory_identities: dict[str, tuple[int, int]] = {}
    for resolved_path, label in (
        (state_directory, "state"),
        (artifact_directory, "artifact"),
    ):
        normalized = Path(os.path.normpath(resolved_path))
        if not resolved_path.is_absolute() or normalized != resolved_path:
            raise InventoryError(f"{label} directory must be absolute and normalized")
        directory_identities[label] = _ensure_private_directory(resolved_path, label)
    try:
        profile_root = source.allowed_profile_root
        profile_metadata = profile_root.lstat()
        if (
            stat.S_ISLNK(profile_metadata.st_mode)
            or not stat.S_ISDIR(profile_metadata.st_mode)
            or profile_metadata.st_uid != os.getuid()
            or stat.S_IMODE(profile_metadata.st_mode) & 0o022
        ):
            raise InventoryError("allowed profile root owner/type is unsafe")
    except OSError as exc:
        raise InventoryError("allowed profile root must be an existing directory") from exc
    identity_payload = {
        "normalized_inventory": source.model_dump(mode="json"),
        "resolved_nodes": {
            node_ref: {
                "target": resolved_nodes[node_ref].ssh_target,
                "interfaces": list(resolved_nodes[node_ref].roce_interfaces),
            }
            for node_ref in _NODE_REFS
        },
        "api_base_url": api_base_url,
    }
    identity_digest = hashlib.sha256(
        json.dumps(identity_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return Inventory(
        nodes=resolved_nodes,
        connection_timeout_seconds=source.connection_timeout_seconds,
        command_timeout_seconds=source.command_timeout_seconds,
        expected_architecture=source.expected_architecture,
        preflight_ttl_seconds=source.preflight_ttl_seconds,
        health_poll_attempts=source.health_poll_attempts,
        health_poll_interval_seconds=source.health_poll_interval_seconds,
        state_directory=state_directory,
        artifact_directory=artifact_directory,
        api_base_url=api_base_url,
        allowed_profile_root=source.allowed_profile_root,
        ssh_executable=source.ssh_executable,
        sensitive_values=tuple(sensitive),
        digest=identity_digest,
        state_directory_identity=directory_identities["state"],
        artifact_directory_identity=directory_identities["artifact"],
    )


def load_inventory_layout(
    path: Path, environment: Mapping[str, str] | None = None
) -> InventoryLayout:
    """Read only non-sensitive paths without resolving connection environment."""
    env = os.environ if environment is None else environment
    try:
        contents = _read_private_file(path)
        raw = yaml.safe_load(contents.decode("utf-8"))
        if not isinstance(raw, dict):
            raise InventoryError("inventory root must be a mapping")
        source = InventoryFile.model_validate(raw)
    except InventoryError:
        raise
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise InventoryError(f"invalid inventory layout: {exc}") from exc
    state_directory = source.state_directory or _xdg_path(
        env, "XDG_STATE_HOME", ".local/state"
    )
    normalized = Path(os.path.normpath(state_directory))
    if (
        not state_directory.is_absolute()
        or normalized != state_directory
        or ".." in state_directory.parts
    ):
        raise InventoryError("state directory must be absolute and normalized")
    for parent in (state_directory, *state_directory.parents):
        if parent.exists() and parent.is_symlink():
            raise InventoryError("state directory must not contain symlinks")
    state_identity: tuple[int, int] | None = None
    if state_directory.exists():
        metadata = state_directory.lstat()
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise InventoryError("state directory owner/type/mode is unsafe")
        state_identity = (metadata.st_dev, metadata.st_ino)
    return InventoryLayout(
        state_directory=state_directory,
        allowed_profile_root=source.allowed_profile_root,
        state_directory_identity=state_identity,
    )
