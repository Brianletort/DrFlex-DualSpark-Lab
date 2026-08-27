"""Strict loading of local, gitignored orchestration inventory."""

import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

NodeRef = Literal["node-0", "node-1"]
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
    state_directory: Path | None = None
    artifact_directory: Path | None = None
    api_base_url_env: str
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

    @field_validator("state_directory", "artifact_directory")
    @classmethod
    def reject_path_traversal(cls, value: Path | None) -> Path | None:
        if value is not None and (".." in value.parts or _CONTROL.search(str(value))):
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
    state_directory: Path
    artifact_directory: Path
    api_base_url: str
    ssh_executable: str
    sensitive_values: tuple[str, ...]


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


def load_inventory(path: Path, environment: Mapping[str, str] | None = None) -> Inventory:
    """Load and resolve a private inventory without exposing resolved targets."""
    env = os.environ if environment is None else environment
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise InventoryError("inventory permissions must be owner-only (0600)")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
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
    return Inventory(
        nodes=resolved_nodes,
        connection_timeout_seconds=source.connection_timeout_seconds,
        command_timeout_seconds=source.command_timeout_seconds,
        expected_architecture=source.expected_architecture,
        state_directory=source.state_directory
        or _xdg_path(env, "XDG_STATE_HOME", ".local/state"),
        artifact_directory=source.artifact_directory
        or _xdg_path(env, "XDG_DATA_HOME", ".local/share"),
        api_base_url=api_base_url,
        ssh_executable=source.ssh_executable,
        sensitive_values=tuple(sensitive),
    )
