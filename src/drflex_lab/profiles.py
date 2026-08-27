"""Typed YAML profile loading and validation."""

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class ProfileError(ValueError):
    """Raised when a profile cannot be safely loaded or activated."""


Revision = str
_REVISION = re.compile(r"^(?:UNRESOLVED|[0-9a-f]{40}|v\d[\w.-]*)$")
_DIGEST = re.compile(r"^(?:UNRESOLVED|sha256:[0-9a-f]{64})$")
_IMMUTABLE_REVISION = re.compile(r"^[0-9a-f]{40}$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSpec(StrictModel):
    name: str
    repository: str
    revision: Revision
    quantization: str | None = None

    @field_validator("revision")
    @classmethod
    def valid_revision(cls, value: Revision) -> Revision:
        if not _REVISION.fullmatch(value):
            raise ValueError("revision must be UNRESOLVED, a 40-character SHA, or a version tag")
        return value


class RuntimeSpec(StrictModel):
    engine: str
    image: str
    image_digest: str
    runtime_revision: Revision

    @field_validator("image_digest")
    @classmethod
    def valid_digest(cls, value: str) -> str:
        if not _DIGEST.fullmatch(value):
            raise ValueError("image_digest must be UNRESOLVED or sha256:<64 hex characters>")
        return value

    @field_validator("runtime_revision")
    @classmethod
    def valid_runtime_revision(cls, value: Revision) -> Revision:
        if not _REVISION.fullmatch(value):
            raise ValueError("runtime_revision has an invalid format")
        return value


class ServingSpec(StrictModel):
    tensor_parallel: int = Field(ge=1)
    max_context: int = Field(ge=1)
    concurrency: int = Field(ge=1)
    kv_dtype: str
    eager: bool


class LaunchSpec(StrictModel):
    role: Literal["leader", "worker"]
    node_ref: Literal["node-0", "node-1"]
    command_env: dict[str, str] = Field(default_factory=dict)


class Launches(StrictModel):
    rank_0: LaunchSpec
    rank_1: LaunchSpec


class HealthSpec(StrictModel):
    endpoint: str
    expected_status: int = Field(ge=100, le=599)


class Profile(StrictModel):
    schema_version: Literal["1"]
    status: Literal["draft", "qualified", "promoted"]
    model: ModelSpec
    runtime: RuntimeSpec
    serving: ServingSpec
    launch: Launches
    health: HealthSpec
    rollback_target: str | None = None

    @model_validator(mode="after")
    def qualified_pins(self) -> "Profile":
        if self.status != "draft":
            unresolved = [
                label
                for label, value in (
                    ("model revision", self.model.revision),
                    ("image digest", self.runtime.image_digest),
                    ("runtime revision", self.runtime.runtime_revision),
                )
                if value == "UNRESOLVED"
            ]
            if unresolved:
                details = ", ".join(unresolved)
                raise ValueError(f"unresolved pins prevent {self.status} profile: {details}")
            mutable = [
                label
                for label, value in (
                    ("model revision", self.model.revision),
                    ("runtime revision", self.runtime.runtime_revision),
                )
                if not _IMMUTABLE_REVISION.fullmatch(value)
            ]
            if mutable:
                details = ", ".join(mutable)
                raise ValueError(f"immutable pins required for {self.status} profile: {details}")
        return self


def load_profile(path: Path) -> Profile:
    """Load one strict, typed YAML profile."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ProfileError("profile root must be a mapping")
        return Profile.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ProfileError(f"{path}: {exc}") from exc


def validate_profile(path: Path) -> Profile:
    """Load and validate a profile, returning its typed representation."""
    return load_profile(path)
