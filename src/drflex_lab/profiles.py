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
    active_build: str | None = None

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


class RecipeSpec(StrictModel):
    repository: str | None = None
    revision: Revision | None = None
    license: str | None = None

    @field_validator("revision")
    @classmethod
    def valid_revision(cls, value: Revision | None) -> Revision | None:
        if value is not None and not _IMMUTABLE_REVISION.fullmatch(value):
            raise ValueError("recipe revision must be a 40-character lowercase commit SHA")
        return value


class ServingSpec(StrictModel):
    tensor_parallel: int = Field(ge=1)
    max_context: int = Field(ge=1)
    concurrency: int = Field(ge=1)
    kv_dtype: str
    eager: bool
    max_model_length: int | None = Field(default=None, ge=1)
    max_num_seqs: int | None = Field(default=None, ge=1)
    max_num_batched_tokens: int | None = Field(default=None, ge=1)
    long_prefill_token_threshold: int | None = Field(default=None, ge=0)
    gpu_memory_utilization: float | None = Field(default=None, ge=0, le=1)
    block_size: int | None = Field(default=None, ge=1)
    speculation_method: str | None = None
    speculative_tokens: int | None = Field(default=None, ge=0)
    draft_sampling: str | None = None
    cuda_graph_capture_size: int | None = Field(default=None, ge=1)
    moe_backend: str | None = None
    tool_parser: str | None = None
    reasoning_parser: str | None = None
    default_thinking: bool | None = None
    prefix_caching: bool | None = None
    prompt_token_details: bool | None = None
    async_scheduling: bool | None = None
    chunked_prefill: bool | None = None
    flashinfer_autotune: bool | None = None


class TopologySpec(StrictModel):
    nodes: int = Field(default=2, ge=1)
    hardware: str | None = None
    tensor_parallel: int = Field(default=2, ge=1)
    pipeline_parallel: int = Field(default=1, ge=1)
    launch_order: str | None = None
    transport: str | None = None


class RollbackReceipt(StrictModel):
    receipt_id: str
    completed: bool
    ranks_healthy: bool
    health_healthy: bool
    model_id: str


class QualificationSpec(StrictModel):
    live_evidence: str = "read_only"
    rollback_verified: bool = False
    rollback_receipt: RollbackReceipt | None = None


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
    served_model_name: str | None = None


NodeRef = Literal["node-0", "node-1"]
type Argv = tuple[str, ...]
type CommandList = tuple[Argv, ...]
type NodeCommands = dict[NodeRef, CommandList]


class OperationPlan(StrictModel):
    """Tokenized lifecycle commands; arbitrary shell strings are never accepted."""

    preflight: NodeCommands | None = None
    status: NodeCommands | None = None
    logs: NodeCommands | None = None
    fetch: NodeCommands | None = None
    stop: NodeCommands | None = None
    rank_absence: NodeCommands | None = None
    start_worker: CommandList | None = None
    worker_check: CommandList | None = None
    start_leader: CommandList | None = None
    health_check: CommandList | None = None
    rank_health: NodeCommands | None = None
    health_endpoint: str | None = None
    expected_served_model_id: str | None = None
    rollback_profile: str | None = None

    @model_validator(mode="after")
    def safe_tokenized_commands(self) -> "OperationPlan":
        command_groups = (
            self.start_worker,
            self.worker_check,
            self.start_leader,
            self.health_check,
        )
        node_groups = (
            self.preflight,
            self.status,
            self.logs,
            self.fetch,
            self.stop,
            self.rank_absence,
            self.rank_health,
        )
        commands = [command for group in command_groups if group for command in group]
        commands.extend(
            command
            for group in node_groups
            if group
            for node_commands in group.values()
            for command in node_commands
        )
        for command in commands:
            if not command or any(
                not token or any(ord(char) < 32 or ord(char) == 127 for char in token)
                for token in command
            ):
                raise ValueError("operation argv lists require safe, non-empty tokens")
        for group in node_groups:
            if group is not None and set(group) != {"node-0", "node-1"}:
                raise ValueError("node operation commands require node-0 and node-1")
        if self.rollback_profile is not None:
            reference = Path(self.rollback_profile)
            if reference.is_absolute() or ".." in reference.parts:
                raise ValueError("rollback profile reference must be a safe relative path")
        return self

    def missing_required_fields(self) -> tuple[str, ...]:
        required = (
            "preflight",
            "status",
            "logs",
            "fetch",
            "stop",
            "rank_absence",
            "start_worker",
            "worker_check",
            "start_leader",
            "health_check",
            "rank_health",
            "health_endpoint",
            "expected_served_model_id",
            "rollback_profile",
        )
        return tuple(name for name in required if not getattr(self, name))


class Profile(StrictModel):
    schema_version: Literal["1"]
    status: Literal["draft", "qualified", "promoted"]
    model: ModelSpec
    runtime: RuntimeSpec
    serving: ServingSpec
    recipe: RecipeSpec = Field(default_factory=RecipeSpec)
    topology: TopologySpec = Field(default_factory=TopologySpec)
    qualification: QualificationSpec = Field(default_factory=QualificationSpec)
    launch: Launches
    health: HealthSpec
    rollback_target: str | None = None
    operations: OperationPlan | None = None

    @model_validator(mode="after")
    def qualified_pins(self) -> "Profile":
        if self.status != "draft":
            unresolved = [
                label
                for label, value in (
                    ("model revision", self.model.revision),
                    ("runtime image", self.runtime.image),
                    ("image digest", self.runtime.image_digest),
                    ("runtime revision", self.runtime.runtime_revision),
                    ("recipe revision", self.recipe.revision or "UNRESOLVED"),
                )
                if value == "UNRESOLVED"
            ]
            if unresolved:
                details = ", ".join(unresolved)
                raise ValueError(f"unresolved pins prevent {self.status} profile: {details}")
            if not self.qualification.rollback_verified:
                raise ValueError(f"rollback verification required before {self.status} profile")
            receipt = self.qualification.rollback_receipt
            if receipt is None or not (
                receipt.completed
                and receipt.ranks_healthy
                and receipt.health_healthy
                and receipt.model_id
            ):
                raise ValueError(
                    f"completed rollback receipt required before {self.status} profile"
                )
            if receipt.model_id != self.health.served_model_name:
                raise ValueError(
                    "rollback receipt model identity does not match expected model identity"
                )
            if not self.recipe.repository or not self.recipe.license:
                raise ValueError(f"recipe provenance required before {self.status} profile")
            if not _IMMUTABLE_REVISION.fullmatch(self.recipe.revision or ""):
                raise ValueError(f"immutable recipe revision required for {self.status} profile")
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
            if self.operations is None or self.operations.missing_required_fields():
                missing = (
                    self.operations.missing_required_fields()
                    if self.operations is not None
                    else ("operations",)
                )
                raise ValueError(
                    f"complete operation plan required for {self.status} profile: "
                    + ", ".join(missing)
                )
        if self.operations is not None:
            if self.operations.health_endpoint not in (None, self.health.endpoint):
                raise ValueError("operation plan health endpoint does not match profile")
            if self.operations.expected_served_model_id not in (
                None,
                self.health.served_model_name,
            ):
                raise ValueError("operation plan model identity does not match profile")
            if self.operations.rollback_profile not in (None, self.rollback_target):
                raise ValueError("operation plan rollback reference does not match profile")
        if self.topology.tensor_parallel != self.serving.tensor_parallel:
            raise ValueError("topology tensor_parallel must match serving tensor_parallel")
        if (
            self.serving.max_model_length is not None
            and self.serving.max_model_length != self.serving.max_context
        ):
            raise ValueError("serving max_model_length must match max_context")
        if (
            self.serving.max_num_seqs is not None
            and self.serving.max_num_seqs != self.serving.concurrency
        ):
            raise ValueError("serving max_num_seqs must match concurrency")
        if (
            self.topology.nodes != 2
            or self.topology.launch_order == "worker-first/head-second"
            and (
                self.launch.rank_0.role != "worker"
                or self.launch.rank_0.node_ref != "node-0"
                or self.launch.rank_1.role != "leader"
                or self.launch.rank_1.node_ref != "node-1"
            )
        ):
            raise ValueError("topology rank ordering does not match launch order")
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
