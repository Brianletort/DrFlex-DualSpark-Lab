"""Typed YAML profile loading and validation."""

import os
import re
import stat
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .commands import MutationCommand, ProbeCommand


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

    @field_validator("endpoint")
    @classmethod
    def safe_endpoint(cls, value: str) -> str:
        if not re.fullmatch(r"/[A-Za-z0-9._~!$&'()*+,;=:@%/-]*", value) or ".." in value:
            raise ValueError("health endpoint must be a safe API-relative path")
        return value


NodeRef = Literal["node-0", "node-1"]
type Argv = tuple[str, ...]
type ProbeList = tuple[ProbeCommand, ...]
type MutationList = tuple[MutationCommand, ...]
type NodeProbeCommands = dict[NodeRef, ProbeList]
type NodeMutationCommands = dict[NodeRef, MutationList]


class OperationPlan(StrictModel):
    """Tokenized lifecycle commands; arbitrary shell strings are never accepted."""

    preflight: NodeProbeCommands | None = None
    status: NodeProbeCommands | None = None
    logs: NodeProbeCommands | None = None
    fetch_before: NodeProbeCommands | None = None
    fetch: NodeMutationCommands | None = None
    fetch_after: NodeProbeCommands | None = None
    hold: NodeProbeCommands | None = None
    stop: NodeMutationCommands | None = None
    rank_absence: NodeProbeCommands | None = None
    start_worker: MutationList | None = None
    worker_readiness: ProbeList | None = None
    start_leader: MutationList | None = None
    rank_health: NodeProbeCommands | None = None
    model_identity: ProbeList | None = None
    rollback_profile: str | None = None

    @model_validator(mode="after")
    def safe_tokenized_commands(self) -> "OperationPlan":
        node_groups = (
            self.preflight,
            self.status,
            self.logs,
            self.fetch_before,
            self.fetch,
            self.fetch_after,
            self.hold,
            self.stop,
            self.rank_absence,
            self.rank_health,
        )
        for group in node_groups:
            if group is not None and set(group) != {"node-0", "node-1"}:
                raise ValueError("node operation commands require node-0 and node-1")
        probe_contracts = (
            (
                "preflight",
                self.preflight,
                (
                    "architecture",
                    "roce",
                    "disk",
                    "memory",
                    "hold",
                    "rank_presence",
                    "model_identity",
                    "pin_evidence",
                ),
            ),
            (
                "status",
                self.status,
                ("hold", "rank_presence", "rank_health", "model_identity"),
            ),
            ("logs", self.logs, ("logs",)),
            ("fetch_before", self.fetch_before, ("pin_evidence",)),
            ("fetch_after", self.fetch_after, ("pin_evidence",)),
            ("hold", self.hold, ("hold",)),
            ("rank_absence", self.rank_absence, ("rank_absence",)),
            ("rank_health", self.rank_health, ("rank_health",)),
        )
        for label, group, expected_kinds in probe_contracts:
            if group is None:
                continue
            for node_ref, commands in group.items():
                kinds = tuple(command.kind for command in commands)
                if kinds != expected_kinds:
                    raise ValueError(
                        f"{label} operation kinds must be exactly {expected_kinds}"
                    )
                if any(command.node_ref != node_ref for command in commands):
                    raise ValueError(f"{label} command is bound to the wrong node")
        mutation_contracts = (
            ("fetch", self.fetch, "fetch"),
            ("stop", self.stop, "stop"),
        )
        for label, group, expected_kind in mutation_contracts:
            if group is None:
                continue
            for node_ref, mutation_commands in group.items():
                if (
                    len(mutation_commands) != 1
                    or mutation_commands[0].kind != expected_kind
                    or mutation_commands[0].node_ref != node_ref
                ):
                    raise ValueError(
                        f"{label} requires one correctly bound {expected_kind} command"
                    )
        single_contracts = (
            ("start_worker", self.start_worker, "start_worker"),
            ("start_leader", self.start_leader, "start_leader"),
        )
        for label, single_mutations, expected_kind in single_contracts:
            if single_mutations is not None and (
                len(single_mutations) != 1
                or single_mutations[0].kind != expected_kind
            ):
                raise ValueError(f"{label} requires exactly one {expected_kind} command")
        probe_singles = (
            ("worker_readiness", self.worker_readiness, "worker_readiness"),
            ("model_identity", self.model_identity, "model_identity"),
        )
        for label, probe_commands, expected_kind in probe_singles:
            if probe_commands is not None and (
                len(probe_commands) != 1
                or probe_commands[0].kind != expected_kind
            ):
                raise ValueError(f"{label} requires exactly one {expected_kind} probe")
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
            "fetch_before",
            "fetch",
            "fetch_after",
            "hold",
            "stop",
            "rank_absence",
            "start_worker",
            "worker_readiness",
            "start_leader",
            "rank_health",
            "model_identity",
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
            if self.operations.rollback_profile not in (None, self.rollback_target):
                raise ValueError("operation plan rollback reference does not match profile")
            worker_ref = self.launch.rank_0.node_ref
            leader_ref = self.launch.rank_1.node_ref
            if self.operations.start_worker and (
                self.operations.start_worker[0].node_ref != worker_ref
            ):
                raise ValueError("start_worker command is bound to the wrong node")
            if self.operations.worker_readiness and (
                self.operations.worker_readiness[0].node_ref != worker_ref
            ):
                raise ValueError("worker_readiness probe is bound to the wrong node")
            if self.operations.start_leader and (
                self.operations.start_leader[0].node_ref != leader_ref
            ):
                raise ValueError("start_leader command is bound to the wrong node")
            if self.operations.model_identity and (
                self.operations.model_identity[0].node_ref != leader_ref
            ):
                raise ValueError("model_identity probe is bound to the wrong node")
            for pin_group in (
                self.operations.preflight,
                self.operations.fetch_before,
                self.operations.fetch_after,
            ):
                if pin_group is not None:
                    for pin_commands in pin_group.values():
                        pin_command = next(
                            item
                            for item in pin_commands
                            if item.kind == "pin_evidence"
                        )
                        if (
                            pin_command.argv[6] != self.model.revision
                            or pin_command.argv[8] != self.runtime.image_digest
                        ):
                            raise ValueError(
                                "pin evidence command IDs must match profile pins"
                            )
            if self.operations.fetch is not None:
                for fetch_commands in self.operations.fetch.values():
                    fetch_command = fetch_commands[0]
                    if (
                        fetch_command.argv[4] != self.model.revision
                        or fetch_command.argv[6] != self.runtime.image_digest
                    ):
                        raise ValueError("fetch command IDs must match profile pins")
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


def load_profile_secure(path: Path, allowed_root: Path) -> Profile:
    """Load a profile once without following symlinks inside an allowed root."""
    root = allowed_root.resolve(strict=True)
    root_metadata = root.stat()
    if (
        not stat.S_ISDIR(root_metadata.st_mode)
        or root_metadata.st_uid != os.getuid()
        or stat.S_IMODE(root_metadata.st_mode) & 0o022
    ):
        raise ProfileError("profile root owner/type/mode is unsafe or writable")
    if not path.is_absolute() or path.is_symlink():
        raise ProfileError("profile path must be absolute and not a symlink")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ProfileError("profile path is outside the allowed root")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ProfileError("profile could not be opened safely") from exc
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            raise ProfileError("profile owner/type/mode is unsafe or writable")
        chunks: list[bytes] = []
        size = 0
        while True:
            chunk = os.read(descriptor, 64 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > 1024 * 1024:
                raise ProfileError("profile exceeds the size limit")
            chunks.append(chunk)
        raw = yaml.safe_load(b"".join(chunks).decode("utf-8"))
        if not isinstance(raw, dict):
            raise ProfileError("profile root must be a mapping")
        return Profile.model_validate(raw)
    except (UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise ProfileError(f"invalid secure profile: {exc}") from exc
    finally:
        os.close(descriptor)
