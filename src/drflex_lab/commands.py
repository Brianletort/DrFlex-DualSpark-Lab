"""Typed operation commands and exact remote probe contracts."""

import json
import re
from pathlib import PurePosixPath
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

type ProbeKind = Literal[
    "architecture",
    "roce",
    "disk",
    "memory",
    "hold",
    "rank_presence",
    "rank_absence",
    "worker_readiness",
    "rank_health",
    "model_identity",
    "pin_evidence",
    "logs",
]
type ReadOnlyPhase = Literal["preflight", "status", "logs"]
type MutationKind = Literal["fetch", "stop", "start_worker", "start_leader"]

_PROBE_EXECUTABLE = "/opt/drflex/libexec/lab-probe"
_FORBIDDEN_TOKEN = re.compile(r"[\x00-\x1f\x7f]|(?:\$\(|`|[;&|<>])")
_INTERFACE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_PHASE_KINDS: dict[ReadOnlyPhase, frozenset[ProbeKind]] = {
    "preflight": frozenset(
        (
            "architecture",
            "roce",
            "disk",
            "memory",
            "hold",
            "rank_presence",
            "model_identity",
            "pin_evidence",
        )
    ),
    "status": frozenset(
        (
            "hold",
            "rank_presence",
            "rank_absence",
            "worker_readiness",
            "rank_health",
            "model_identity",
        )
    ),
    "logs": frozenset(("logs",)),
}
_MUTATION_EXECUTABLES: dict[MutationKind, frozenset[str]] = {
    "fetch": frozenset(("/opt/drflex/libexec/fetch-model",)),
    "stop": frozenset(("/opt/drflex/libexec/stop-rank",)),
    "start_worker": frozenset(("/opt/drflex/libexec/start-worker",)),
    "start_leader": frozenset(("/opt/drflex/libexec/start-leader",)),
}
_SHELLS = frozenset(
    (
        "sh",
        "bash",
        "dash",
        "zsh",
        "fish",
        "python",
        "python3",
        "perl",
        "ruby",
        "sudo",
    )
)


class ProbeError(ValueError):
    """Raised when remote evidence does not match its exact contract."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _StrictEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ProbeCommand(_StrictModel):
    """A fixed read-only probe invocation."""

    kind: ProbeKind
    phase: ReadOnlyPhase
    argv: tuple[str, ...]

    @model_validator(mode="after")
    def validate_contract(self) -> "ProbeCommand":
        if self.kind not in _PHASE_KINDS[self.phase]:
            raise ValueError("probe kind is not on the phase read-only allowlist")
        if len(self.argv) < 3 or self.argv[:3] != (
            _PROBE_EXECUTABLE,
            "--kind",
            self.kind,
        ):
            raise ValueError("read-only probe argv violates its executable/flag contract")
        if len(self.argv) < 5 or self.argv[3] != "--node":
            raise ValueError("probe contract requires exactly one --node")
        node = self.argv[4]
        if node not in ("node-0", "node-1"):
            raise ValueError("probe node must be node-0 or node-1")
        extras = self.argv[5:]
        if self.kind == "roce":
            if len(extras) < 2 or len(extras) % 2:
                raise ValueError("RoCE contract requires interface flags")
            for flag, value in zip(extras[::2], extras[1::2], strict=True):
                if flag != "--interface" or not _INTERFACE.fullmatch(value):
                    raise ValueError("invalid RoCE interface contract")
        elif self.kind == "logs":
            if len(extras) != 2 or extras[0] != "--lines":
                raise ValueError("logs contract requires one --lines value")
            if not extras[1].isdigit() or not 1 <= int(extras[1]) <= 1000:
                raise ValueError("logs lines must be between 1 and 1000")
        elif self.kind == "pin_evidence":
            if (
                len(extras) != 4
                or extras[0] != "--revision"
                or not _REVISION.fullmatch(extras[1])
                or extras[2] != "--image-digest"
                or not _DIGEST.fullmatch(extras[3])
            ):
                raise ValueError("pin evidence contract requires immutable IDs")
        elif extras:
            raise ValueError(f"{self.kind} probe contract accepts no extra flags")
        if any(_FORBIDDEN_TOKEN.search(token) for token in self.argv):
            raise ValueError("forbidden read-only probe token")
        return self

    @property
    def node_ref(self) -> str:
        return self.argv[4]


class MutationCommand(_StrictModel):
    """A fixed, tokenized mutation script invocation."""

    kind: MutationKind
    argv: tuple[str, ...]

    @model_validator(mode="after")
    def validate_script(self) -> "MutationCommand":
        if not self.argv:
            raise ValueError("mutation command requires a script")
        executable = self.argv[0]
        path = PurePosixPath(executable)
        if (
            executable not in _MUTATION_EXECUTABLES[self.kind]
            or path.parent != PurePosixPath("/opt/drflex/libexec")
            or ".." in path.parts
        ):
            raise ValueError("mutation script is not on the phase allowlist")
        for token in self.argv:
            if (
                PurePosixPath(token).name in _SHELLS
                or token == "-c"
                or _FORBIDDEN_TOKEN.search(token)
            ):
                raise ValueError("forbidden mutation shell or token")
        if len(self.argv) < 3 or self.argv[1] != "--node":
            raise ValueError("mutation contract requires --node")
        if self.argv[2] not in ("node-0", "node-1"):
            raise ValueError("mutation node must be node-0 or node-1")
        extras = self.argv[3:]
        if self.kind == "fetch":
            if (
                len(extras) != 4
                or extras[0] != "--revision"
                or not _REVISION.fullmatch(extras[1])
                or extras[2] != "--image-digest"
                or not _DIGEST.fullmatch(extras[3])
            ):
                raise ValueError("fetch contract requires immutable IDs")
        elif extras:
            raise ValueError(f"{self.kind} mutation contract accepts no extra flags")
        return self

    @property
    def node_ref(self) -> str:
        return self.argv[2]


class ArchitectureProbe(_StrictEvidence):
    architecture: Literal["aarch64"]


class RoceProbe(_StrictEvidence):
    interfaces: list[str] = Field(min_length=1)
    ready: Literal[True]


class CapacityProbe(_StrictEvidence):
    available_bytes: int = Field(gt=0)


class HoldProbe(_StrictEvidence):
    active: Literal[True]


class RankPresenceProbe(_StrictEvidence):
    present: Literal[True]


class RankAbsenceProbe(_StrictEvidence):
    absent: Literal[True]


class WorkerReadinessProbe(_StrictEvidence):
    ready: Literal[True]


class RankHealthProbe(_StrictEvidence):
    healthy: Literal[True]


class ModelIdentityProbe(_StrictEvidence):
    model_id: str = Field(min_length=1)


class PinEvidenceProbe(_StrictEvidence):
    revision: str
    image_digest: str
    matches: Literal[True]


class LogsProbe(_StrictEvidence):
    entries: list[str]


type ProbeResult = (
    ArchitectureProbe
    | RoceProbe
    | CapacityProbe
    | HoldProbe
    | RankPresenceProbe
    | RankAbsenceProbe
    | WorkerReadinessProbe
    | RankHealthProbe
    | ModelIdentityProbe
    | PinEvidenceProbe
    | LogsProbe
)
_PROBE_MODELS: dict[ProbeKind, type[_StrictEvidence]] = {
    "architecture": ArchitectureProbe,
    "roce": RoceProbe,
    "disk": CapacityProbe,
    "memory": CapacityProbe,
    "hold": HoldProbe,
    "rank_presence": RankPresenceProbe,
    "rank_absence": RankAbsenceProbe,
    "worker_readiness": WorkerReadinessProbe,
    "rank_health": RankHealthProbe,
    "model_identity": ModelIdentityProbe,
    "pin_evidence": PinEvidenceProbe,
    "logs": LogsProbe,
}


def parse_probe_output(
    kind: ProbeKind,
    output: str,
    *,
    expected_model_id: str | None = None,
    expected_revision: str | None = None,
    expected_image_digest: str | None = None,
) -> ProbeResult:
    """Parse exactly one JSON line and enforce expected identities."""
    if "\x00" in output or len(output.splitlines()) != 1:
        raise ProbeError("probe output must be exactly one JSON line")
    try:
        raw = json.loads(output)
        if not isinstance(raw, dict):
            raise ProbeError("probe JSON must be an object")
        result = _PROBE_MODELS[kind].model_validate(raw)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ProbeError(f"invalid {kind} probe evidence") from exc
    if isinstance(result, ModelIdentityProbe):
        if expected_model_id is not None and result.model_id != expected_model_id:
            raise ProbeError("model identity mismatch")
    if isinstance(result, PinEvidenceProbe):
        if expected_revision is not None and result.revision != expected_revision:
            raise ProbeError("revision pin mismatch")
        if (
            expected_image_digest is not None
            and result.image_digest != expected_image_digest
        ):
            raise ProbeError("image digest pin mismatch")
    return cast(ProbeResult, result)
