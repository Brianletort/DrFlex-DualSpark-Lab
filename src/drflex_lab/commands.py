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
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
_FORBIDDEN_TOKEN = re.compile(r"[\x00-\x1f\x7f]|(?:\$\(|`|[;&|<>])")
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
        extras = self.argv[3:]
        if len(extras) % 2:
            raise ValueError("read-only probe flags require values")
        for flag, value in zip(extras[::2], extras[1::2], strict=True):
            if flag not in ("--node", "--interface", "--path"):
                raise ValueError("read-only probe flag is not on the allowlist")
            if not _SAFE_VALUE.fullmatch(value) or _FORBIDDEN_TOKEN.search(value):
                raise ValueError("forbidden read-only probe value")
        return self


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
        return self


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
