"""Fail-closed dual-rank lifecycle orchestration."""

import hashlib
import json
import os
import stat
import time
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Never, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from .commands import (
    MutationCommand,
    ProbeCommand,
    ProbeError,
    ProbeKind,
    ProbeResult,
    RoceProbe,
    parse_probe_output,
)
from .executor import (
    CommandReceipt,
    CommandRequest,
    DryRunExecutor,
    Executor,
    SubprocessExecutor,
)
from .inventory import Inventory, NodeRef
from .profiles import (
    MutationList,
    NodeMutationCommands,
    NodeProbeCommands,
    OperationPlan,
    ProbeList,
    Profile,
    load_profile_secure,
)
from .state import (
    LifecycleState,
    OperationLock,
    StateError,
    StateName,
    StateStore,
    transition_state,
)

_NODE_REFS: tuple[NodeRef, NodeRef] = ("node-0", "node-1")


class LifecycleError(RuntimeError):
    """Raised when a safety gate or lifecycle operation fails."""


class HttpProbeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    status_code: int
    body: bytes
    final_url: str
    redirected: bool


class HttpProbe(Protocol):
    def get(self, url: str, *, timeout: float) -> HttpProbeResponse:
        """Return one bounded HTTP health response."""


class UrllibHttpProbe:
    """Small production HTTP probe with a fixed response limit."""

    def get(self, url: str, *, timeout: float) -> HttpProbeResponse:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(
                self,
                request: object,
                file_pointer: object,
                code: int,
                message: str,
                headers: object,
                new_url: str,
            ) -> None:
                return None

        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(url, timeout=timeout) as response:
            body = response.read(64 * 1024 + 1)
            if len(body) > 64 * 1024:
                raise LifecycleError("HTTP health response exceeded size limit")
            final_url = response.geturl()
            return HttpProbeResponse(
                status_code=response.status,
                body=body,
                final_url=final_url,
                redirected=final_url != url,
            )


class HealthBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    model_id: str


class FetchManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str
    command_count: int


@dataclass(frozen=True)
class PlannedStep:
    phase: str
    node_ref: NodeRef | None = None
    command: ProbeCommand | MutationCommand | None = None
    http_target_model: bool | None = None


def build_execution_plan(
    profile: Profile,
    action: str,
    *,
    include_preflight: bool = True,
) -> tuple[PlannedStep, ...]:
    """Build the single ordered representation used by execution and dry-run."""
    if profile.operations is None:
        raise LifecycleError("profile has no typed operation plan")
    plan = profile.operations
    steps: list[PlannedStep] = []

    def probes(phase: str, commands: NodeProbeCommands) -> None:
        steps.extend(
            PlannedStep(phase, node, command)
            for node in _NODE_REFS
            for command in commands[node]
        )

    def mutations(phase: str, commands: NodeMutationCommands) -> None:
        steps.extend(
            PlannedStep(phase, node, command)
            for node in _NODE_REFS
            for command in commands[node]
        )

    if action == "preflight" or (
        include_preflight and action in ("activate", "stop", "rollback")
    ):
        assert plan.preflight is not None
        steps.append(PlannedStep("gate: automatic full preflight"))
        probes("preflight", plan.preflight)
        steps.append(PlannedStep("preflight-http", http_target_model=False))
        if action == "preflight":
            return tuple(steps)

    lifecycle_action = "activate" if action == "rollback" else action
    if lifecycle_action == "fetch":
        assert plan.fetch_before and plan.fetch and plan.fetch_after
        steps.append(PlannedStep("gate: immutable qualified/promoted profile"))
        probes("pin-before", plan.fetch_before)
        mutations("fetch", plan.fetch)
        probes("pin-after", plan.fetch_after)
    elif lifecycle_action == "stop":
        assert plan.hold and plan.stop and plan.rank_absence
        steps.append(PlannedStep("gate: fresh matching preflight receipt"))
        probes("hold-before-stop", plan.hold)
        mutations("stop", plan.stop)
        probes("rank-absence", plan.rank_absence)
        probes("hold-after-stop", plan.hold)
    elif lifecycle_action == "activate":
        assert plan.status and plan.logs and plan.hold
        assert plan.stop and plan.rank_absence
        assert plan.start_worker and plan.worker_readiness
        assert plan.start_leader and plan.rank_health and plan.model_identity
        steps.append(PlannedStep("gate: fresh matching preflight receipt"))
        probes("capture-status", plan.status)
        probes("capture-logs", plan.logs)
        probes("hold-before-stop", plan.hold)
        mutations("stop", plan.stop)
        probes("rank-absence", plan.rank_absence)
        probes("hold-after-stop", plan.hold)
        worker = profile.launch.rank_0.node_ref
        leader = profile.launch.rank_1.node_ref
        steps.extend(
            PlannedStep("start-worker", worker, command)
            for command in plan.start_worker
        )
        steps.extend(
            PlannedStep("worker-ready", worker, command)
            for command in plan.worker_readiness
        )
        probes("hold-after-worker", plan.hold)
        steps.extend(
            PlannedStep("start-leader", leader, command)
            for command in plan.start_leader
        )
        probes("hold-after-leader", plan.hold)
        steps.append(PlannedStep("activation-http", http_target_model=True))
        probes("rank-health", plan.rank_health)
        steps.extend(
            PlannedStep("model-identity", leader, command)
            for command in plan.model_identity
        )
        probes("hold-final", plan.hold)
    else:
        raise LifecycleError(f"unsupported operation action: {action}")
    return tuple(steps)


def profile_digest(profile: Profile) -> str:
    payload = json.dumps(profile.model_dump(mode="json"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


class Orchestrator:
    """Execute typed profile operations through persisted legal transitions."""

    def __init__(
        self,
        inventory: Inventory,
        profile: Profile,
        *,
        executor: Executor | None = None,
        http_probe: HttpProbe | None = None,
        profile_ref: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.inventory = inventory
        self.profile = profile
        self.profile_path = self._canonical_profile_path(profile_ref)
        self.state_store = StateStore(
            inventory.state_directory,
            expected_identity=inventory.state_directory_identity,
        )
        self._artifact_directory_fd: int | None = os.open(
            inventory.artifact_directory,
            os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0),
        )
        artifact_metadata = os.fstat(self._artifact_directory_fd)
        if (
            not stat.S_ISDIR(artifact_metadata.st_mode)
            or (artifact_metadata.st_dev, artifact_metadata.st_ino)
            != inventory.artifact_directory_identity
        ):
            os.close(self._artifact_directory_fd)
            self._artifact_directory_fd = None
            raise LifecycleError("artifact directory identity changed")
        self.executor = executor or SubprocessExecutor(
            ssh_executable=inventory.ssh_executable,
            connect_timeout=inventory.connection_timeout_seconds,
            command_timeout=inventory.command_timeout_seconds,
            sensitive_values=inventory.sensitive_values,
            artifact_directory=inventory.artifact_directory,
            artifact_directory_identity=inventory.artifact_directory_identity,
        )
        self.http_probe = http_probe or UrllibHttpProbe()
        self.clock = clock or (lambda: datetime.now(UTC))
        self.sleeper = sleeper
        self._receipts: list[dict[str, object]] = []
        self._current: LifecycleState | None = None
        self._mutation_started = False

    def __del__(self) -> None:
        descriptor = getattr(self, "_artifact_directory_fd", None)
        if descriptor is not None:
            os.close(descriptor)
            self._artifact_directory_fd = None

    def _canonical_profile_path(self, profile_ref: str | Path | None) -> Path:
        root = self.inventory.allowed_profile_root.resolve(strict=False)
        candidate = Path(profile_ref) if profile_ref is not None else root / "profile.yaml"
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_symlink():
            raise LifecycleError("profile path must not be a symlink")
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(root):
            raise LifecycleError("profile path is outside the allowed profile root")
        return resolved

    def _plan(self, *, immutable: bool = False) -> OperationPlan:
        if immutable and self.profile.status == "draft":
            raise LifecycleError("draft profiles cannot be executed")
        if self.profile.operations is None:
            raise LifecycleError("profile has no typed operation plan")
        return self.profile.operations

    def _verify_profile_file(self) -> None:
        loaded = load_profile_secure(
            self.profile_path, self.inventory.allowed_profile_root
        )
        if profile_digest(loaded) != profile_digest(self.profile):
            raise LifecycleError("profile content changed or does not match loaded profile")

    def _request(self, node_ref: NodeRef, argv: tuple[str, ...]) -> CommandRequest:
        return CommandRequest(
            node_ref=node_ref,
            target=self.inventory.nodes[node_ref].ssh_target,
            argv=argv,
        )

    def _record(self, receipt: CommandReceipt) -> None:
        self._receipts.append(receipt.model_dump(mode="json"))

    def _run_probe(
        self,
        node_ref: NodeRef,
        command: ProbeCommand,
        *,
        expected_model_id: str | None = None,
        pin_evidence: bool = False,
    ) -> ProbeResult:
        receipt = self.executor.run_remote(self._request(node_ref, command.argv))
        self._record(receipt)
        if not receipt.succeeded:
            raise LifecycleError(f"{command.kind} probe failed on {node_ref}")
        try:
            return parse_probe_output(
                command.kind,
                receipt.stdout,
                expected_model_id=expected_model_id,
                expected_revision=(
                    self.profile.model.revision
                    if pin_evidence or command.kind == "pin_evidence"
                    else None
                ),
                expected_image_digest=(
                    self.profile.runtime.image_digest
                    if pin_evidence or command.kind == "pin_evidence"
                    else None
                ),
            )
        except ProbeError as exc:
            raise LifecycleError(f"invalid {command.kind} evidence on {node_ref}") from exc

    def _run_probe_list(
        self,
        node_ref: NodeRef,
        commands: ProbeList,
        *,
        expected_model_id: str | None = None,
        pin_evidence: bool = False,
    ) -> list[tuple[ProbeKind, ProbeResult]]:
        return [
            (
                command.kind,
                self._run_probe(
                    node_ref,
                    command,
                    expected_model_id=expected_model_id,
                    pin_evidence=pin_evidence,
                ),
            )
            for command in commands
        ]

    def _run_probe_nodes(
        self,
        commands: NodeProbeCommands,
        *,
        expected_model_id: str | None = None,
        pin_evidence: bool = False,
    ) -> dict[NodeRef, list[tuple[ProbeKind, ProbeResult]]]:
        return {
            node_ref: self._run_probe_list(
                node_ref,
                commands[node_ref],
                expected_model_id=expected_model_id,
                pin_evidence=pin_evidence,
            )
            for node_ref in _NODE_REFS
        }

    def _run_mutation_list(
        self, node_ref: NodeRef, commands: MutationList, *, label: str
    ) -> None:
        for command in commands:
            receipt = self.executor.run_remote(self._request(node_ref, command.argv))
            self._record(receipt)
            if not receipt.succeeded:
                raise LifecycleError(f"{label} failed on {node_ref}")

    def _run_mutation_nodes(
        self, commands: NodeMutationCommands, *, label: str
    ) -> None:
        for node_ref in _NODE_REFS:
            self._run_mutation_list(node_ref, commands[node_ref], label=label)

    def _persist(self, state: LifecycleState) -> LifecycleState:
        persisted = state.model_copy(update={"receipts": tuple(self._receipts)})
        self.state_store.write(persisted)
        self._current = persisted
        return persisted

    def _transition(self, target: StateName) -> LifecycleState:
        if self._current is None:
            raise StateError("lifecycle state was not initialized")
        return self._persist(transition_state(self._current, target))

    def _check_hold(self, plan: OperationPlan) -> None:
        if plan.hold is None:
            raise LifecycleError("typed hold probes are missing")
        self._run_probe_nodes(plan.hold)

    def _probe_api(self, *, require_target_model: bool) -> dict[str, object]:
        url = self.inventory.api_base_url.rstrip("/") + self.profile.health.endpoint
        response = self.http_probe.get(
            url, timeout=self.inventory.command_timeout_seconds
        )
        if response.redirected or response.final_url != url:
            raise LifecycleError("HTTP redirect or final URL mismatch")
        if response.status_code != self.profile.health.expected_status:
            raise LifecycleError("HTTP status mismatch")
        try:
            body = HealthBody.model_validate_json(response.body)
        except ValidationError as exc:
            raise LifecycleError("HTTP health body schema mismatch") from exc
        if (
            require_target_model
            and body.model_id != self.profile.health.served_model_name
        ):
            raise LifecycleError("HTTP served model identity mismatch")
        self._receipts.append(
            {
                "kind": "http_health" if require_target_model else "http_preflight",
                "status_code": response.status_code,
                "model_id_match": (
                    body.model_id == self.profile.health.served_model_name
                    if require_target_model
                    else None
                ),
            }
        )
        return {
            "status_code": response.status_code,
            "current_model_id": body.model_id,
            "final_url_match": True,
        }

    def _best_effort_failed(self, exc: BaseException) -> None:
        if not self._mutation_started or self._current is None:
            return
        try:
            if self._current.state != "failed":
                failed = transition_state(self._current, "failed").model_copy(
                    update={
                        "failure": self._safe_error(exc),
                        "hold_preserved": True,
                    }
                )
                self._persist(failed)
        except BaseException:
            pass

    def _raise_failure(self, exc: BaseException) -> Never:
        self._best_effort_failed(exc)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise exc
        if isinstance(exc, LifecycleError):
            raise exc
        raise LifecycleError(f"operation failed: {self._safe_error(exc)}") from exc

    def _safe_error(self, exc: BaseException) -> str:
        message = f"{type(exc).__name__}: {exc}"
        values: set[str] = set(self.inventory.sensitive_values)
        for value in tuple(values):
            if "@" in value:
                values.update(value.rsplit("@", 1))
        for value in sorted(values, key=len, reverse=True):
            message = message.replace(value, "[REDACTED]")
        return message

    def preflight(self) -> LifecycleState:
        """Run strict read-only probes and persist a short-lived receipt."""
        operation_id = uuid.uuid4().hex
        with OperationLock(
            self.inventory.state_directory / "operation.lock",
            operation_id=operation_id,
            expected_directory_identity=self.inventory.state_directory_identity,
        ):
            return self._preflight_locked()

    def _preflight_locked(self) -> LifecycleState:
        plan = self._plan()
        assert plan.preflight is not None
        self._verify_profile_file()
        current = self.state_store.read()
        if current is not None and current.state in (
            "stopping",
            "starting_worker",
            "starting_leader",
            "verifying",
            "failed",
        ):
            raise LifecycleError(
                f"explicit operator recovery required from {current.state} state"
            )
        revision = current.revision + 1 if current is not None else 0
        rollback_profile = current.rollback_profile if current is not None else None
        rollback_digest = (
            current.rollback_profile_digest if current is not None else None
        )
        if current is not None and current.state == "healthy":
            rollback_profile = current.active_profile
            rollback_digest = current.active_profile_digest
        initial = LifecycleState.new(
            state="idle",
            target_profile=str(self.profile_path),
            target_profile_digest=profile_digest(self.profile),
            inventory_digest=self.inventory.digest,
            rollback_profile=rollback_profile,
            rollback_profile_digest=rollback_digest,
        ).model_copy(update={"revision": revision})
        self._current = self._persist(initial)
        try:
            results: dict[NodeRef, list[tuple[ProbeKind, ProbeResult]]] = {
                node: [] for node in _NODE_REFS
            }
            api_evidence: dict[str, object] | None = None
            for step in build_execution_plan(self.profile, "preflight"):
                if isinstance(step.command, ProbeCommand):
                    assert step.node_ref is not None
                    result = self._run_probe(step.node_ref, step.command)
                    results[step.node_ref].append((step.command.kind, result))
                elif step.http_target_model is False:
                    api_evidence = self._probe_api(require_target_model=False)
            if api_evidence is None:
                raise LifecycleError("preflight HTTP step is missing")
            for node_ref, evidence in results.items():
                roce = next(result for kind, result in evidence if kind == "roce")
                assert isinstance(roce, RoceProbe)
                if set(roce.interfaces) != set(
                    self.inventory.nodes[node_ref].roce_interfaces
                ):
                    raise LifecycleError(f"RoCE interface mismatch on {node_ref}")
            assert self._current is not None
            preflighted = transition_state(self._current, "preflighted").model_copy(
                update={
                    "hold_confirmed": True,
                    "preflight_expires_at": self.clock()
                    + timedelta(seconds=self.inventory.preflight_ttl_seconds),
                    "preflight_evidence": {
                        **self._evidence_dump(results),
                        "api": api_evidence,
                    },
                }
            )
            return self._persist(preflighted)
        except BaseException as exc:
            if self._current is not None and self._current.state == "idle":
                try:
                    failed = transition_state(self._current, "failed").model_copy(
                        update={
                            "failure": self._safe_error(exc),
                            "hold_preserved": True,
                        }
                    )
                    self._persist(failed)
                except BaseException:
                    pass
            self._raise_failure(exc)

    def _consume_preflight(self) -> LifecycleState:
        self._verify_profile_file()
        current = self.state_store.read()
        if current is not None:
            self._current = current
            self._receipts = list(current.receipts)
        if (
            current is None
            or current.state != "preflighted"
            or current.target_profile != str(self.profile_path)
            or current.target_profile_digest != profile_digest(self.profile)
            or current.inventory_digest != self.inventory.digest
            or not current.hold_confirmed
            or current.preflight_expires_at is None
            or current.preflight_expires_at <= self.clock()
        ):
            raise LifecycleError(
                "fresh matching profile/inventory preflight receipt is required"
            )
        return current

    def fetch(self, *, execute: bool) -> FetchManifest | None:
        """Fetch immutable content and durably record exact pre/post pin evidence."""
        plan = self._plan(immutable=True)
        if not execute:
            return None
        assert plan.fetch_before is not None
        assert plan.fetch is not None
        assert plan.fetch_after is not None
        receipt_id = uuid.uuid4().hex
        with OperationLock(
            self.inventory.state_directory / "operation.lock",
            operation_id=receipt_id,
            expected_directory_identity=self.inventory.state_directory_identity,
        ):
            mutation_started = False
            try:
                before = self._run_probe_nodes(plan.fetch_before, pin_evidence=True)
                mutation_started = True
                self._run_mutation_nodes(plan.fetch, label="fetch")
                after = self._run_probe_nodes(plan.fetch_after, pin_evidence=True)
                self._write_manifest(
                    receipt_id,
                    "fetch",
                    outcome="completed",
                    evidence={
                        "before": self._evidence_dump(before),
                        "after": self._evidence_dump(after),
                    },
                )
            except BaseException as exc:
                try:
                    self._write_manifest(
                        receipt_id,
                        "fetch",
                        outcome="failed",
                        evidence={
                            "mutation_started": mutation_started,
                            "error_type": type(exc).__name__,
                        },
                    )
                except BaseException:
                    pass
                raise
        return FetchManifest(receipt_id=receipt_id, command_count=len(self._receipts))

    @staticmethod
    def _evidence_dump(
        evidence: dict[NodeRef, list[tuple[ProbeKind, ProbeResult]]],
    ) -> dict[str, list[dict[str, object]]]:
        return {
            node: [
                {"kind": kind, "value": result.model_dump(mode="json")}
                for kind, result in results
            ]
            for node, results in evidence.items()
        }

    def _write_manifest(
        self,
        receipt_id: str,
        operation: str,
        *,
        outcome: str = "completed",
        evidence: dict[str, object] | None = None,
    ) -> None:
        final_name = f"{receipt_id}.manifest.json"
        temporary_name = f".{final_name}.{uuid.uuid4().hex}.tmp"
        descriptor = -1
        try:
            descriptor = os.open(
                temporary_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
                dir_fd=self._artifact_directory_fd,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                descriptor = -1
                json.dump(
                    {
                        "schema_version": "1",
                        "receipt_id": receipt_id,
                        "operation": operation,
                        "outcome": outcome,
                        "profile_digest": profile_digest(self.profile),
                        "inventory_digest": self.inventory.digest,
                        "evidence": evidence or {},
                        "receipts": self._receipts,
                    },
                    stream,
                    sort_keys=True,
                )
                stream.flush()
                os.fsync(stream.fileno())
            artifact_directory_fd = self._artifact_directory_fd
            if artifact_directory_fd is None:
                raise LifecycleError("artifact directory handle is closed")
            os.replace(
                temporary_name,
                final_name,
                src_dir_fd=artifact_directory_fd,
                dst_dir_fd=artifact_directory_fd,
            )
            os.fsync(artifact_directory_fd)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            if self._artifact_directory_fd is not None:
                try:
                    os.unlink(
                        temporary_name,
                        dir_fd=self._artifact_directory_fd,
                    )
                except FileNotFoundError:
                    pass

    def activate(self, *, execute: bool) -> LifecycleState:
        """Consume preflight and perform worker-first activation."""
        self._plan(immutable=True)
        if not execute:
            return LifecycleState.new(state="idle")
        operation_id = uuid.uuid4().hex
        with OperationLock(
            self.inventory.state_directory / "operation.lock",
            operation_id=operation_id,
            expected_directory_identity=self.inventory.state_directory_identity,
        ):
            return self._activate_locked()

    def _activate_locked(self) -> LifecycleState:
        try:
            self._mutation_started = True
            self._consume_preflight()
            assert self._current is not None
            for step in build_execution_plan(
                self.profile,
                "activate",
                include_preflight=False,
            ):
                if step.phase == "stop" and self._current.state == "preflighted":
                    self._transition("stopping")
                elif step.phase == "start-worker" and self._current.state == "stopping":
                    self._transition("stopped")
                    self._transition("starting_worker")
                elif (
                    step.phase == "start-leader"
                    and self._current.state == "starting_worker"
                ):
                    self._transition("starting_leader")
                elif (
                    step.phase == "activation-http"
                    and self._current.state == "starting_leader"
                ):
                    self._transition("verifying")
                if isinstance(step.command, ProbeCommand):
                    assert step.node_ref is not None
                    self._run_probe(
                        step.node_ref,
                        step.command,
                        expected_model_id=(
                            self.profile.health.served_model_name
                            if step.phase == "model-identity"
                            else None
                        ),
                    )
                elif isinstance(step.command, MutationCommand):
                    assert step.node_ref is not None
                    receipt = self.executor.run_remote(
                        self._request(step.node_ref, step.command.argv)
                    )
                    self._record(receipt)
                    if not receipt.succeeded:
                        label = (
                            "worker start"
                            if step.phase == "start-worker"
                            else step.phase.replace("-", " ")
                        )
                        raise LifecycleError(f"{label} failed on {step.node_ref}")
                elif step.http_target_model is True:
                    self._poll_health()
            assert self._current is not None
            healthy = transition_state(self._current, "healthy").model_copy(
                update={
                    "active_profile": str(self.profile_path),
                    "active_profile_digest": profile_digest(self.profile),
                }
            )
            self._write_manifest(self._current.operation_id, "activate")
            return self._persist(healthy)
        except BaseException as exc:
            if self._current is not None:
                try:
                    self._write_manifest(
                        self._current.operation_id,
                        "activate",
                        outcome="failed",
                        evidence={"error_type": type(exc).__name__},
                    )
                except BaseException:
                    pass
            self._raise_failure(exc)

    def _poll_health(self) -> None:
        endpoint = self.profile.health.endpoint
        url = self.inventory.api_base_url.rstrip("/") + endpoint
        expected_model = self.profile.health.served_model_name
        last_error: BaseException = LifecycleError("health was not attempted")
        for attempt in range(self.inventory.health_poll_attempts):
            try:
                response = self.http_probe.get(
                    url, timeout=self.inventory.command_timeout_seconds
                )
                if response.redirected or response.final_url != url:
                    raise LifecycleError("HTTP redirect or final URL mismatch")
                if response.status_code != self.profile.health.expected_status:
                    raise LifecycleError("HTTP health status mismatch")
                body = HealthBody.model_validate_json(response.body)
                if body.model_id != expected_model:
                    raise LifecycleError("HTTP served model identity mismatch")
                self._receipts.append(
                    {
                        "kind": "http_health",
                        "status_code": response.status_code,
                        "model_id_match": True,
                    }
                )
                return
            except (OSError, ValueError, ValidationError, LifecycleError) as exc:
                last_error = exc
                if attempt + 1 < self.inventory.health_poll_attempts:
                    self.sleeper(self.inventory.health_poll_interval_seconds)
        raise LifecycleError(f"bounded HTTP health polling failed: {last_error}")

    def stop(self, *, execute: bool) -> LifecycleState:
        """Consume preflight, recheck hold, and stop both ranks."""
        self._plan()
        if not execute:
            return LifecycleState.new(state="idle")
        operation_id = uuid.uuid4().hex
        with OperationLock(
            self.inventory.state_directory / "operation.lock",
            operation_id=operation_id,
            expected_directory_identity=self.inventory.state_directory_identity,
        ):
            try:
                self._mutation_started = True
                self._consume_preflight()
                assert self._current is not None
                for step in build_execution_plan(
                    self.profile,
                    "stop",
                    include_preflight=False,
                ):
                    if step.phase == "stop" and self._current.state == "preflighted":
                        self._transition("stopping")
                    if isinstance(step.command, ProbeCommand):
                        assert step.node_ref is not None
                        self._run_probe(step.node_ref, step.command)
                    elif isinstance(step.command, MutationCommand):
                        assert step.node_ref is not None
                        receipt = self.executor.run_remote(
                            self._request(step.node_ref, step.command.argv)
                        )
                        self._record(receipt)
                        if not receipt.succeeded:
                            raise LifecycleError(
                                f"{step.phase} failed on {step.node_ref}"
                            )
                return self._transition("stopped")
            except BaseException as exc:
                self._raise_failure(exc)

    def status(self) -> tuple[dict[str, object], ...]:
        plan = self._plan()
        assert plan.status is not None
        self._run_probe_nodes(plan.status)
        return tuple(self._receipts)

    def logs(self, rank: NodeRef | None = None) -> tuple[dict[str, object], ...]:
        plan = self._plan()
        assert plan.logs is not None
        if rank is None:
            self._run_probe_nodes(plan.logs)
        else:
            self._run_probe_list(rank, plan.logs[rank])
        return tuple(self._receipts)

    def rollback(
        self,
        *,
        execute: bool,
        profile_loader: Callable[[Path], Profile],
    ) -> LifecycleState:
        """Resolve an unchanged canonical rollback profile and activate it."""
        if not execute:
            return LifecycleState.new(state="idle")
        with OperationLock(
            self.inventory.state_directory / "operation.lock",
            operation_id=uuid.uuid4().hex,
            expected_directory_identity=self.inventory.state_directory_identity,
        ):
            source = self.state_store.read()
            if source is None or source.rollback_profile is None:
                raise LifecycleError("no last known healthy rollback target")
            if source.inventory_digest != self.inventory.digest:
                raise LifecycleError("rollback inventory identity changed")
            path = Path(source.rollback_profile)
            if path.is_symlink() or not path.is_absolute():
                raise LifecycleError("rollback target path is unsafe")
            target = profile_loader(path)
            if target.status == "draft":
                raise LifecycleError("draft rollback target is forbidden")
            if source.rollback_profile_digest != profile_digest(target):
                raise LifecycleError("rollback target changed since it was healthy")
            unchanged = self.state_store.read()
            source_identity = (
                source.revision,
                source.run_id,
                source.active_profile,
                source.active_profile_digest,
                source.rollback_profile,
                source.rollback_profile_digest,
                source.inventory_digest,
            )
            if unchanged is None or (
                unchanged.revision,
                unchanged.run_id,
                unchanged.active_profile,
                unchanged.active_profile_digest,
                unchanged.rollback_profile,
                unchanged.rollback_profile_digest,
                unchanged.inventory_digest,
            ) != source_identity:
                raise LifecycleError("rollback source state changed during resolution")
            rollback = Orchestrator(
                self.inventory,
                target,
                executor=self.executor,
                http_probe=self.http_probe,
                profile_ref=path,
                clock=self.clock,
                sleeper=self.sleeper,
            )
            rollback._preflight_locked()
            rollback._plan(immutable=True)
            return rollback._activate_locked()


def ordered_plan(profile: Profile, action: str) -> tuple[str, ...]:
    """Render the same ordered representation consumed by execution."""
    dry = DryRunExecutor()
    lines: list[str] = []
    for step in build_execution_plan(profile, action):
        if step.command is not None:
            assert step.node_ref is not None
            label = (
                f"hold-check:{step.phase}"
                if step.phase.startswith("hold-")
                else step.phase
            )
            lines.append(_dry_line(dry, step.node_ref, step.command.argv, label))
        elif step.http_target_model is False:
            lines.append("gate: preflight HTTP current-status/model request")
        elif step.http_target_model is True:
            lines.append("gate: bounded exact HTTP status/model health polling")
        else:
            lines.append(step.phase)
    return tuple(lines)


def _dry_line(
    executor: DryRunExecutor,
    node_ref: NodeRef,
    argv: tuple[str, ...],
    label: str,
) -> str:
    receipt = executor.run_remote(CommandRequest(node_ref=node_ref, argv=argv))
    return (
        f"{label} {node_ref} argv={json.dumps(list(argv))} "
        f"fingerprint={receipt.argv_fingerprint}"
    )
