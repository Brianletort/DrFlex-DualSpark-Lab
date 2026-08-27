"""Fail-closed dual-rank lifecycle orchestration."""

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Never

from .executor import (
    CommandReceipt,
    CommandRequest,
    DryRunExecutor,
    Executor,
    SubprocessExecutor,
)
from .inventory import Inventory, NodeRef
from .profiles import CommandList, NodeCommands, OperationPlan, Profile
from .state import (
    LifecycleState,
    OperationLock,
    StateError,
    StateName,
    StateStore,
    transition_state,
)


class LifecycleError(RuntimeError):
    """Raised when a safety gate or lifecycle command fails."""


_NODE_REFS: tuple[NodeRef, NodeRef] = ("node-0", "node-1")


def profile_digest(profile: Profile) -> str:
    payload = json.dumps(profile.model_dump(mode="json"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


class Orchestrator:
    """Execute a profile plan through explicit fail-closed state transitions."""

    def __init__(
        self,
        inventory: Inventory,
        profile: Profile,
        *,
        executor: Executor | None = None,
        profile_ref: str = "profile.yaml",
    ) -> None:
        self.inventory = inventory
        self.profile = profile
        self.profile_ref = profile_ref
        self.state_store = StateStore(inventory.state_directory)
        self.executor = executor or SubprocessExecutor(
            ssh_executable=inventory.ssh_executable,
            connect_timeout=inventory.connection_timeout_seconds,
            command_timeout=inventory.command_timeout_seconds,
            sensitive_values=inventory.sensitive_values,
            artifact_directory=inventory.artifact_directory,
        )
        self._receipts: list[CommandReceipt] = []
        self._current: LifecycleState | None = None

    def _plan(self, *, immutable: bool = False) -> OperationPlan:
        if immutable and self.profile.status == "draft":
            raise LifecycleError("draft profiles cannot be executed")
        if self.profile.operations is None:
            raise LifecycleError("profile has no operation plan")
        return self.profile.operations

    def _request(self, node_ref: NodeRef, argv: tuple[str, ...]) -> CommandRequest:
        return CommandRequest(
            node_ref=node_ref,
            target=self.inventory.nodes[node_ref].ssh_target,
            argv=argv,
        )

    def _run_commands(
        self, node_ref: NodeRef, commands: CommandList, *, label: str
    ) -> list[CommandReceipt]:
        receipts: list[CommandReceipt] = []
        for argv in commands:
            receipt = self.executor.run_remote(self._request(node_ref, argv))
            receipts.append(receipt)
            self._receipts.append(receipt)
            if not receipt.succeeded:
                raise LifecycleError(f"{label} failed on {node_ref}")
        return receipts

    def _run_nodes(self, commands: NodeCommands, *, label: str) -> list[CommandReceipt]:
        receipts: list[CommandReceipt] = []
        for node_ref in ("node-0", "node-1"):
            receipts.extend(self._run_commands(node_ref, commands[node_ref], label=label))
        return receipts

    def _new_state(self, state: StateName) -> LifecycleState:
        previous = self.state_store.read()
        revision = previous.revision + 1 if previous is not None else 0
        rollback_profile = None
        rollback_digest = None
        if previous is not None:
            if previous.state == "healthy" and previous.active_profile is not None:
                rollback_profile = previous.active_profile
                rollback_digest = previous.active_profile_digest
            else:
                rollback_profile = previous.rollback_profile
                rollback_digest = previous.rollback_profile_digest
        created = LifecycleState.new(
            state=state,
            target_profile=self.profile_ref,
            rollback_profile=rollback_profile,
            rollback_profile_digest=rollback_digest,
        )
        return created.model_copy(update={"revision": revision})

    def _persist(self, state: LifecycleState) -> LifecycleState:
        with_receipts = state.model_copy(
            update={
                "receipts": tuple(receipt.model_dump(mode="json") for receipt in self._receipts)
            }
        )
        self.state_store.write(with_receipts)
        self._current = with_receipts
        return with_receipts

    def _transition(self, target: StateName) -> LifecycleState:
        if self._current is None:
            raise StateError("lifecycle state was not initialized")
        return self._persist(transition_state(self._current, target))

    def _fail(self, message: str) -> Never:
        if self._current is not None and self._current.state not in ("healthy", "failed"):
            failed = transition_state(self._current, "failed").model_copy(
                update={"failure": message, "hold_preserved": True}
            )
            self._persist(failed)
        raise LifecycleError(message)

    def preflight(self) -> LifecycleState:
        """Run the complete read-only preflight plan and persist its receipt."""
        plan = self._plan()
        assert plan.preflight is not None
        operation_id = LifecycleState.new(state="idle").operation_id
        with OperationLock(
            self.inventory.state_directory / "operation.lock", operation_id=operation_id
        ):
            self._current = self._persist(self._new_state("idle"))
            try:
                for node_ref in ("node-0", "node-1"):
                    receipts = self._run_commands(
                        node_ref, plan.preflight[node_ref], label="preflight"
                    )
                    if len(receipts) < 7:
                        self._fail("preflight operation plan omitted required checks")
                    outputs = [receipt.stdout for receipt in receipts]
                    if self.inventory.expected_architecture not in outputs[0]:
                        self._fail("preflight architecture check was not parseable")
                    interfaces = self.inventory.nodes[node_ref].roce_interfaces
                    if not all(interface in outputs[1] for interface in interfaces):
                        self._fail("preflight RoCE interface check was not parseable")
                    if re.search(r"\b[1-9]\d*\b", outputs[2]) is None:
                        self._fail("preflight disk capacity was not parseable")
                    if re.search(r"\b[1-9]\d*\b", outputs[3]) is None:
                        self._fail("preflight memory capacity was not parseable")
                    if not any(
                        marker in outputs[4].lower() for marker in ("active", "present")
                    ):
                        self._fail("preflight hold check did not confirm an active hold")
                    if not any(
                        marker in outputs[5].lower()
                        for marker in ("reachable", "open", "ok")
                    ):
                        self._fail("preflight ports or health endpoint were not reachable")
                    if not outputs[6].strip():
                        self._fail("preflight rank or model identity was not parseable")
                assert self._current is not None
                preflighted = transition_state(self._current, "preflighted").model_copy(
                    update={
                        "target_profile_digest": profile_digest(self.profile),
                        "hold_confirmed": True,
                    }
                )
                return self._persist(preflighted)
            except LifecycleError as exc:
                self._fail(str(exc))

    def fetch(self, *, execute: bool) -> tuple[CommandReceipt, ...]:
        """Fetch immutable content without stopping either rank."""
        plan = self._plan(immutable=True)
        if not execute:
            return ()
        assert plan.fetch is not None
        operation_id = LifecycleState.new(state="idle").operation_id
        with OperationLock(
            self.inventory.state_directory / "operation.lock", operation_id=operation_id
        ):
            for node_ref in ("node-0", "node-1"):
                receipts = self._run_commands(
                    node_ref,
                    plan.fetch[node_ref],
                    label="fetch verification or transfer",
                )
                pins = (self.profile.model.revision, self.profile.runtime.image_digest)
                if len(receipts) < 3 or any(
                    not all(pin in receipt.stdout for pin in pins)
                    for receipt in (receipts[0], receipts[-1])
                ):
                    raise LifecycleError(
                        f"fetch verification did not prove immutable pins on {node_ref}"
                    )
        return tuple(self._receipts)

    def activate(
        self,
        *,
        execute: bool,
        preflight_ok: bool | None = None,
        hold_active: bool,
    ) -> LifecycleState:
        """Stop both ranks, then start worker and leader behind all safety gates."""
        plan = self._plan(immutable=True)
        if not execute:
            return LifecycleState.new(state="idle")
        if preflight_ok is False:
            raise LifecycleError("successful compatible preflight receipt is required")
        previous = self.state_store.read()
        compatible = (
            previous is not None
            and previous.state == "preflighted"
            and previous.target_profile == self.profile_ref
            and previous.target_profile_digest == profile_digest(self.profile)
            and previous.hold_confirmed
        )
        if not compatible:
            raise LifecycleError("successful compatible preflight receipt is required")
        if not hold_active:
            raise LifecycleError("active remote HA hold is required")

        operation_id = LifecycleState.new(state="idle").operation_id
        with OperationLock(
            self.inventory.state_directory / "operation.lock", operation_id=operation_id
        ):
            self._current = self._persist(self._new_state("preflighted"))
            try:
                assert plan.status is not None
                assert plan.logs is not None
                assert plan.stop is not None
                assert plan.rank_absence is not None
                assert plan.start_worker is not None
                assert plan.worker_check is not None
                assert plan.start_leader is not None
                assert plan.health_check is not None
                assert plan.rank_health is not None
                self._run_nodes(plan.status, label="status capture")
                self._run_nodes(plan.logs, label="log capture")
                self._transition("stopping")
                self._run_nodes(plan.stop, label="stop")
                self._run_nodes(plan.rank_absence, label="incomplete stop")
                self._transition("stopped")
                self._transition("starting_worker")
                worker_ref = self.profile.launch.rank_0.node_ref
                self._run_commands(worker_ref, plan.start_worker, label="worker start")
                self._run_commands(worker_ref, plan.worker_check, label="worker verification")
                self._transition("starting_leader")
                leader_ref = self.profile.launch.rank_1.node_ref
                self._run_commands(leader_ref, plan.start_leader, label="leader start")
                self._transition("verifying")
                health = self._run_commands(
                    leader_ref, plan.health_check, label="model health verification"
                )
                expected = plan.expected_served_model_id or ""
                if expected and not any(expected in receipt.stdout for receipt in health):
                    self._fail("model identity mismatch")
                self._run_nodes(plan.rank_health, label="rank health verification")
                assert self._current is not None
                healthy = transition_state(self._current, "healthy").model_copy(
                    update={
                        "active_profile": self.profile_ref,
                        "active_profile_digest": profile_digest(self.profile),
                    }
                )
                return self._persist(healthy)
            except LifecycleError as exc:
                self._fail(str(exc))

    def stop(self, *, execute: bool, hold_active: bool) -> LifecycleState:
        """Stop both ranks only while the HA hold is active."""
        plan = self._plan()
        if not execute:
            return LifecycleState.new(state="idle")
        if not hold_active:
            raise LifecycleError("active remote HA hold is required")
        previous = self.state_store.read()
        compatible = (
            previous is not None
            and previous.state == "preflighted"
            and previous.target_profile == self.profile_ref
            and previous.target_profile_digest == profile_digest(self.profile)
            and previous.hold_confirmed
        )
        if not compatible:
            raise LifecycleError("successful compatible preflight receipt is required")
        assert plan.stop is not None
        assert plan.rank_absence is not None
        operation_id = LifecycleState.new(state="idle").operation_id
        with OperationLock(
            self.inventory.state_directory / "operation.lock", operation_id=operation_id
        ):
            self._current = self._persist(self._new_state("preflighted"))
            try:
                self._transition("stopping")
                self._run_nodes(plan.stop, label="stop")
                self._run_nodes(plan.rank_absence, label="partial stop")
                return self._transition("stopped")
            except LifecycleError as exc:
                self._fail(str(exc))

    def status(self) -> tuple[CommandReceipt, ...]:
        plan = self._plan()
        assert plan.status is not None
        self._run_nodes(plan.status, label="status")
        return tuple(self._receipts)

    def logs(self, rank: NodeRef | None = None) -> tuple[CommandReceipt, ...]:
        plan = self._plan()
        assert plan.logs is not None
        if rank is None:
            self._run_nodes(plan.logs, label="logs")
        else:
            self._run_commands(rank, plan.logs[rank], label="logs")
        return tuple(self._receipts)

    def rollback(
        self,
        *,
        execute: bool,
        profile_loader: Callable[[Path], Profile],
        hold_active: bool = True,
    ) -> LifecycleState:
        """Resolve an unchanged healthy profile and activate it through the same gates."""
        if not execute:
            return LifecycleState.new(state="idle")
        current = self.state_store.read()
        if current is None or current.rollback_profile is None:
            raise LifecycleError("no last known healthy rollback target")
        target_path = Path(current.rollback_profile)
        target = profile_loader(target_path)
        if target.status == "draft":
            raise LifecycleError("draft rollback target is forbidden")
        if current.rollback_profile_digest != profile_digest(target):
            raise LifecycleError("rollback target changed since it was healthy")
        rollback = Orchestrator(
            self.inventory,
            target,
            executor=self.executor,
            profile_ref=current.rollback_profile,
        )
        rollback.preflight()
        return rollback.activate(
            execute=True,
            preflight_ok=None,
            hold_active=hold_active,
        )


def ordered_plan(profile: Profile, action: str) -> tuple[str, ...]:
    """Render a redacted, target-free ordered dry-run plan."""
    if profile.operations is None:
        raise LifecycleError("profile has no operation plan")
    plan = profile.operations
    dry_executor = DryRunExecutor()

    def render(node_ref: NodeRef, commands: CommandList, label: str) -> list[str]:
        rendered: list[str] = []
        for argv in commands:
            receipt = dry_executor.run_remote(
                CommandRequest(node_ref=node_ref, argv=argv)
            )
            rendered.append(
                f"{label} {node_ref} argv={json.dumps(list(argv))} "
                f"fingerprint={receipt.argv_fingerprint}"
            )
        return rendered

    def render_nodes(commands: NodeCommands, label: str) -> list[str]:
        return [
            line
            for node_ref in _NODE_REFS
            for line in render(node_ref, commands[node_ref], label)
        ]

    lines: list[str] = []
    if action == "fetch":
        assert plan.fetch is not None
        lines.extend(("gate: immutable qualified/promoted profile", "gate: ranks remain running"))
        lines.extend(render_nodes(plan.fetch, "verify/fetch"))
    elif action == "stop":
        assert plan.stop is not None
        assert plan.rank_absence is not None
        lines.append("gate: active remote HA hold")
        lines.extend(render_nodes(plan.stop, "stop"))
        lines.extend(render_nodes(plan.rank_absence, "verify absent"))
    elif action == "activate":
        assert plan.status is not None
        assert plan.logs is not None
        assert plan.stop is not None
        assert plan.rank_absence is not None
        assert plan.start_worker is not None
        assert plan.worker_check is not None
        assert plan.start_leader is not None
        assert plan.health_check is not None
        assert plan.rank_health is not None
        lines.extend(("gate: compatible preflight receipt", "gate: active remote HA hold"))
        lines.extend(render_nodes(plan.status, "capture status"))
        lines.extend(render_nodes(plan.logs, "capture logs"))
        lines.extend(render_nodes(plan.stop, "stop"))
        lines.extend(render_nodes(plan.rank_absence, "verify absent"))
        worker_ref = profile.launch.rank_0.node_ref
        leader_ref = profile.launch.rank_1.node_ref
        lines.extend(render(worker_ref, plan.start_worker, "start worker"))
        lines.extend(render(worker_ref, plan.worker_check, "verify worker"))
        lines.extend(render(leader_ref, plan.start_leader, "start leader"))
        lines.extend(render(leader_ref, plan.health_check, "verify model"))
        lines.extend(render_nodes(plan.rank_health, "verify rank"))
    else:
        raise LifecycleError(f"unsupported dry-run action: {action}")
    return tuple(lines)
