from __future__ import annotations

import json
import multiprocessing
import sys
from pathlib import Path

import pytest

from drflex_lab.commands import (
    MutationCommand,
    ProbeCommand,
    ProbeError,
    ProbeKind,
    parse_probe_output,
)
from drflex_lab.executor import CommandRequest, SubprocessExecutor
from drflex_lab.inventory import InventoryError, load_inventory
from drflex_lab.profiles import HealthSpec, OperationPlan
from drflex_lab.state import LifecycleState, OperationLock, StateError, StateStore


@pytest.mark.parametrize(
    ("phase", "argv"),
    [
        ("preflight", ["/bin/sh", "-c", "id"]),
        ("status", ["/usr/bin/sudo", "true"]),
        ("logs", ["/usr/bin/journalctl", "--vacuum-time=1s"]),
        ("preflight", ["/usr/bin/python3", "-c", "print(1)"]),
        ("status", ["/tmp/probe"]),
        ("logs", ["/usr/bin/journalctl", ">", "out"]),
        ("status", ["/usr/bin/systemctl", "restart", "unit"]),
    ],
)
def test_read_only_commands_reject_shells_mutation_and_arbitrary_paths(
    phase: str, argv: list[str]
) -> None:
    with pytest.raises(ValueError, match="read-only|forbidden|allowlist"):
        ProbeCommand.model_validate(
            {"kind": "rank_presence", "phase": phase, "argv": argv}
        )


@pytest.mark.parametrize(
    "argv",
    [
        ["/bin/bash", "-c", "anything"],
        ["/bin/sh", "script"],
        ["/usr/bin/sudo", "/opt/drflex/libexec/stop-rank"],
        ["/tmp/stop-rank"],
        ["/opt/drflex/libexec/../stop-rank"],
        ["/opt/drflex/libexec/stop-rank", "$(touch marker)"],
        ["/opt/drflex/libexec/stop-rank", "x\ny"],
    ],
)
def test_mutation_commands_accept_only_validated_script_argv(argv: list[str]) -> None:
    with pytest.raises(ValueError, match="mutation|forbidden|script"):
        MutationCommand.model_validate({"kind": "stop", "argv": argv})


def test_probe_commands_enforce_kind_specific_executable_and_flags() -> None:
    command = ProbeCommand.model_validate(
        {
            "kind": "hold",
            "phase": "preflight",
            "argv": ["/opt/drflex/libexec/lab-probe", "--kind", "hold"],
        }
    )
    assert command.kind == "hold"
    with pytest.raises(ValueError, match="contract"):
        ProbeCommand.model_validate(
            {
                "kind": "hold",
                "phase": "preflight",
                "argv": ["/opt/drflex/libexec/lab-probe", "--kind", "architecture"],
            }
        )


def test_operation_plan_rejects_generic_argv_in_read_only_phases() -> None:
    with pytest.raises(Exception, match="ProbeCommand|mapping|dictionary"):
        OperationPlan.model_validate(
            {
                "preflight": {
                    "node-0": [["echo", "active"]],
                    "node-1": [["echo", "active"]],
                }
            }
        )


@pytest.mark.parametrize("endpoint", ["http://other.example/health", "/ok\ninjected", "../health"])
def test_health_endpoint_must_be_safe_relative_api_path(endpoint: str) -> None:
    with pytest.raises(ValueError, match="endpoint"):
        HealthSpec(
            endpoint=endpoint,
            expected_status=200,
            served_model_name="expected-model",
        )


@pytest.mark.parametrize(
    ("kind", "payload"),
    [
        ("architecture", {"architecture": "aarch64"}),
        ("roce", {"interfaces": ["net0"], "ready": True}),
        ("disk", {"available_bytes": 1}),
        ("memory", {"available_bytes": 1}),
        ("hold", {"active": True}),
        ("rank_presence", {"present": True}),
        ("rank_absence", {"absent": True}),
        ("worker_readiness", {"ready": True}),
        ("rank_health", {"healthy": True}),
        ("model_identity", {"model_id": "expected-model"}),
        (
            "pin_evidence",
            {"revision": "a" * 40, "image_digest": f"sha256:{'b' * 64}", "matches": True},
        ),
    ],
)
def test_probe_contracts_parse_exact_one_line_json(
    kind: ProbeKind, payload: dict[str, object]
) -> None:
    result = parse_probe_output(kind, json.dumps(payload) + "\n")
    assert result.model_dump() == payload


@pytest.mark.parametrize(
    ("kind", "output"),
    [
        ("hold", '{"active": false}\n'),
        ("hold", '{"active": true}\nextra\n'),
        ("hold", '{"active": true, "unknown": 1}\n'),
        ("hold", '{"active": "true"}\n'),
        ("rank_absence", '{"absent": false}\n'),
        ("rank_presence", '{"present": false}\n'),
        ("worker_readiness", '{"ready": false}\n'),
        ("rank_health", '{"healthy": false}\n'),
        ("model_identity", '{"model_id": "wrong"}\n'),
        (
            "pin_evidence",
            json.dumps(
                {
                    "revision": "a" * 40,
                    "image_digest": f"sha256:{'b' * 64}",
                    "matches": False,
                }
            )
            + "\n",
        ),
        ("architecture", "not-json\n"),
    ],
)
def test_probe_contracts_reject_false_mismatch_extra_or_prose(
    kind: ProbeKind, output: str
) -> None:
    with pytest.raises(ProbeError):
        parse_probe_output(
            kind,
            output,
            expected_model_id="expected-model",
            expected_revision="a" * 40,
            expected_image_digest=f"sha256:{'b' * 64}",
        )


def _write_emitter(tmp_path: Path) -> Path:
    path = tmp_path / "emit.py"
    path.write_text(
        "import os,sys,time\n"
        "n=int(sys.argv[1]); os.write(1,b'o'*n); os.write(2,b'e'*n)\n"
        "time.sleep(float(sys.argv[2]))\n"
    )
    return path


def test_executor_drains_high_volume_with_fixed_retention_and_markers(tmp_path: Path) -> None:
    emitter = _write_emitter(tmp_path)
    executor = SubprocessExecutor(command_timeout=2, output_limit=1024)
    receipt = executor.run_local(
        CommandRequest(
            node_ref=None,
            argv=(sys.executable, str(emitter), str(8 * 1024 * 1024), "0"),
        )
    )
    assert receipt.exit_code == 0
    assert receipt.truncated is True
    assert len(receipt.stdout.encode()) <= 1100
    assert len(receipt.stderr.encode()) <= 1100
    assert receipt.stdout.endswith("[TRUNCATED]\n")
    assert receipt.stderr.endswith("[TRUNCATED]\n")


def test_executor_timeout_terminates_then_kills_without_unbounded_capture(tmp_path: Path) -> None:
    emitter = _write_emitter(tmp_path)
    executor = SubprocessExecutor(command_timeout=0.05, output_limit=128)
    receipt = executor.run_local(
        CommandRequest(
            node_ref=None,
            argv=(sys.executable, str(emitter), str(1024 * 1024), "5"),
        )
    )
    assert receipt.timed_out is True
    assert receipt.exit_code is None
    assert len(receipt.stdout.encode()) <= 200


def test_redaction_covers_target_user_and_host_independently(tmp_path: Path) -> None:
    emitter = tmp_path / "errors.py"
    emitter.write_text(
        "import sys\n"
        "sys.stderr.write('operator then node-a.example then operator@node-a.example')\n"
    )
    executor = SubprocessExecutor(
        sensitive_values=("operator@node-a.example",),
        command_timeout=1,
    )
    receipt = executor.run_local(
        CommandRequest(node_ref=None, argv=(sys.executable, str(emitter)))
    )
    assert "operator" not in receipt.stderr
    assert "node-a.example" not in receipt.stderr
    serialized = receipt.model_dump_json()
    assert "operator" not in serialized
    assert "node-a.example" not in serialized


def _inventory_text(tmp_path: Path) -> str:
    return (
        'schema_version: "1"\n'
        "nodes:\n"
        "  node-0: {ssh_target_env: NODE_0, roce_interfaces: [net0]}\n"
        "  node-1: {ssh_target_env: NODE_1, roce_interfaces: [net1]}\n"
        "connection_timeout_seconds: 1\n"
        "command_timeout_seconds: 1\n"
        "expected_architecture: aarch64\n"
        f"state_directory: {tmp_path / 'state'}\n"
        f"artifact_directory: {tmp_path / 'artifacts'}\n"
        "api_base_url_env: API_URL\n"
        "allowed_profile_root: /opt/drflex/profiles\n"
        "ssh_executable: ssh\n"
    )


def test_inventory_rejects_symlink_and_insecure_or_relative_paths(tmp_path: Path) -> None:
    real = tmp_path / "real.yaml"
    real.write_text(_inventory_text(tmp_path))
    real.chmod(0o600)
    link = tmp_path / "inventory.yaml"
    link.symlink_to(real)
    env = {
        "NODE_0": "user@node-a.example",
        "NODE_1": "user@node-b.example",
        "API_URL": "http://api.example.invalid",
    }
    with pytest.raises(InventoryError, match="symlink|nofollow"):
        load_inventory(link, env)

    real.write_text(_inventory_text(tmp_path).replace(str(tmp_path / "state"), "relative/state"))
    with pytest.raises(InventoryError, match="absolute"):
        load_inventory(real, env)


def test_inventory_rejects_symlinked_or_insecure_runtime_directories(tmp_path: Path) -> None:
    path = tmp_path / "inventory.yaml"
    path.write_text(_inventory_text(tmp_path))
    path.chmod(0o600)
    state_target = tmp_path / "state-target"
    state_target.mkdir(mode=0o700)
    (tmp_path / "state").symlink_to(state_target, target_is_directory=True)
    env = {
        "NODE_0": "user@node-a.example",
        "NODE_1": "user@node-b.example",
        "API_URL": "http://api.example.invalid",
    }
    with pytest.raises(InventoryError, match="state.*symlink|symlink.*state"):
        load_inventory(path, env)


def _lock_holder(
    path: str,
    ready: multiprocessing.Queue[bool],
    release: multiprocessing.Event,
) -> None:
    with OperationLock(Path(path), operation_id="holder"):
        ready.put(True)
        release.wait(5)


def _lock_contender(path: str, result: multiprocessing.Queue[str]) -> None:
    try:
        with OperationLock(Path(path), operation_id="contender"):
            result.put("acquired")
    except StateError:
        result.put("blocked")


def test_lock_keeps_stable_inode_across_three_process_contention(tmp_path: Path) -> None:
    path = tmp_path / "operation.lock"
    ready: multiprocessing.Queue[bool] = multiprocessing.Queue()
    result: multiprocessing.Queue[str] = multiprocessing.Queue()
    release = multiprocessing.Event()
    first = multiprocessing.Process(target=_lock_holder, args=(str(path), ready, release))
    first.start()
    assert ready.get(timeout=3)
    inode = path.stat().st_ino

    second = multiprocessing.Process(target=_lock_contender, args=(str(path), result))
    third = multiprocessing.Process(target=_lock_contender, args=(str(path), result))
    second.start()
    third.start()
    second.join(3)
    third.join(3)
    assert sorted((result.get(timeout=1), result.get(timeout=1))) == ["blocked", "blocked"]
    assert path.exists()
    assert path.stat().st_ino == inode

    release.set()
    first.join(3)
    assert path.exists()
    with OperationLock(path, operation_id="after"):
        assert path.stat().st_ino == inode


def test_state_store_rejects_illegal_transition_or_identity_change(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    initial = LifecycleState.new(
        state="idle",
        target_profile="/opt/drflex/profiles/a.yaml",
        target_profile_digest="profile-digest",
        inventory_digest="inventory-digest",
    )
    store.write(initial)
    illegal = initial.model_copy(update={"state": "healthy", "revision": 1})
    with pytest.raises(StateError, match="transition"):
        store.write(illegal)
    changed_identity = initial.model_copy(
        update={"state": "preflighted", "revision": 1, "inventory_digest": "changed"}
    )
    with pytest.raises(StateError, match="identity"):
        store.write(changed_identity)


def test_failed_state_requires_explicit_operator_recovery(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    failed = LifecycleState.new(state="failed")
    store.write(failed)
    with pytest.raises(StateError, match="acknowledgement"):
        store.recover("")
    recovered = store.recover("rank state checked out of band")
    assert recovered.state == "idle"
    assert recovered.recovery_acknowledged is True
