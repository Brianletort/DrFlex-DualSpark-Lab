from __future__ import annotations

import json
import multiprocessing
import sys
import time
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
from drflex_lab.inventory import (
    InventoryError,
    load_inventory,
    load_inventory_layout,
)
from drflex_lab.profiles import (
    HealthSpec,
    OperationPlan,
    ProfileError,
    load_profile_secure,
)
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
            "argv": [
                "/opt/drflex/libexec/lab-probe",
                "--kind",
                "hold",
                "--node",
                "node-0",
            ],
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


@pytest.mark.parametrize(
    ("kind", "argv"),
    [
        ("architecture", ["--node", "node-0", "--path", "/tmp"]),
        ("hold", ["--node", "node-2"]),
        ("roce", ["--node", "node-0", "--interface", "../net0"]),
        ("logs", ["--node", "node-0", "--lines", "0"]),
        ("logs", ["--node", "node-0", "--lines", "1000000"]),
        ("disk", ["--node", "node-0", "--lines", "10"]),
    ],
)
def test_probe_argument_contracts_are_kind_specific(
    kind: str, argv: list[str]
) -> None:
    phase = "logs" if kind == "logs" else "preflight"
    with pytest.raises(ValueError, match="contract|node|interface|lines"):
        ProbeCommand.model_validate(
            {
                "kind": kind,
                "phase": phase,
                "argv": [
                    "/opt/drflex/libexec/lab-probe",
                    "--kind",
                    kind,
                    *argv,
                ],
            }
        )


@pytest.mark.parametrize(
    ("kind", "argv"),
    [
        ("stop", ["/opt/drflex/libexec/stop-rank", "--node", "node-2"]),
        ("start_worker", ["/opt/drflex/libexec/start-worker", "--force"]),
        ("fetch", ["/opt/drflex/libexec/fetch-model", "--revision", "main"]),
    ],
)
def test_mutation_argument_contracts_reject_unknown_or_mutable_values(
    kind: str, argv: list[str]
) -> None:
    with pytest.raises(ValueError, match="contract|node|immutable"):
        MutationCommand.model_validate({"kind": kind, "argv": argv})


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


def test_executor_bounds_post_exit_drain_when_grandchild_holds_pipes(tmp_path: Path) -> None:
    helper = tmp_path / "fork.py"
    helper.write_text(
        "import os,time\n"
        "if os.fork() == 0:\n"
        "    time.sleep(5)\n"
        "    os._exit(0)\n"
        "os._exit(0)\n"
    )
    started = time.monotonic()
    receipt = SubprocessExecutor(command_timeout=0.1, output_limit=128).run_local(
        CommandRequest(node_ref=None, argv=(sys.executable, str(helper)))
    )
    assert time.monotonic() - started < 1
    assert receipt.exit_code == 0


def test_executor_replaces_invalid_utf8_within_bounds(tmp_path: Path) -> None:
    helper = tmp_path / "bytes.py"
    helper.write_text("import os\nos.write(1, b'\\xff' * 1000)\n")
    receipt = SubprocessExecutor(command_timeout=1, output_limit=64).run_local(
        CommandRequest(node_ref=None, argv=(sys.executable, str(helper)))
    )
    assert "\ufffd" in receipt.stdout
    assert receipt.truncated is True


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


def test_layout_rejects_relative_nonexistent_xdg_root(tmp_path: Path) -> None:
    path = tmp_path / "inventory.yaml"
    text = _inventory_text(tmp_path).replace(
        f"state_directory: {tmp_path / 'state'}\n",
        "state_directory: null\n",
    )
    path.write_text(text)
    path.chmod(0o600)
    with pytest.raises(InventoryError, match="absolute|normalized"):
        load_inventory_layout(path, {"XDG_STATE_HOME": "../relative"})


def test_secure_profile_rejects_group_writable_file(tmp_path: Path) -> None:
    root = tmp_path / "profiles"
    root.mkdir(mode=0o700)
    profile = root / "profile.yaml"
    profile.write_text("{}")
    profile.chmod(0o620)
    with pytest.raises(ProfileError, match="writable|mode"):
        load_profile_secure(profile, root)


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


def test_repeated_lock_contention_does_not_leak_directory_descriptors(
    tmp_path: Path,
) -> None:
    descriptor_directory = Path("/proc/self/fd")
    if not descriptor_directory.exists():
        pytest.skip("descriptor accounting requires procfs")
    path = tmp_path / "operation.lock"
    with OperationLock(path, operation_id="holder"):
        baseline = len(tuple(descriptor_directory.iterdir()))
        for index in range(100):
            with pytest.raises(StateError, match="held"):
                with OperationLock(path, operation_id=f"contender-{index}"):
                    pass
        assert len(tuple(descriptor_directory.iterdir())) <= baseline + 1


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
