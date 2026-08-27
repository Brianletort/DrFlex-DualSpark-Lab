import json
import os
import stat
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from drflex_lab.cli import app
from drflex_lab.executor import CommandRequest, SubprocessExecutor
from drflex_lab.inventory import InventoryError, load_inventory
from drflex_lab.lifecycle import LifecycleError, Orchestrator
from drflex_lab.profiles import Profile
from drflex_lab.state import (
    ALL_STATES,
    LifecycleState,
    OperationLock,
    StateError,
    StateStore,
    transition_state,
)

NODE_REFS = ("node-0", "node-1")


def write_inventory(tmp_path: Path, *, mode: int = 0o600) -> Path:
    path = tmp_path / "inventory.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1",
                "nodes": {
                    "node-0": {
                        "ssh_target_env": "LAB_NODE_0",
                        "roce_interfaces": ["net0"],
                    },
                    "node-1": {
                        "ssh_target_env": "LAB_NODE_1",
                        "roce_interfaces": ["net1"],
                    },
                },
                "connection_timeout_seconds": 2,
                "command_timeout_seconds": 3,
                "expected_architecture": "aarch64",
                "state_directory": str(tmp_path / "state"),
                "artifact_directory": str(tmp_path / "artifacts"),
                "api_base_url_env": "LAB_API_URL",
                "ssh_executable": str(tmp_path / "fake-ssh"),
            },
            sort_keys=False,
        )
    )
    path.chmod(mode)
    return path


def inventory_env() -> dict[str, str]:
    return {
        "LAB_NODE_0": "operator@node-a.example",
        "LAB_NODE_1": "operator@node-b.example",
        "LAB_API_URL": "http://api.example.invalid:8000",
    }


def operation_plan() -> dict[str, object]:
    both = {node: [["probe", node]] for node in NODE_REFS}
    return {
        "preflight": {
            node: [
                ["arch", "aarch64"],
                ["interface", f"net{index}"],
                ["disk", "1"],
                ["memory", "1"],
                ["hold", "active"],
                ["ports", "reachable"],
                ["identity", "expected-model"],
            ]
            for index, node in enumerate(NODE_REFS)
        },
        "status": both,
        "logs": both,
        "fetch": {
            node: [
                ["verify", "a" * 40, f"sha256:{'b' * 64}"],
                ["fetch", "a" * 40, f"sha256:{'b' * 64}"],
                ["verify", "a" * 40, f"sha256:{'b' * 64}"],
            ]
            for node in NODE_REFS
        },
        "stop": {node: [["stop", node]] for node in NODE_REFS},
        "rank_absence": {node: [["absent", node]] for node in NODE_REFS},
        "start_worker": [["start", "worker"]],
        "worker_check": [["running", "worker"]],
        "start_leader": [["start", "leader"]],
        "health_check": [["health", "expected-model"]],
        "rank_health": {node: [["running", node]] for node in NODE_REFS},
        "health_endpoint": "/v1/models",
        "expected_served_model_id": "expected-model",
        "rollback_profile": "rollback.yaml",
    }


def profile(*, status: str = "draft") -> Profile:
    receipt = {
        "receipt_id": "synthetic-receipt",
        "completed": True,
        "ranks_healthy": True,
        "health_healthy": True,
        "model_id": "expected-model",
    }
    return Profile.model_validate(
        {
            "schema_version": "1",
            "status": status,
            "model": {
                "name": "Synthetic",
                "repository": "example/model",
                "revision": "a" * 40,
            },
            "runtime": {
                "engine": "runtime",
                "image": "example/image",
                "image_digest": f"sha256:{'b' * 64}",
                "runtime_revision": "c" * 40,
            },
            "serving": {
                "tensor_parallel": 2,
                "max_context": 4096,
                "concurrency": 1,
                "kv_dtype": "auto",
                "eager": False,
            },
            "recipe": {
                "repository": "https://example.invalid/recipe",
                "revision": "d" * 40,
                "license": "MIT",
            },
            "topology": {
                "nodes": 2,
                "tensor_parallel": 2,
                "pipeline_parallel": 1,
                "launch_order": "worker-first/head-second",
            },
            "qualification": {
                "rollback_verified": True,
                "rollback_receipt": receipt,
            },
            "launch": {
                "rank_0": {"role": "worker", "node_ref": "node-0"},
                "rank_1": {"role": "leader", "node_ref": "node-1"},
            },
            "health": {
                "endpoint": "/v1/models",
                "expected_status": 200,
                "served_model_name": "expected-model",
            },
            "rollback_target": "rollback.yaml",
            "operations": operation_plan(),
        }
    )


def write_fake_ssh(tmp_path: Path) -> Path:
    path = tmp_path / "fake-ssh"
    path.write_text(
        f"""#!{sys.executable}
import os
import pathlib
import sys
import time

args = sys.argv[1:]
remote = args[-1]
log = pathlib.Path(os.environ["FAKE_SSH_LOG"])
with log.open("a", encoding="utf-8") as stream:
    stream.write(remote + "\\n")
fail = os.environ.get("FAKE_FAIL", "")
if fail and fail in remote:
    print("failed " + remote, file=sys.stderr)
    raise SystemExit(9)
if "sleep" in remote:
    time.sleep(5)
if "large" in remote:
    print("x" * 10000)
else:
    print(os.environ.get("FAKE_OUTPUT", "ok " + remote))
"""
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_inventory_resolves_env_and_rejects_unknown_or_unsafe_values(tmp_path: Path) -> None:
    path = write_inventory(tmp_path)
    inventory = load_inventory(path, inventory_env())
    assert set(inventory.nodes) == set(NODE_REFS)
    assert inventory.nodes["node-0"].ssh_target == "operator@node-a.example"

    raw = yaml.safe_load(path.read_text())
    raw["unknown"] = True
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(InventoryError, match="unknown"):
        load_inventory(path, inventory_env())

    path = write_inventory(tmp_path)
    with pytest.raises(InventoryError, match="missing environment"):
        load_inventory(path, {})
    with pytest.raises(InventoryError, match="unsafe SSH target"):
        load_inventory(path, {**inventory_env(), "LAB_NODE_0": "host; shutdown now"})


def test_inventory_rejects_controls_traversal_and_world_readability(tmp_path: Path) -> None:
    path = write_inventory(tmp_path, mode=0o644)
    with pytest.raises(InventoryError, match="permissions"):
        load_inventory(path, inventory_env())

    path = write_inventory(tmp_path)
    raw = yaml.safe_load(path.read_text())
    raw["state_directory"] = "../outside"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(InventoryError, match="traversal"):
        load_inventory(path, inventory_env())

    path = write_inventory(tmp_path)
    with pytest.raises(InventoryError, match="unsafe SSH target"):
        load_inventory(path, {**inventory_env(), "LAB_NODE_0": "node\ninjected"})


def test_qualified_profile_requires_complete_tokenized_operation_plan() -> None:
    raw = profile().model_dump()
    raw["status"] = "qualified"
    del raw["operations"]["start_worker"]
    with pytest.raises(ValidationError, match="operation plan"):
        Profile.model_validate(raw)

    raw = profile().model_dump()
    raw["operations"]["start_worker"] = [["safe"], "arbitrary shell string"]
    with pytest.raises(ValidationError, match="tuple"):
        Profile.model_validate(raw)


def test_state_transitions_are_explicit_and_exhaustive() -> None:
    allowed = {
        ("idle", "preflighted"),
        ("preflighted", "stopping"),
        ("stopping", "stopped"),
        ("stopped", "starting_worker"),
        ("starting_worker", "starting_leader"),
        ("starting_leader", "verifying"),
        ("verifying", "healthy"),
    }
    for source in ALL_STATES:
        for target in ALL_STATES:
            current = LifecycleState.new(state=source)
            if (source, target) in allowed or target == "failed" and source != "healthy":
                assert transition_state(current, target).state == target
            elif source != target:
                with pytest.raises(StateError, match="transition"):
                    transition_state(current, target)


def test_state_store_is_atomic_and_rejects_stale_or_incompatible_state(tmp_path: Path) -> None:
    store = StateStore(tmp_path)
    state = LifecycleState.new(state="idle")
    store.write(state)
    assert store.read() == state
    assert not list(tmp_path.glob("*.tmp"))

    stale = state.model_copy(update={"revision": state.revision - 1})
    with pytest.raises(StateError, match="stale"):
        store.write(stale)
    (tmp_path / "state.json").write_text(json.dumps({"schema_version": "999"}))
    with pytest.raises(StateError, match="incompatible"):
        store.read()


def test_operation_lock_fails_fast_without_mutating_state(tmp_path: Path) -> None:
    lock_path = tmp_path / "operation.lock"
    state_path = tmp_path / "state.json"
    with OperationLock(lock_path, operation_id="first"):
        with pytest.raises(StateError, match="first"):
            with OperationLock(lock_path, operation_id="second"):
                pass
        assert not state_path.exists()


def test_subprocess_executor_uses_argv_boundaries_timeout_truncation_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ssh = write_fake_ssh(tmp_path)
    log = tmp_path / "commands.log"
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    executor = SubprocessExecutor(
        ssh_executable=str(fake_ssh),
        connect_timeout=1,
        command_timeout=0.05,
        output_limit=64,
        sensitive_values=("operator@node-a.example", "sensitive-value"),
        artifact_directory=tmp_path / "receipts",
    )
    receipt = executor.run_remote(
        CommandRequest(node_ref="node-0", target="operator@node-a.example", argv=("large",))
    )
    assert receipt.exit_code == 0
    assert receipt.truncated is True
    assert "operator@node-a.example" not in receipt.model_dump_json()
    assert receipt.argv_fingerprint
    assert receipt.stdout_path is not None
    assert "operator@node-a.example" not in receipt.stdout_path.read_text()
    assert "large" in log.read_text()

    timed_out = executor.run_remote(
        CommandRequest(node_ref="node-0", target="operator@node-a.example", argv=("sleep",))
    )
    assert timed_out.timed_out is True
    assert timed_out.exit_code is None


def test_remote_shell_boundary_quotes_each_token_without_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "must-not-exist"
    fake_ssh = write_fake_ssh(tmp_path)
    log = tmp_path / "commands.log"
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    executor = SubprocessExecutor(ssh_executable=str(fake_ssh))
    receipt = executor.run_remote(
        CommandRequest(
            node_ref="node-0",
            target="operator@node-a.example",
            argv=("printf", f"$(touch {marker})", "semi;colon"),
        )
    )
    assert receipt.succeeded
    assert not marker.exists()
    assert "'$(touch " in log.read_text()
    assert "'semi;colon'" in log.read_text()


def test_fetch_requires_pin_evidence_before_and_after_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_fake_ssh(tmp_path)
    inventory = load_inventory(write_inventory(tmp_path), inventory_env())
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "commands.log"))
    orchestrator = Orchestrator(inventory, profile(status="qualified"))
    assert orchestrator.fetch(execute=True)

    monkeypatch.setenv("FAKE_OUTPUT", "completed without pin evidence")
    with pytest.raises(LifecycleError, match="verification"):
        Orchestrator(inventory, profile(status="qualified")).fetch(execute=True)


def test_activate_is_worker_first_and_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_fake_ssh(tmp_path)
    inventory_path = write_inventory(tmp_path)
    log = tmp_path / "commands.log"
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    inventory = load_inventory(inventory_path, inventory_env())
    orchestrator = Orchestrator(inventory, profile(status="qualified"))

    orchestrator.preflight()
    log.write_text("")
    result = orchestrator.activate(execute=True, preflight_ok=True, hold_active=True)
    commands = log.read_text().splitlines()
    assert result.state == "healthy"
    assert commands.index("start worker") < commands.index("start leader")

    log.write_text("")
    monkeypatch.setenv("FAKE_FAIL", "running worker")
    orchestrator.preflight()
    log.write_text("")
    with pytest.raises(LifecycleError, match="worker"):
        orchestrator.activate(execute=True, preflight_ok=True, hold_active=True)
    assert "start leader" not in log.read_text()

    log.write_text("")
    monkeypatch.setenv("FAKE_FAIL", "absent node-1")
    orchestrator.preflight()
    log.write_text("")
    with pytest.raises(LifecycleError, match="stop"):
        orchestrator.activate(execute=True, preflight_ok=True, hold_active=True)
    assert "start worker" not in log.read_text()


def test_activation_cannot_trust_caller_booleans_without_preflight_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_fake_ssh(tmp_path)
    inventory = load_inventory(write_inventory(tmp_path), inventory_env())
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "commands.log"))
    with pytest.raises(LifecycleError, match="preflight"):
        Orchestrator(inventory, profile(status="qualified")).activate(
            execute=True, preflight_ok=True, hold_active=True
        )


def test_preflight_parses_every_required_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_fake_ssh(tmp_path)
    inventory = load_inventory(write_inventory(tmp_path), inventory_env())
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "commands.log"))
    assert Orchestrator(inventory, profile(status="qualified")).preflight().state == "preflighted"

    raw = profile(status="qualified").model_dump()
    commands = list(raw["operations"]["preflight"]["node-0"])
    commands[2] = ("disk",)
    raw["operations"]["preflight"]["node-0"] = commands
    with pytest.raises(LifecycleError, match="disk"):
        Orchestrator(inventory, Profile.model_validate(raw)).preflight()


def test_activation_preserves_previous_healthy_profile_as_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_fake_ssh(tmp_path)
    inventory = load_inventory(write_inventory(tmp_path), inventory_env())
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "commands.log"))
    store = StateStore(inventory.state_directory)
    store.write(
        LifecycleState.new(
            state="healthy",
            active_profile="last-healthy.yaml",
            active_profile_digest="trusted-digest",
        )
    )
    Orchestrator(inventory, profile(status="qualified")).preflight()
    result = Orchestrator(inventory, profile(status="qualified")).activate(
        execute=True, preflight_ok=True, hold_active=True
    )
    assert result.rollback_profile == "last-healthy.yaml"
    assert result.rollback_profile_digest == "trusted-digest"


def test_activation_rejects_missing_hold_model_mismatch_and_rank_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_fake_ssh(tmp_path)
    inventory = load_inventory(write_inventory(tmp_path), inventory_env())
    log = tmp_path / "commands.log"
    monkeypatch.setenv("FAKE_SSH_LOG", str(log))
    orchestrator = Orchestrator(inventory, profile(status="qualified"))

    raw = profile(status="qualified").model_dump()
    hold_commands = list(raw["operations"]["preflight"]["node-0"])
    hold_commands[4] = ("hold", "missing")
    raw["operations"]["preflight"]["node-0"] = hold_commands
    with pytest.raises(LifecycleError, match="hold"):
        Orchestrator(inventory, Profile.model_validate(raw)).preflight()

    orchestrator.preflight()
    monkeypatch.setenv("FAKE_FAIL", "health expected-model")
    with pytest.raises(LifecycleError, match="model"):
        orchestrator.activate(execute=True, preflight_ok=True, hold_active=True)
    assert orchestrator.state_store.read().state == "failed"

    monkeypatch.delenv("FAKE_FAIL")
    orchestrator.preflight()
    monkeypatch.setenv("FAKE_FAIL", "running node-0")
    with pytest.raises(LifecycleError, match="rank"):
        orchestrator.activate(execute=True, preflight_ok=True, hold_active=True)
    failed = orchestrator.state_store.read()
    assert failed.state == "failed"
    assert failed.hold_preserved is True


def test_draft_execution_and_rollback_drift_are_refused(tmp_path: Path) -> None:
    inventory = load_inventory(write_inventory(tmp_path), inventory_env())
    with pytest.raises(LifecycleError, match="draft"):
        Orchestrator(inventory, profile()).fetch(execute=True)
    with pytest.raises(LifecycleError, match="draft"):
        Orchestrator(inventory, profile()).activate(
            execute=True, preflight_ok=True, hold_active=True
        )

    orchestrator = Orchestrator(inventory, profile(status="qualified"))
    orchestrator.state_store.write(
        LifecycleState.new(
            state="healthy",
            rollback_profile="rollback.yaml",
            rollback_profile_digest="changed",
        )
    )
    with pytest.raises(LifecycleError, match="changed"):
        orchestrator.rollback(execute=True, profile_loader=lambda _: profile(status="qualified"))


@pytest.mark.parametrize("command", ["fetch", "activate", "stop"])
def test_mutating_cli_dry_runs_are_side_effect_free(tmp_path: Path, command: str) -> None:
    inventory_path = write_inventory(tmp_path)
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(yaml.safe_dump(profile().model_dump(mode="json"), sort_keys=False))
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    env = {**os.environ, **inventory_env()}
    result = CliRunner().invoke(
        app,
        [command, str(profile_path), "--inventory", str(inventory_path)],
        env=env,
    )
    after = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    assert result.exit_code == 0, result.stdout
    assert "DRY-RUN" in result.stdout
    assert "safety gates" in result.stdout
    assert "argv=" in result.stdout
    assert "operator@node-" not in result.stdout
    assert before == after


def test_rollback_dry_run_is_side_effect_free(tmp_path: Path) -> None:
    inventory_path = write_inventory(tmp_path)
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    result = CliRunner().invoke(
        app,
        ["rollback", "--inventory", str(inventory_path)],
        env={**os.environ, **inventory_env()},
    )
    after = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    assert result.exit_code == 0
    assert "DRY-RUN" in result.stdout
    assert before == after


def test_preflight_cli_emits_machine_receipt_without_remote_output(
    tmp_path: Path,
) -> None:
    write_fake_ssh(tmp_path)
    inventory_path = write_inventory(tmp_path)
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(
        yaml.safe_dump(profile(status="qualified").model_dump(mode="json"), sort_keys=False)
    )
    result = CliRunner().invoke(
        app,
        ["preflight", str(profile_path), "--inventory", str(inventory_path)],
        env={
            **os.environ,
            **inventory_env(),
            "FAKE_SSH_LOG": str(tmp_path / "commands.log"),
        },
    )
    assert result.exit_code == 0, result.stdout
    machine_receipt = json.loads(result.stdout.splitlines()[0])
    assert machine_receipt["state"] == "preflighted"
    assert machine_receipt["commands"] == 14
    assert "ok arch" not in result.stdout
    assert "operator@node-" not in result.stdout
    assert inventory_env()["LAB_API_URL"] not in result.stdout
