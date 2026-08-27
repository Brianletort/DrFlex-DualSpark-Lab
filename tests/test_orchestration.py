from __future__ import annotations

import json
import os
import stat
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from drflex_lab.cli import app
from drflex_lab.executor import CommandRequest, SubprocessExecutor
from drflex_lab.lifecycle import (
    HttpProbeResponse,
    LifecycleError,
    Orchestrator,
    profile_digest,
)
from drflex_lab.profiles import Profile
from drflex_lab.state import LifecycleState, StateName, StateStore

NODES = ("node-0", "node-1")


def probe(kind: str, phase: str = "preflight") -> dict[str, object]:
    return {
        "kind": kind,
        "phase": phase,
        "argv": ["/opt/drflex/libexec/lab-probe", "--kind", kind],
    }


def mutation(kind: str, executable: str) -> dict[str, object]:
    return {"kind": kind, "argv": [f"/opt/drflex/libexec/{executable}"]}


def operation_plan() -> dict[str, object]:
    preflight = [
        probe("architecture"),
        probe("roce"),
        probe("disk"),
        probe("memory"),
        probe("hold"),
        probe("rank_presence"),
        probe("model_identity"),
        probe("pin_evidence"),
    ]
    return {
        "preflight": {node: preflight for node in NODES},
        "status": {
            node: [
                probe("hold", "status"),
                probe("rank_presence", "status"),
                probe("rank_health", "status"),
                probe("model_identity", "status"),
            ]
            for node in NODES
        },
        "logs": {node: [probe("logs", "logs")] for node in NODES},
        "fetch_before": {
            node: [probe("pin_evidence")] for node in NODES
        },
        "fetch": {
            node: [mutation("fetch", "fetch-model")] for node in NODES
        },
        "fetch_after": {
            node: [probe("pin_evidence")] for node in NODES
        },
        "hold": {node: [probe("hold", "status")] for node in NODES},
        "stop": {node: [mutation("stop", "stop-rank")] for node in NODES},
        "rank_absence": {
            node: [probe("rank_absence", "status")] for node in NODES
        },
        "start_worker": [mutation("start_worker", "start-worker")],
        "worker_readiness": [probe("worker_readiness", "status")],
        "start_leader": [mutation("start_leader", "start-leader")],
        "rank_health": {
            node: [probe("rank_health", "status")] for node in NODES
        },
        "model_identity": [probe("model_identity", "status")],
        "rollback_profile": "rollback.yaml",
    }


def profile_dict(status: str = "qualified") -> dict[str, object]:
    return {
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
            "rollback_receipt": {
                "receipt_id": "synthetic",
                "completed": True,
                "ranks_healthy": True,
                "health_healthy": True,
                "model_id": "expected-model",
            },
        },
        "launch": {
            "rank_0": {"role": "worker", "node_ref": "node-0"},
            "rank_1": {"role": "leader", "node_ref": "node-1"},
        },
        "health": {
            "endpoint": "/health",
            "expected_status": 200,
            "served_model_name": "expected-model",
        },
        "rollback_target": "rollback.yaml",
        "operations": operation_plan(),
    }


def write_profile(tmp_path: Path, status: str = "qualified") -> tuple[Path, Profile]:
    root = tmp_path / "profiles"
    root.mkdir(mode=0o700, exist_ok=True)
    path = root / "target.yaml"
    path.write_text(yaml.safe_dump(profile_dict(status), sort_keys=False))
    return path, Profile.model_validate(profile_dict(status))


def write_inventory(tmp_path: Path) -> Path:
    path = tmp_path / "inventory.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1",
                "nodes": {
                    "node-0": {
                        "ssh_target_env": "NODE_0",
                        "roce_interfaces": ["net0"],
                    },
                    "node-1": {
                        "ssh_target_env": "NODE_1",
                        "roce_interfaces": ["net1"],
                    },
                },
                "connection_timeout_seconds": 1,
                "command_timeout_seconds": 1,
                "preflight_ttl_seconds": 30,
                "health_poll_attempts": 3,
                "health_poll_interval_seconds": 0,
                "expected_architecture": "aarch64",
                "state_directory": str(tmp_path / "state"),
                "artifact_directory": str(tmp_path / "artifacts"),
                "api_base_url_env": "API_URL",
                "allowed_profile_root": str(tmp_path / "profiles"),
                "ssh_executable": str(tmp_path / "fake-ssh"),
            },
            sort_keys=False,
        )
    )
    path.chmod(0o600)
    return path


def environment(tmp_path: Path) -> dict[str, str]:
    return {
        **os.environ,
        "NODE_0": "operator@node-a.example",
        "NODE_1": "operator@node-b.example",
        "API_URL": "http://api.example.invalid",
        "FAKE_ROOT": str(tmp_path / "sandbox"),
        "FAKE_LOG": str(tmp_path / "commands.log"),
        "EXPECTED_REVISION": "a" * 40,
        "EXPECTED_DIGEST": f"sha256:{'b' * 64}",
        "EXPECTED_MODEL": "expected-model",
    }


def install_fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir(mode=0o700)
    probe_script = sandbox / "lab-probe"
    probe_script.write_text(
        f"""#!{sys.executable}
import json, os, sys
kind = sys.argv[sys.argv.index("--kind") + 1]
values = {{
 "architecture": {{"architecture": "aarch64"}},
 "roce": {{
   "interfaces": [
     "net0" if os.environ.get("FAKE_NODE") == "node-0" else "net1"
   ],
   "ready": True,
 }},
 "disk": {{"available_bytes": 1}},
 "memory": {{"available_bytes": 1}},
 "hold": {{"active": os.environ.get("HOLD", "true") == "true"}},
 "rank_presence": {{"present": True}},
 "rank_absence": {{"absent": os.environ.get("ABSENT", "true") == "true"}},
 "worker_readiness": {{"ready": os.environ.get("WORKER_READY", "true") == "true"}},
 "rank_health": {{"healthy": os.environ.get("RANK_HEALTH", "true") == "true"}},
 "model_identity": {{"model_id": os.environ["EXPECTED_MODEL"]}},
 "pin_evidence": {{
   "revision": os.environ["EXPECTED_REVISION"],
   "image_digest": os.environ["EXPECTED_DIGEST"],
   "matches": os.environ.get("PINS_MATCH", "true") == "true",
 }},
 "logs": {{"entries": ["synthetic"]}},
}}
print(json.dumps(values[kind], separators=(",", ":")))
"""
    )
    probe_script.chmod(0o700)
    for name in ("fetch-model", "stop-rank", "start-worker", "start-leader"):
        script = sandbox / name
        script.write_text(
            f"#!/bin/sh\nprintf '%s\\n' '{name}' >> \"$FAKE_LOG\"\n"
            f"[ \"${{FAIL_SCRIPT:-}}\" != '{name}' ]\n"
        )
        script.chmod(0o700)
    fake_ssh = tmp_path / "fake-ssh"
    fake_ssh.write_text(
        f"""#!{sys.executable}
import os, subprocess, sys
target = sys.argv[-2]
remote = sys.argv[-1]
node = "node-0" if "node-a" in target else "node-1"
remote = remote.replace("/opt/drflex/libexec", os.environ["FAKE_ROOT"])
env = dict(os.environ, FAKE_NODE=node)
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as stream:
    stream.write(remote + "\\n")
result = subprocess.run(["/bin/sh", "-c", remote], cwd=os.environ["FAKE_ROOT"], env=env)
raise SystemExit(result.returncode)
"""
    )
    fake_ssh.chmod(fake_ssh.stat().st_mode | stat.S_IXUSR)
    for key, value in environment(tmp_path).items():
        monkeypatch.setenv(key, value)


class SequenceHttp:
    def __init__(self, responses: list[HttpProbeResponse]) -> None:
        self.responses = responses
        self.calls = 0

    def get(self, url: str, *, timeout: float) -> HttpProbeResponse:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return response


def healthy_http() -> SequenceHttp:
    return SequenceHttp(
        [HttpProbeResponse(status_code=200, body=b'{"model_id":"expected-model"}')]
    )


def orchestrator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    http: SequenceHttp | None = None,
    now: datetime | None = None,
) -> Orchestrator:
    install_fake_ssh(tmp_path, monkeypatch)
    path, loaded = write_profile(tmp_path)
    from drflex_lab.inventory import load_inventory

    inventory = load_inventory(write_inventory(tmp_path), environment(tmp_path))
    return Orchestrator(
        inventory,
        loaded,
        profile_ref=path,
        http_probe=http or healthy_http(),
        clock=(lambda: now) if now is not None else None,
        sleeper=lambda _: None,
    )


def test_fake_ssh_executes_serialized_command_in_posix_shell_without_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_fake_ssh(tmp_path, monkeypatch)
    marker = tmp_path / "marker"
    executor = SubprocessExecutor(
        ssh_executable=str(tmp_path / "fake-ssh"),
        command_timeout=1,
    )
    receipt = executor.run_remote(
        CommandRequest(
            node_ref="node-0",
            target="operator@node-a.example",
            argv=("/usr/bin/printf", "%s", f"$(touch {marker})", "semi;colon"),
        )
    )
    assert receipt.succeeded
    assert f"$(touch {marker})" in receipt.stdout
    assert not marker.exists()


def test_preflight_exact_probes_and_receipt_expiry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    runner = orchestrator(tmp_path, monkeypatch, now=now)
    state = runner.preflight()
    assert state.state == "preflighted"
    assert state.preflight_expires_at == now + timedelta(seconds=30)
    assert state.inventory_digest == runner.inventory.digest
    assert state.target_profile == str(runner.profile_path)


def test_preflight_false_hold_fails_and_failed_state_blocks_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    monkeypatch.setenv("HOLD", "false")
    with pytest.raises(LifecycleError, match="hold"):
        runner.preflight()
    failed = runner.state_store.read()
    assert failed is not None and failed.state == "failed"
    monkeypatch.setenv("HOLD", "true")
    with pytest.raises(LifecycleError, match="recovery"):
        runner.preflight()


def test_activation_consumes_preflight_rechecks_hold_and_orders_worker_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    result = runner.activate(execute=True)
    assert result.state == "healthy"
    commands = (tmp_path / "commands.log").read_text().splitlines()
    worker = next(index for index, line in enumerate(commands) if line == "start-worker")
    leader = next(index for index, line in enumerate(commands) if line == "start-leader")
    assert worker < leader
    assert sum("lab-probe --kind hold" in line for line in commands) >= 10


def test_activation_refuses_expired_or_inventory_mismatched_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    runner = orchestrator(tmp_path, monkeypatch, now=now)
    runner.preflight()
    runner.clock = lambda: now + timedelta(seconds=31)
    with pytest.raises(LifecycleError, match="fresh"):
        runner.activate(execute=True)


def test_activation_refuses_profile_content_drift_after_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    runner.profile_path.write_text(
        runner.profile_path.read_text().replace("name: Synthetic", "name: Changed")
    )
    with pytest.raises(LifecycleError, match="changed|match"):
        runner.activate(execute=True)


def test_activation_refuses_inventory_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    state_path = runner.state_store.path
    raw = json.loads(state_path.read_text())
    raw["inventory_digest"] = "changed"
    state_path.write_text(json.dumps(raw))
    with pytest.raises(LifecycleError, match="fresh"):
        runner.activate(execute=True)


def test_activation_rechecks_hold_under_lock_before_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    monkeypatch.setenv("HOLD", "false")
    with pytest.raises(LifecycleError, match="hold"):
        runner.activate(execute=True)
    assert "stop-rank" not in (tmp_path / "commands.log").read_text().splitlines()


@pytest.mark.parametrize(
    "blocked_state",
    ["stopping", "starting_worker", "starting_leader", "verifying", "failed"],
)
def test_preflight_refuses_unknown_or_failed_rank_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocked_state: StateName,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    store = runner.state_store
    store.write(LifecycleState.new(state=blocked_state))
    with pytest.raises(LifecycleError, match="recovery"):
        runner.preflight()


def test_activation_never_starts_after_incomplete_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    monkeypatch.setenv("ABSENT", "false")
    with pytest.raises(LifecycleError, match="rank_absence"):
        runner.activate(execute=True)
    assert "start-worker" not in (tmp_path / "commands.log").read_text().splitlines()
    state = runner.state_store.read()
    assert state is not None and state.state == "failed"


def test_activation_worker_failure_prevents_leader_and_persists_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    monkeypatch.setenv("FAIL_SCRIPT", "start-worker")
    with pytest.raises(LifecycleError, match="worker start"):
        runner.activate(execute=True)
    assert "start-leader" not in (tmp_path / "commands.log").read_text().splitlines()
    state = runner.state_store.read()
    assert state is not None and "worker start" in (state.failure or "")


@pytest.mark.parametrize(
    "response",
    [
        HttpProbeResponse(status_code=503, body=b'{"model_id":"expected-model"}'),
        HttpProbeResponse(status_code=200, body=b'{"model_id":"wrong"}'),
        HttpProbeResponse(status_code=200, body=b'{"model_id":"expected-model","x":1}'),
    ],
)
def test_http_health_requires_exact_status_schema_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: HttpProbeResponse,
) -> None:
    http = SequenceHttp([response])
    runner = orchestrator(tmp_path, monkeypatch, http=http)
    runner.preflight()
    with pytest.raises(LifecycleError, match="health"):
        runner.activate(execute=True)
    assert http.calls == 3
    state = runner.state_store.read()
    assert state is not None and state.state == "failed"


def test_fetch_persists_redacted_manifest_with_exact_pin_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    manifest = runner.fetch(execute=True)
    assert manifest is not None
    path = runner.inventory.artifact_directory / f"{manifest.receipt_id}.manifest.json"
    payload = json.loads(path.read_text())
    assert payload["operation"] == "fetch"
    assert str(tmp_path) not in json.dumps(payload["receipts"])
    assert "operator@node-" not in json.dumps(payload)


def test_fetch_pin_mismatch_fails_before_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    monkeypatch.setenv("PINS_MATCH", "false")
    with pytest.raises(LifecycleError, match="pin_evidence"):
        runner.fetch(execute=True)
    assert "fetch-model" not in (tmp_path / "commands.log").read_text().splitlines()


@pytest.mark.parametrize("command", ["fetch", "activate", "stop"])
def test_cli_dry_run_has_no_filesystem_or_network_side_effect(
    tmp_path: Path, command: str
) -> None:
    profile_path, _ = write_profile(tmp_path)
    inventory_path = write_inventory(tmp_path)
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    result = CliRunner().invoke(
        app,
        [command, str(profile_path), "--inventory", str(inventory_path)],
        env=environment(tmp_path),
    )
    after = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}
    assert result.exit_code == 0, result.stdout
    assert "DRY-RUN" in result.stdout and "argv=" in result.stdout
    assert before == after


def test_rollback_dry_run_loads_exact_canonical_target_without_inventory_resolution(
    tmp_path: Path,
) -> None:
    profile_path, loaded = write_profile(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    store = StateStore(state_dir)
    store.write(
        LifecycleState.new(
            state="healthy",
            rollback_profile=str(profile_path),
            rollback_profile_digest=profile_digest(loaded),
            inventory_digest="inventory",
        )
    )
    inventory_path = write_inventory(tmp_path)
    result = CliRunner().invoke(
        app,
        ["rollback", "--inventory", str(inventory_path)],
        env={"XDG_STATE_HOME": str(tmp_path)},
    )
    assert result.exit_code == 0, result.stdout
    assert "start-worker" in result.stdout
    assert "fingerprint=" in result.stdout


def test_rollback_dry_run_missing_state_fails_clearly(tmp_path: Path) -> None:
    write_profile(tmp_path)
    result = CliRunner().invoke(
        app,
        ["rollback", "--inventory", str(write_inventory(tmp_path))],
        env={"XDG_STATE_HOME": str(tmp_path / "missing")},
    )
    assert result.exit_code == 1
    assert "rollback" in result.output.lower()
