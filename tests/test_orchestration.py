from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

import drflex_lab.cli as cli_module
from drflex_lab.cli import app
from drflex_lab.executor import CommandRequest, SubprocessExecutor
from drflex_lab.inventory import load_inventory
from drflex_lab.lifecycle import (
    HttpProbe,
    HttpProbeResponse,
    LifecycleError,
    Orchestrator,
    ordered_plan,
    profile_digest,
)
from drflex_lab.profiles import Profile
from drflex_lab.state import (
    LifecycleState,
    OperationLock,
    StateError,
    StateName,
    StateStore,
)

NODES = ("node-0", "node-1")


def probe(
    kind: str,
    phase: str = "preflight",
    node: str = "node-0",
) -> dict[str, object]:
    argv = ["/opt/drflex/libexec/lab-probe", "--kind", kind, "--node", node]
    if kind == "roce":
        argv.extend(["--interface", "net0" if node == "node-0" else "net1"])
    elif kind == "logs":
        argv.extend(["--lines", "100"])
    elif kind == "pin_evidence":
        argv.extend(
            ["--revision", "a" * 40, "--image-digest", f"sha256:{'b' * 64}"]
        )
    return {
        "kind": kind,
        "phase": phase,
        "argv": argv,
    }


def mutation(kind: str, executable: str, node: str) -> dict[str, object]:
    argv = [f"/opt/drflex/libexec/{executable}", "--node", node]
    if kind == "fetch":
        argv.extend(
            ["--revision", "a" * 40, "--image-digest", f"sha256:{'b' * 64}"]
        )
    return {"kind": kind, "argv": argv}


def operation_plan() -> dict[str, Any]:
    return {
        "preflight": {
            node: [
                probe("architecture", node=node),
                probe("roce", node=node),
                probe("disk", node=node),
                probe("memory", node=node),
                probe("hold", node=node),
                probe("rank_presence", node=node),
                probe("model_identity", node=node),
                probe("pin_evidence", node=node),
            ]
            for node in NODES
        },
        "status": {
            node: [
                probe("hold", "status", node),
                probe("rank_presence", "status", node),
                probe("rank_health", "status", node),
                probe("model_identity", "status", node),
            ]
            for node in NODES
        },
        "logs": {node: [probe("logs", "logs", node)] for node in NODES},
        "fetch_before": {
            node: [probe("pin_evidence", node=node)] for node in NODES
        },
        "fetch": {
            node: [mutation("fetch", "fetch-model", node)] for node in NODES
        },
        "fetch_after": {
            node: [probe("pin_evidence", node=node)] for node in NODES
        },
        "hold": {node: [probe("hold", "status", node)] for node in NODES},
        "stop": {node: [mutation("stop", "stop-rank", node)] for node in NODES},
        "rank_absence": {
            node: [probe("rank_absence", "status", node)] for node in NODES
        },
        "start_worker": [mutation("start_worker", "start-worker", "node-0")],
        "worker_readiness": [probe("worker_readiness", "status", "node-0")],
        "start_leader": [mutation("start_leader", "start-leader", "node-1")],
        "rank_health": {
            node: [probe("rank_health", "status", node)] for node in NODES
        },
        "model_identity": [probe("model_identity", "status", "node-1")],
        "rollback_profile": "rollback.yaml",
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda plan: plan["hold"]["node-0"].__setitem__(
            0, probe("rank_health", "status")
        ),
        lambda plan: plan["preflight"]["node-0"].append(probe("hold")),
        lambda plan: plan["fetch_before"]["node-1"].__setitem__(
            0, probe("model_identity")
        ),
        lambda plan: plan["hold"]["node-0"][0]["argv"].extend(
            ["--node", "node-1"]
        ),
    ],
)
def test_operation_plan_rejects_swapped_duplicate_or_wrong_node_kinds(
    mutate: Callable[[dict[str, Any]], None],
) -> None:
    raw = operation_plan()
    mutate(raw)
    with pytest.raises(ValidationError, match="operation|kind|node|duplicate"):
        Profile.model_validate({**profile_dict(), "operations": raw})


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
    path.chmod(0o644)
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


class FailingHttp:
    def get(self, url: str, *, timeout: float) -> HttpProbeResponse:
        raise OSError("unreachable")


def healthy_http() -> SequenceHttp:
    return SequenceHttp(
        [
            HttpProbeResponse(
                status_code=200,
                body=b'{"model_id":"current-model"}',
                final_url="http://api.example.invalid/health",
                redirected=False,
            ),
            HttpProbeResponse(
                status_code=200,
                body=b'{"model_id":"expected-model"}',
                final_url="http://api.example.invalid/health",
                redirected=False,
            ),
        ]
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
    assert set(state.preflight_evidence) == {
        "api",
        "node-0",
        "node-1",
    }
    api_evidence = state.preflight_evidence["api"]
    assert isinstance(api_evidence, dict)
    assert api_evidence["current_model_id"] == "current-model"


@pytest.mark.parametrize(
    "http",
    [
        FailingHttp(),
        SequenceHttp(
            [
                HttpProbeResponse(
                    status_code=503,
                    body=b'{"model_id":"current-model"}',
                    final_url="http://api.example.invalid/health",
                    redirected=False,
                )
            ]
        ),
    ],
)
def test_preflight_requires_exact_api_reachability_without_target_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    http: HttpProbe,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.http_probe = http
    with pytest.raises(LifecycleError, match="preflight|HTTP|reach"):
        runner.preflight()
    state = runner.state_store.read()
    assert state is not None and state.state == "failed"


def test_preflight_rejects_redirect_to_healthy_alternate_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = HttpProbeResponse(
        status_code=200,
        body=b'{"model_id":"current-model"}',
        final_url="http://alternate.example.invalid/health",
        redirected=True,
    )
    runner = orchestrator(tmp_path, monkeypatch, http=SequenceHttp([response]))
    with pytest.raises(LifecycleError, match="redirect|URL"):
        runner.preflight()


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


@pytest.mark.parametrize(
    "changed",
    [
        {"NODE_0": "other@node-c.example", "NODE_1": "other@node-d.example"},
        {"API_URL": "http://alternate.example.invalid"},
    ],
)
def test_resolved_inventory_identity_cannot_replay_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: dict[str, str],
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    changed_env = {**environment(tmp_path), **changed}
    changed_inventory = load_inventory(write_inventory(tmp_path), changed_env)
    replay = Orchestrator(
        changed_inventory,
        runner.profile,
        profile_ref=runner.profile_path,
        http_probe=healthy_http(),
        sleeper=lambda _: None,
    )
    with pytest.raises(LifecycleError, match="fresh"):
        replay.activate(execute=True)
    assert "stop-rank" not in (tmp_path / "commands.log").read_text().splitlines()


@pytest.mark.parametrize("directory_name", ["state", "artifacts"])
def test_opened_directory_identity_rejects_ancestor_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    directory_name: str,
) -> None:
    install_fake_ssh(tmp_path, monkeypatch)
    profile_path, loaded = write_profile(tmp_path)
    inventory = load_inventory(write_inventory(tmp_path), environment(tmp_path))
    original = tmp_path / directory_name
    original.rename(tmp_path / f"{directory_name}-original")
    original.mkdir(mode=0o700)
    with pytest.raises((StateError, LifecycleError), match="identity|changed"):
        Orchestrator(
            inventory,
            loaded,
            profile_ref=profile_path,
            http_probe=healthy_http(),
        )


def test_activation_rechecks_hold_under_lock_before_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    monkeypatch.setenv("HOLD", "false")
    with pytest.raises(LifecycleError, match="hold"):
        runner.activate(execute=True)
    assert "stop-rank" not in (tmp_path / "commands.log").read_text().splitlines()
    failed = runner.state_store.read()
    assert failed is not None and failed.state == "failed"
    assert len(failed.receipts) > 16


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
        HttpProbeResponse(
            status_code=503,
            body=b'{"model_id":"expected-model"}',
            final_url="http://api.example.invalid/health",
            redirected=False,
        ),
        HttpProbeResponse(
            status_code=200,
            body=b'{"model_id":"wrong"}',
            final_url="http://api.example.invalid/health",
            redirected=False,
        ),
        HttpProbeResponse(
            status_code=200,
            body=b'{"model_id":"expected-model","x":1}',
            final_url="http://api.example.invalid/health",
            redirected=False,
        ),
    ],
)
def test_http_health_requires_exact_status_schema_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    response: HttpProbeResponse,
) -> None:
    preflight_response = HttpProbeResponse(
        status_code=200,
        body=b'{"model_id":"current-model"}',
        final_url="http://api.example.invalid/health",
        redirected=False,
    )
    http = SequenceHttp([preflight_response, response])
    runner = orchestrator(tmp_path, monkeypatch, http=http)
    runner.preflight()
    with pytest.raises(LifecycleError, match="health"):
        runner.activate(execute=True)
    assert http.calls == 4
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


def test_exact_activation_and_stop_plans_render_every_runtime_phase() -> None:
    loaded = Profile.model_validate(profile_dict())
    activation = ordered_plan(loaded, "activate")
    joined = "\n".join(activation)
    assert "capture-status" in joined
    assert "capture-logs" in joined
    assert joined.count("hold-check") == 10
    assert "rank-absence" in joined
    assert "start-worker" in joined
    assert "worker-ready" in joined
    assert "start-leader" in joined
    assert "HTTP status/model health" in joined
    assert "rank-health" in joined
    assert "model-identity" in joined
    assert all("fingerprint=" in line for line in activation if "argv=" in line)

    stopping = "\n".join(ordered_plan(loaded, "stop"))
    assert stopping.count("hold-check") == 4
    assert "stop " in stopping
    assert "rank-absence" in stopping


def _dry_trace(profile: Profile, action: str) -> list[str]:
    trace: list[str] = []
    for line in ordered_plan(profile, action):
        if "fingerprint=" in line:
            trace.append(f"command:{line.rsplit('fingerprint=', 1)[1]}")
        elif "preflight HTTP" in line:
            trace.append("http:preflight")
        elif "HTTP status/model health" in line:
            trace.append("http:health")
    return trace


def _receipt_trace(state: LifecycleState) -> list[str]:
    trace: list[str] = []
    for receipt in state.receipts:
        fingerprint = receipt.get("argv_fingerprint")
        if isinstance(fingerprint, str):
            trace.append(f"command:{fingerprint}")
        elif receipt.get("kind") == "http_preflight":
            trace.append("http:preflight")
        elif receipt.get("kind") == "http_health":
            trace.append("http:health")
    return trace


@pytest.mark.parametrize("action", ["activate", "stop", "rollback"])
def test_dry_run_trace_matches_automatic_execute_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    expected = _dry_trace(runner.profile, action)
    if action == "rollback":
        runner.state_store.write(
            LifecycleState.new(
                state="healthy",
                active_profile=str(runner.profile_path),
                active_profile_digest=profile_digest(runner.profile),
                rollback_profile=str(runner.profile_path),
                rollback_profile_digest=profile_digest(runner.profile),
                inventory_digest=runner.inventory.digest,
            )
        )
        result = runner.rollback(
            execute=True,
            profile_loader=lambda _: runner.profile,
        )
    else:
        runner.preflight()
        result = (
            runner.activate(execute=True)
            if action == "activate"
            else runner.stop(execute=True)
        )
    assert _receipt_trace(result) == expected


def test_activation_manifest_failure_never_persists_healthy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()

    def fail_manifest(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(runner, "_write_manifest", fail_manifest)
    with pytest.raises(LifecycleError, match="disk full"):
        runner.activate(execute=True)
    state = runner.state_store.read()
    assert state is not None and state.state == "failed"


def test_fetch_manifest_rename_failure_leaves_no_partial_final(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)

    def fail_replace(*args: object, **kwargs: object) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr("drflex_lab.lifecycle.os.replace", fail_replace)
    with pytest.raises(OSError, match="rename"):
        runner.fetch(execute=True)
    assert not list(runner.inventory.artifact_directory.glob("*.manifest.json"))


def test_manifest_write_failure_leaves_no_partial_final(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)

    def fail_dump(*args: object, **kwargs: object) -> None:
        raise OSError("write failed")

    monkeypatch.setattr("drflex_lab.lifecycle.json.dump", fail_dump)
    with pytest.raises(OSError, match="write"):
        runner.fetch(execute=True)
    assert not list(runner.inventory.artifact_directory.glob("*.manifest.json"))


def test_fetch_parent_fsync_fault_publishes_failed_not_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    real_fsync = os.fsync
    failures = 0

    def fail_first_parent_fsync(descriptor: int) -> None:
        nonlocal failures
        if descriptor == runner._artifact_directory_fd and failures == 0:
            failures += 1
            raise OSError("fsync failed")
        real_fsync(descriptor)

    monkeypatch.setattr("drflex_lab.lifecycle.os.fsync", fail_first_parent_fsync)
    with pytest.raises(OSError, match="fsync"):
        runner.fetch(execute=True)
    manifests = list(runner.inventory.artifact_directory.glob("*.manifest.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text())["outcome"] == "failed"


def test_activation_state_save_fault_marks_manifest_and_state_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.preflight()
    real_write = runner.state_store.write
    failed_once = False

    def fail_healthy_once(state: LifecycleState) -> None:
        nonlocal failed_once
        if state.state == "healthy" and not failed_once:
            failed_once = True
            raise OSError("state save failed")
        real_write(state)

    monkeypatch.setattr(runner.state_store, "write", fail_healthy_once)
    with pytest.raises(LifecycleError, match="state save"):
        runner.activate(execute=True)
    state = runner.state_store.read()
    assert state is not None and state.state == "failed"
    manifests = list(runner.inventory.artifact_directory.glob("*.manifest.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text())["outcome"] == "failed"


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


def test_rollback_takes_operation_lock_before_reading_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = orchestrator(tmp_path, monkeypatch)
    runner.state_store.write(
        LifecycleState.new(
            state="healthy",
            rollback_profile=str(runner.profile_path),
            rollback_profile_digest=profile_digest(runner.profile),
            inventory_digest=runner.inventory.digest,
        )
    )
    loaded: list[Path] = []

    def loader(path: Path) -> Profile:
        loaded.append(path)
        return runner.profile

    with OperationLock(
        runner.inventory.state_directory / "operation.lock",
        operation_id="concurrent-activation",
    ):
        with pytest.raises((StateError, LifecycleError), match="lock"):
            runner.rollback(execute=True, profile_loader=loader)
    assert loaded == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["preflight"],
        ["fetch", "--execute"],
        ["activate", "--execute"],
        ["stop", "--execute"],
        ["status"],
        ["logs"],
    ],
)
def test_cli_runtime_construction_errors_are_redacted_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
) -> None:
    profile_path, _ = write_profile(tmp_path)
    inventory_path = write_inventory(tmp_path)

    def fail_runtime(*args: object, **kwargs: object) -> None:
        raise OSError("operator node-a.example operator@node-a.example")

    monkeypatch.setattr(cli_module, "Orchestrator", fail_runtime)
    command = arguments[0]
    suffix = arguments[1:]
    result = CliRunner().invoke(
        app,
        [command, str(profile_path), "--inventory", str(inventory_path), *suffix],
        env=environment(tmp_path),
    )
    assert result.exit_code == 1
    assert "runtime error" in result.output.lower()
    assert "operator" not in result.output
    assert "node-a.example" not in result.output
    assert "traceback" not in result.output.lower()
