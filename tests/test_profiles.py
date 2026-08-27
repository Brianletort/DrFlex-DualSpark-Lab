import re
import subprocess
from pathlib import Path

import pytest
import yaml

from drflex_lab.evidence import load_bakeoff, load_baseline
from drflex_lab.profiles import ProfileError, load_profile, validate_profile
from drflex_lab.render import render_profile

PROFILE_DIR = Path(__file__).parents[1] / "profiles"
RECEIPT_YAML = """rollback_receipt:
    receipt_id: test
    completed: true
    ranks_healthy: true
    health_healthy: true
    model_id: deepseek-v4-flash-0731"""


def _probe(
    kind: str, phase: str = "preflight", node: str = "node-0"
) -> dict[str, object]:
    argv = ["/opt/drflex/libexec/lab-probe", "--kind", kind, "--node", node]
    if kind == "roce":
        argv.extend(["--interface", "net0" if node == "node-0" else "net1"])
    elif kind == "logs":
        argv.extend(["--lines", "100"])
    elif kind == "pin_evidence":
        argv.extend(
            [
                "--revision",
                "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
                "--image-digest",
                "sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8",
            ]
        )
    return {
        "kind": kind,
        "phase": phase,
        "argv": argv,
    }


def qualified_source() -> str:
    raw = yaml.safe_load((PROFILE_DIR / "ds4-flash-0731.yaml").read_text())
    raw["status"] = "qualified"
    raw["qualification"]["rollback_verified"] = True
    raw["qualification"]["rollback_receipt"] = {
        "receipt_id": "test",
        "completed": True,
        "ranks_healthy": True,
        "health_healthy": True,
        "model_id": "deepseek-v4-flash-0731",
    }
    raw["rollback_target"] = "rollback-target.yaml"
    node_preflight = {
        node: [
            _probe(kind, node=node)
            for kind in (
                "architecture",
                "roce",
                "disk",
                "memory",
                "hold",
                "rank_presence",
                "model_identity",
                "pin_evidence",
            )
        ]
        for node in ("node-0", "node-1")
    }
    status = {
        node: [
            _probe("hold", "status", node),
            _probe("rank_presence", "status", node),
            _probe("rank_health", "status", node),
            _probe("model_identity", "status", node),
        ]
        for node in ("node-0", "node-1")
    }
    pin = {
        node: [_probe("pin_evidence", node=node)]
        for node in ("node-0", "node-1")
    }
    raw["operations"] = {
        "preflight": node_preflight,
        "status": status,
        "logs": {
            node: [_probe("logs", "logs", node)]
            for node in ("node-0", "node-1")
        },
        "fetch_before": pin,
        "fetch": {
            node: [
                {
                    "kind": "fetch",
                    "argv": [
                        "/opt/drflex/libexec/fetch-model",
                        "--node",
                        node,
                        "--revision",
                        "9e165c30e2704aec5d9d593cce3eebd58bbef1cb",
                        "--image-digest",
                        "sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8",
                    ],
                }
            ]
            for node in ("node-0", "node-1")
        },
        "fetch_after": pin,
        "hold": {
            node: [_probe("hold", "status", node)]
            for node in ("node-0", "node-1")
        },
        "stop": {
            node: [
                {
                    "kind": "stop",
                    "argv": ["/opt/drflex/libexec/stop-rank", "--node", node],
                }
            ]
            for node in ("node-0", "node-1")
        },
        "rank_absence": {
            node: [_probe("rank_absence", "status", node)]
            for node in ("node-0", "node-1")
        },
        "start_worker": [
            {
                "kind": "start_worker",
                "argv": [
                    "/opt/drflex/libexec/start-worker",
                    "--node",
                    "node-0",
                ],
            }
        ],
        "worker_readiness": [
            _probe("worker_readiness", "status", "node-0")
        ],
        "start_leader": [
            {
                "kind": "start_leader",
                "argv": [
                    "/opt/drflex/libexec/start-leader",
                    "--node",
                    "node-1",
                ],
            }
        ],
        "rank_health": {
            node: [_probe("rank_health", "status", node)]
            for node in ("node-0", "node-1")
        },
        "model_identity": [_probe("model_identity", "status", "node-1")],
        "rollback_profile": "rollback-target.yaml",
    }
    return yaml.safe_dump(raw, sort_keys=False)


def test_loads_valid_draft_profile() -> None:
    profile = load_profile(PROFILE_DIR / "ds4-flash-0731.yaml")
    assert profile.status == "draft"
    assert profile.model.name == "DS4 Flash 0731"


def test_ds4_profile_contains_verified_provenance_and_serving_settings() -> None:
    profile = load_profile(PROFILE_DIR / "ds4-flash-0731.yaml")
    assert profile.model.repository == "deepseek-ai/DeepSeek-V4-Flash-0731"
    assert profile.model.revision == "".join(
        ("9e165c30e2", "704aec5d9d", "593cce3eeb", "d58bbef1cb")
    )
    assert profile.recipe.revision == "".join(
        ("a462a9e541", "c684b58c7f", "380bbd92c7", "d851557f31")
    )
    assert profile.runtime.image_digest == (
        "sha256:"
        + "".join(
            (
                "a83948492c",
                "f13df45517",
                "0fb42885f5",
                "ef4db54fef",
                "e0feff0f84",
                "1ecbff464a",
                "c9d8",
            )
        )
    )
    assert profile.runtime.active_build == "0.25.2.dev0+g752a3a504.d20260714"
    assert profile.runtime.image == "ghcr.io/anemll/dspark-vllm-gx10:0.1.1"
    assert profile.runtime.runtime_revision == "47503f8e38dadd4dededca798150db2619594fce"
    assert profile.recipe.repository == (
        "https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark"
    )
    assert profile.recipe.license == "MIT"
    assert profile.health.served_model_name == "deepseek-v4-flash-0731"
    assert profile.launch.rank_0.role == "worker"
    assert profile.launch.rank_0.node_ref == "node-0"
    assert profile.launch.rank_1.role == "leader"
    assert profile.launch.rank_1.node_ref == "node-1"
    assert profile.topology.launch_order == "worker-first/head-second"
    assert profile.serving.max_model_length == 1_048_576
    assert profile.serving.max_num_seqs == 6
    assert profile.serving.max_num_batched_tokens == 8_192
    assert profile.serving.long_prefill_token_threshold == 1_024
    assert profile.serving.gpu_memory_utilization == 0.835
    assert profile.serving.block_size == 256
    assert profile.serving.speculation_method == "dspark"
    assert profile.serving.speculative_tokens == 6
    assert profile.serving.draft_sampling == "greedy"
    assert profile.serving.cuda_graph_capture_size == 42
    assert profile.serving.moe_backend == "flashinfer_b12x"
    assert profile.serving.tool_parser == "deepseek_v4"
    assert profile.serving.reasoning_parser == "deepseek_v4"
    assert profile.serving.default_thinking is False
    assert profile.serving.prefix_caching is True
    assert profile.serving.prompt_token_details is True
    assert profile.serving.async_scheduling is True
    assert profile.serving.chunked_prefill is True
    assert profile.serving.flashinfer_autotune is True
    assert profile.topology.model_dump() == {
        "nodes": 2,
        "hardware": "GB10",
        "tensor_parallel": 2,
        "pipeline_parallel": 1,
        "launch_order": "worker-first/head-second",
        "transport": "RoCE",
    }
    assert profile.qualification.rollback_verified is False


def test_rollback_receipt_model_identity_must_match_profile(tmp_path: Path) -> None:
    path = tmp_path / "qualified.yaml"
    source = qualified_source()
    path.write_text(source)
    assert validate_profile(path).status == "qualified"
    path.write_text(source.replace("model_id: deepseek-v4-flash-0731", "model_id: wrong"))
    with pytest.raises(ProfileError, match="model identity"):
        validate_profile(path)


def test_rank_order_must_match_worker_first_head_second(tmp_path: Path) -> None:
    path = tmp_path / "wrong-order.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("role: worker", "role: TEMP", 1)
    source = source.replace("role: leader", "role: worker", 1)
    source = source.replace("role: TEMP", "role: leader", 1)
    path.write_text(source)
    with pytest.raises(ProfileError, match="rank ordering"):
        validate_profile(path)


def test_non_draft_profile_requires_completed_rollback_receipt(tmp_path: Path) -> None:
    path = tmp_path / "qualified.yaml"
    source = qualified_source()
    path.write_text(source)
    assert validate_profile(path).status == "qualified"

    path.write_text(source.replace("rollback_verified: true", "rollback_verified: false"))
    with pytest.raises(ProfileError, match="rollback"):
        validate_profile(path)


def test_recipe_revision_requires_lowercase_commit_sha(tmp_path: Path) -> None:
    path = tmp_path / "bad-recipe.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    path.write_text(source.replace("a462a9e541c684b58c7f380bbd92c7d851557f31", "main"))
    with pytest.raises(ProfileError, match="recipe"):
        validate_profile(path)


def test_non_draft_recipe_sha_and_receipt_are_independent_gates(tmp_path: Path) -> None:
    path = tmp_path / "qualified.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("status: draft", "status: qualified")
    source = source.replace("rollback_verified: false", "rollback_verified: true")
    source = source.replace("rollback_receipt: null", RECEIPT_YAML)
    path.write_text(source.replace("a462a9e541c684b58c7f380bbd92c7d851557f31", "A" * 40))
    with pytest.raises(ProfileError, match="recipe"):
        validate_profile(path)


def test_topology_and_serving_must_agree(tmp_path: Path) -> None:
    path = tmp_path / "inconsistent.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    path.write_text(
        source.replace(
            "tensor_parallel: 2\n  pipeline_parallel",
            "tensor_parallel: 1\n  pipeline_parallel",
        )
    )
    with pytest.raises(ProfileError, match="topology"):
        validate_profile(path)


def test_ds4_evidence_is_machine_readable_and_sanitized() -> None:
    evidence_dir = PROFILE_DIR.parents[0] / "evidence" / "ds4"
    bakeoff = load_bakeoff(evidence_dir / "bakeoff.json").model_dump()
    baseline = load_baseline(evidence_dir / "live-baseline.json").model_dump()
    assert bakeoff["selection_policy"]["eligible"] == "greedy lanes passing hard gates"
    eligible = {
        name: result
        for name, result in bakeoff["results"].items()
        if result["hard_gate_passed"] and result["sampling"] == "greedy"
    }
    winner = min(
        eligible,
        key=lambda name: (
            eligible[name]["tools_p50_seconds"],
            -eligible[name]["decode_tok_per_second"],
            -eligible[name]["x4_aggregate_tok_per_second"],
        ),
    )
    assert winner == "A2"
    assert bakeoff["promoted"] == winner
    assert bakeoff["results"]["A2"]["status"] == "passed"
    assert bakeoff["units"]["decode_tok_per_second"] == "tokens/second"
    assert baseline["capture_date"] == "2026-08-27"
    assert baseline["rollback_verified"] is False
    assert baseline["active_vllm_build"] == "0.25.2.dev0+g752a3a504.d20260714"
    assert all(node["node_id"].startswith("anonymous-") for node in baseline["nodes"])
    for path in (evidence_dir / "bakeoff.json", evidence_dir / "live-baseline.json"):
        text = path.read_text()
        assert "/home/" not in text
        assert "192.168." not in text


def test_public_artifacts_contain_no_private_identifiers() -> None:
    root = PROFILE_DIR.parents[0]
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    paths = [
        root / name
        for name in tracked
        if Path(name).suffix in {".md", ".yaml", ".json"}
        or Path(name).name in {"NOTICE", "LICENSE"}
    ]
    forbidden = re.compile(
        r"10\.(?:\d{1,3}\.){2}\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\."
        r"\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|localhost|127\.0\.0\.1"
        r"|/home/|/Users/|bletort|ssh spark|spark2|spark-99f0|dgx-spark-2",
        re.IGNORECASE,
    )
    assert all(not forbidden.search(path.read_text()) for path in paths)
    assert any(path.name == "SECURITY.md" for path in paths)
    assert "DGX Spark" in (root / "README.md").read_text()


def test_qualified_profile_rejects_unresolved_pins(tmp_path: Path) -> None:
    path = tmp_path / "qualified.yaml"
    path.write_text(
        """schema_version: "1"
status: qualified
model:
  name: Example
  repository: example/model
  revision: UNRESOLVED
runtime:
  engine: sglang
  image: example/image
  image_digest: UNRESOLVED
  runtime_revision: UNRESOLVED
serving: {tensor_parallel: 2, max_context: 4096, concurrency: 1, kv_dtype: auto, eager: false}
launch:
  rank_0: {role: leader, node_ref: node-0, command_env: {PORT: "8000"}}
  rank_1: {role: worker, node_ref: node-1, command_env: {PORT: "8001"}}
health: {endpoint: /health, expected_status: 200}
rollback_target: null
"""
    )
    with pytest.raises(ProfileError, match="unresolved"):
        validate_profile(path)


def test_qualified_profile_rejects_mutable_model_revision(tmp_path: Path) -> None:
    path = tmp_path / "mutable.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("status: draft", "status: qualified")
    source = source.replace("rollback_verified: false", "rollback_verified: true")
    source = source.replace("rollback_receipt: null", RECEIPT_YAML)
    source = source.replace("revision: 9e165c30e2704aec5d9d593cce3eebd58bbef1cb", "revision: v1")
    path.write_text(source)
    with pytest.raises(ProfileError, match="immutable"):
        validate_profile(path)


def test_qualified_profile_rejects_mutable_runtime_revision(tmp_path: Path) -> None:
    path = tmp_path / "mutable-runtime.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("status: draft", "status: qualified")
    source = source.replace("rollback_verified: false", "rollback_verified: true")
    source = source.replace("rollback_receipt: null", RECEIPT_YAML)
    source = source.replace(
        "revision: 9e165c30e2704aec5d9d593cce3eebd58bbef1cb", f"revision: {'a' * 40}"
    )
    source = source.replace(
        "runtime_revision: 47503f8e38dadd4dededca798150db2619594fce", "runtime_revision: v1"
    )
    path.write_text(source)
    with pytest.raises(ProfileError, match="immutable"):
        validate_profile(path)


@pytest.mark.parametrize("value", ["sha256:short", "not-a-revision"])
def test_rejects_malformed_revision(tmp_path: Path, value: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        f"""schema_version: "1"
status: draft
model:
  name: Example
  repository: example/model
  revision: {value}
runtime:
  engine: sglang
  image: example/image
  image_digest: sha256:{"a" * 64}
  runtime_revision: v1
serving: {{tensor_parallel: 2, max_context: 4096, concurrency: 1, kv_dtype: auto, eager: false}}
launch:
  rank_0: {{role: leader, node_ref: node-0, command_env: {{PORT: "8000"}}}}
  rank_1: {{role: worker, node_ref: node-1, command_env: {{PORT: "8001"}}}}
health: {{endpoint: /health, expected_status: 200}}
rollback_target: null
"""
    )
    with pytest.raises(ProfileError):
        validate_profile(path)


def test_rejects_malformed_digest(tmp_path: Path) -> None:
    path = tmp_path / "bad-digest.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    path.write_text(source.replace("image_digest: sha256:", "image_digest: sha256:short # "))
    with pytest.raises(ProfileError, match="image_digest"):
        validate_profile(path)


def test_rejects_unknown_fields(tmp_path: Path) -> None:
    path = PROFILE_DIR / "ds4-flash-0731.yaml"
    content = path.read_text().replace("status: draft", "status: draft\nextra: nope")
    altered = tmp_path / "unknown.yaml"
    altered.write_text(content)
    with pytest.raises(ProfileError, match="extra"):
        load_profile(altered)


def test_render_is_deterministic_and_redacts_environment() -> None:
    profile = load_profile(PROFILE_DIR / "qwen38-flash-next-sglang.yaml")
    first = render_profile(profile)
    second = render_profile(profile)
    assert first == second
    assert "ssh " not in first
    assert "REDACTED" in first
    assert "node-0" in first


def test_render_escapes_hostile_strings() -> None:
    profile = load_profile(PROFILE_DIR / "ds4-flash-0731.yaml")
    profile.model.name = "name\n$(touch /tmp/pwned); 'quoted'"
    profile.model.repository = "repo with spaces/$(echo bad)"
    profile.runtime.engine = "engine; echo bad"
    profile.launch.rank_0.command_env = {"BAD KEY;$(echo bad)\n": "secret"}
    rendered = render_profile(profile)
    assert "name\\n" in rendered
    assert "\n$(touch" not in rendered
    assert "\nengine; echo" not in rendered
    assert "secret" not in rendered
    syntax = subprocess.run(
        ["bash", "-n"], input=rendered, text=True, capture_output=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr


@pytest.mark.parametrize(
    "name",
    [
        "ds4-flash-0731.yaml",
        "qwen38-flash-next-sglang.yaml",
        "qwen38-flash-next-vllm-control.yaml",
        "glm53-flash-vllm.yaml",
    ],
)
def test_committed_profiles_are_valid_drafts(name: str) -> None:
    profile = load_profile(PROFILE_DIR / name)
    assert profile.status == "draft"
