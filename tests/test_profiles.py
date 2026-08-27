import json
import subprocess
from pathlib import Path

import pytest

from drflex_lab.profiles import ProfileError, load_profile, validate_profile
from drflex_lab.render import render_profile

PROFILE_DIR = Path(__file__).parents[1] / "profiles"


def test_loads_valid_draft_profile() -> None:
    profile = load_profile(PROFILE_DIR / "ds4-flash-0731.yaml")
    assert profile.status == "draft"
    assert profile.model.name == "DS4 Flash 0731"


def test_ds4_profile_contains_verified_provenance_and_serving_settings() -> None:
    profile = load_profile(PROFILE_DIR / "ds4-flash-0731.yaml")
    assert profile.model.repository == "deepseek-ai/DeepSeek-V4-Flash-0731"
    assert profile.model.revision.startswith("9e165c30")
    assert profile.recipe.revision.startswith("a462a9e5")
    assert profile.runtime.image_digest.startswith("sha256:a8394849")
    assert profile.serving.max_model_length == 1_048_576
    assert profile.serving.max_num_seqs == 6
    assert profile.serving.max_num_batched_tokens == 8_192
    assert profile.serving.speculative_tokens == 6
    assert profile.qualification.rollback_verified is False


def test_non_draft_profile_requires_completed_rollback_receipt(tmp_path: Path) -> None:
    path = tmp_path / "qualified.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("status: draft", "status: qualified")
    source = source.replace("rollback_verified: false", "rollback_verified: true")
    path.write_text(source)
    assert validate_profile(path).status == "qualified"

    path.write_text(source.replace("rollback_verified: true", "rollback_verified: false"))
    with pytest.raises(ProfileError, match="rollback"):
        validate_profile(path)


def test_ds4_evidence_is_machine_readable_and_sanitized() -> None:
    evidence_dir = PROFILE_DIR.parents[0] / "evidence" / "ds4"
    bakeoff = json.loads((evidence_dir / "bakeoff.json").read_text())
    baseline = json.loads((evidence_dir / "live-baseline.json").read_text())
    assert bakeoff["promoted"] == "A2"
    assert bakeoff["results"]["A2"]["status"] == "passed"
    assert bakeoff["units"]["decode_tok_per_second"] == "tokens/second"
    assert baseline["rollback_verified"] is False
    assert all(node["node_id"].startswith("anonymous-") for node in baseline["nodes"])
    for path in (evidence_dir / "bakeoff.json", evidence_dir / "live-baseline.json"):
        text = path.read_text()
        assert "/home/" not in text
        assert "192.168." not in text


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
    source = source.replace(
        "revision: 9e165c30e2704aec5d9d593cce3eebd58bbef1cb", "revision: v1"
    )
    path.write_text(source)
    with pytest.raises(ProfileError, match="immutable"):
        validate_profile(path)


def test_qualified_profile_rejects_mutable_runtime_revision(tmp_path: Path) -> None:
    path = tmp_path / "mutable-runtime.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("status: draft", "status: qualified")
    source = source.replace("rollback_verified: false", "rollback_verified: true")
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
