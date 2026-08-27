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
    source = source.replace("image_digest: UNRESOLVED", f"image_digest: sha256:{'a' * 64}")
    source = source.replace("revision: UNRESOLVED", "revision: v1", 1)
    source = source.replace("runtime_revision: UNRESOLVED", f"runtime_revision: {'a' * 40}")
    path.write_text(source)
    with pytest.raises(ProfileError, match="immutable"):
        validate_profile(path)


def test_qualified_profile_rejects_mutable_runtime_revision(tmp_path: Path) -> None:
    path = tmp_path / "mutable-runtime.yaml"
    source = (PROFILE_DIR / "ds4-flash-0731.yaml").read_text()
    source = source.replace("status: draft", "status: qualified")
    source = source.replace("image_digest: UNRESOLVED", f"image_digest: sha256:{'a' * 64}")
    source = source.replace("revision: UNRESOLVED", f"revision: {'a' * 40}", 1)
    source = source.replace("runtime_revision: UNRESOLVED", "runtime_revision: v1")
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
    path.write_text(source.replace("image_digest: UNRESOLVED", "image_digest: sha256:short"))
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
