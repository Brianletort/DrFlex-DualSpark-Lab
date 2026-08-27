"""Deterministic, non-executing profile command rendering."""

import shlex

from .profiles import Profile


def _comment_text(value: str) -> str:
    """Keep display-only text on one shell comment line."""
    return value.encode("unicode_escape").decode("ascii").replace("\r", "\\r")


def render_profile(profile: Profile) -> str:
    """Render safe rank commands without network or host side effects."""
    lines = [
        f"# {_comment_text(profile.model.name)} ({_comment_text(profile.runtime.engine)})",
        f"# status: {profile.status}; unresolved pins remain allowed for drafts",
    ]
    for rank, launch in (("rank-0", profile.launch.rank_0), ("rank-1", profile.launch.rank_1)):
        safe_env = " ".join(
            shlex.quote(f"{key}=REDACTED") for key in sorted(launch.command_env)
        )
        command = " ".join(
            [
                "exec",
                "env",
                "--",
                "MODEL_REPOSITORY=" + shlex.quote(profile.model.repository),
                "MODEL_REVISION=" + shlex.quote(profile.model.revision),
                safe_env,
                shlex.quote(profile.runtime.engine),
                "--tensor-parallel",
                str(profile.serving.tensor_parallel),
                "--max-context",
                str(profile.serving.max_context),
                "--rank",
                "0" if rank == "rank-0" else "1",
                "--node",
                shlex.quote(launch.node_ref),
            ]
        )
        lines.append(f"# {rank}")
        lines.append(command)
    return "\n".join(lines) + "\n"
