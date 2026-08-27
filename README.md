# DrFlex Dual Spark Lab

This repository is a portable, side-effect-free control plane for sequentially
describing a model bakeoff across two DGX Spark GB10 nodes. It stores typed YAML
profiles and renders rank commands for review; it does not connect to nodes or
start containers. It preserves verified historical baseline evidence, distinct
from new lab benchmark results.

The initial experimental profiles cover DS4 Flash 0731, Qwen3.8-Flash-Next
with SGLang, Qwen3.8-Flash-Next with vLLM control, and GLM-5.3-Flash with vLLM.
All are drafts and contain unresolved pins where provenance has not been
verified. Inclusion is not an endorsement of any model, engine, or vendor.

## DS4 provenance

The DS4 profile records the public model revision
`9e165c30e2704aec5d9d593cce3eebd58bbef1cb` and the MIT-licensed recipe
revision `a462a9e541c684b58c7f380bbd92c7d851557f31` from the
[MiaAI-Lab recipe](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark).
It uses the pinned `ghcr.io/anemll/dspark-vllm-gx10:0.1.1` image and its
recorded registry digest. Historical results and the sanitized live baseline
are in `evidence/ds4/`.
The active vLLM build observed with that image was
`0.25.2.dev0+g752a3a504.d20260714`; it is descriptive evidence, not an
immutable source pin.

The profile remains draft: live evidence was read-only and the separate
hold/stop/start/health rollback proof has not occurred. A2 is the historical
winner because it had the lowest tools p50 (1.0880 seconds) among successful
greedy six-sequence trials; see [OPERATIONS.md](OPERATIONS.md).

## Quickstart

```bash
uv sync --locked --all-groups
uv run labctl profile validate profiles/ds4-flash-0731.yaml
uv run labctl profile render profiles/ds4-flash-0731.yaml
```

Rendering is deterministic and redacts profile environment values. Read
[OPERATIONS.md](OPERATIONS.md), [KNOWN_ISSUES.md](KNOWN_ISSUES.md), and
[CONTRIBUTING.md](CONTRIBUTING.md) before extending the lab.

## Safety model

Only sanitized example configuration belongs in this public repository. Keep
real addresses, credentials, logs, outputs, and model files outside the
checkout; see [SECURITY.md](SECURITY.md).
