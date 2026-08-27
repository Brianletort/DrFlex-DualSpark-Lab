# DrFlex Dual Spark Lab

This repository is a portable, side-effect-free control plane for sequentially
describing a model bakeoff across two DGX Spark GB10 nodes. It stores typed YAML
profiles and renders rank commands for review; it does not connect to nodes,
start containers, or claim benchmark results.

The initial experimental profiles cover DS4 Flash 0731, Qwen3.8-Flash-Next
with SGLang, Qwen3.8-Flash-Next with vLLM control, and GLM-5.3-Flash with vLLM.
All are drafts and contain unresolved pins where provenance has not been
verified. Inclusion is not an endorsement of any model, engine, or vendor.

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
