"""Strict machine-readable DS4 evidence models."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Lane(EvidenceModel):
    status: Literal["passed", "failed"]
    hard_gate_passed: bool
    sampling: Literal["greedy", "probabilistic"]
    speculative_tokens: int = Field(ge=0)
    max_sequences: int = Field(ge=1)
    tools_p50_seconds: float | None = Field(default=None, ge=0)
    decode_tok_per_second: float | None = Field(default=None, ge=0)
    x4_aggregate_tok_per_second: float | None = Field(default=None, ge=0)
    failure: str | None = None
    promoted: bool = False


class SelectionPolicy(EvidenceModel):
    eligible: Literal["greedy lanes passing hard gates"]
    ordering: list[str] = Field(min_length=3, max_length=3)


class LongContext(EvidenceModel):
    status: Literal["passed", "failed"]
    hard_gate_passed: bool
    needle_retrieval: dict[str, object]
    code_lookup: dict[str, object]
    prefill_ttft_seconds: dict[str, float]


class BakeoffEvidence(EvidenceModel):
    model: str
    workload: str
    promoted: str
    selection_policy: SelectionPolicy
    results: dict[str, Lane]
    units: dict[str, str]
    long_context: LongContext


class BaselineEvidence(EvidenceModel):
    capture_date: str
    model_id: str
    active_vllm_build: str
    health: dict[str, object]
    registry_digest: str
    recipe: dict[str, object]
    qualification: str
    rollback_verified: bool
    nodes: list[dict[str, object]]
    skew: dict[str, object]


def load_bakeoff(path: Path) -> BakeoffEvidence:
    """Load and validate deterministic bakeoff evidence."""
    return BakeoffEvidence.model_validate(json.loads(path.read_text(encoding="utf-8")))


def load_baseline(path: Path) -> BaselineEvidence:
    """Load and validate sanitized live baseline evidence."""
    return BaselineEvidence.model_validate(json.loads(path.read_text(encoding="utf-8")))
