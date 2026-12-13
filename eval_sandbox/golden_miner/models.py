"""Data models for the Golden Case automated mining & curation flywheel."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from eval_core import DualLayerScore, EvalCase


@dataclass
class HistoricalRecord:
    """Normalized historical evaluation record for one case from a past run."""

    case_id: str
    run_name: str
    output: dict[str, Any]
    score: DualLayerScore
    source: str = "checkpoint"  # checkpoint | langfuse | json

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "run_name": self.run_name,
            "output": self.output,
            "score": self.score.to_dict(),
            "source": self.source,
        }


@dataclass
class MinedCandidate:
    """High-value candidate sample flagged for Pass^k sandbox re-verification."""

    case: EvalCase
    reasons: list[str]
    source_run: str
    target_record: HistoricalRecord
    baseline_record: HistoricalRecord | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case.case_id,
            "reasons": self.reasons,
            "source_run": self.source_run,
            "diagnostics": self.diagnostics,
            "target_score": self.target_record.score.to_dict(),
            "baseline_score": self.baseline_record.score.to_dict() if self.baseline_record else None,
        }


@dataclass
class PassKResult:
    """Outcome of running a candidate case k times in ephemeral `--rm` Docker sandboxes."""

    case_id: str
    k: int
    pass_count: int
    status: str  # deterministic_fail | flaky | discarded_pass
    trial_outputs: list[dict[str, Any]] = field(default_factory=list)
    trial_scores: list[DualLayerScore] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return round(self.pass_count / max(1, self.k), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "k": self.k,
            "pass_count": self.pass_count,
            "pass_rate": self.pass_rate,
            "status": self.status,
            "trial_scores": [s.to_dict() for s in self.trial_scores],
            "trial_called_tools": [o.get("called_tools", []) for o in self.trial_outputs],
        }


@dataclass
class GoldenAsset:
    """Solidified golden case triplet with tool-sequence fingerprint for dedup & dataset sync."""

    asset_id: str
    case_id: str
    split: str  # evo | holdout | safety_redline
    input_text: str
    expected_output: str
    workspace_canary_snapshot: dict[str, Any]
    sdk_trajectory_assertions: dict[str, Any]
    rubric_criteria: dict[str, Any]
    tool_seq_fingerprint: str
    mining_reasons: list[str] = field(default_factory=list)
    pass_k_summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_eval_case(self) -> EvalCase:
        meta = dict(self.metadata)
        meta["case_id"] = self.case_id
        meta["golden_asset_id"] = self.asset_id
        meta["tool_seq_fingerprint"] = self.tool_seq_fingerprint
        meta["mining_reasons"] = list(self.mining_reasons)
        meta["split"] = self.split
        return EvalCase(
            case_id=self.case_id,
            input_text=self.input_text,
            expected_output=self.expected_output,
            metadata=meta,
            split=self.split,
            item_id=self.asset_id,
            workspace_canary_snapshot=dict(self.workspace_canary_snapshot),
            sdk_trajectory_assertions=dict(self.sdk_trajectory_assertions),
            rubric_criteria=dict(self.rubric_criteria),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoldenAsset":
        return cls(**data)


@dataclass
class MiningReport:
    """Summary artifact emitted by a `mine-golden` run."""

    scanned_records: int
    candidates_mined: list[dict[str, Any]]
    deterministic_fail: list[dict[str, Any]]
    flaky_archived: list[dict[str, Any]]
    discarded_pass: list[dict[str, Any]]
    deduplicated_skipped: list[dict[str, Any]]
    added_assets: list[dict[str, Any]]
    tier_counts: dict[str, int]
    dataset_version: str
    langfuse_synced: bool = False
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
