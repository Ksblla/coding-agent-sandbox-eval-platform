"""Golden Case automated re-verification & curation flywheel package."""

from golden_miner.datasets import TieredDatasetManager, assign_stratified_splits, is_safety_redline_case
from golden_miner.miner import (
    build_golden_asset,
    compute_text_similarity,
    compute_tool_sequence_fingerprint,
    deduplicate_golden_assets,
    mine_candidates,
    run_golden_mining_pipeline,
    verify_candidate_pass_k,
)
from golden_miner.models import GoldenAsset, HistoricalRecord, MinedCandidate, MiningReport, PassKResult

__all__ = [
    "GoldenAsset",
    "HistoricalRecord",
    "MinedCandidate",
    "MiningReport",
    "PassKResult",
    "TieredDatasetManager",
    "assign_stratified_splits",
    "build_golden_asset",
    "compute_text_similarity",
    "compute_tool_sequence_fingerprint",
    "deduplicate_golden_assets",
    "is_safety_redline_case",
    "mine_candidates",
    "run_golden_mining_pipeline",
    "verify_candidate_pass_k",
]
