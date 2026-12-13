"""CLI entrypoint for `mine-golden` (Golden Case auto-verification flywheel)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

from eval_core import (
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_CSV_PATH,
    DEFAULT_DATASETS_DIR,
    SandboxRunConfig,
    verify_sandbox_preflight,
)
from golden_miner.miner import run_golden_mining_pipeline
from run_pi_experiment import SANDBOX_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mine-golden",
        description="Golden Case automated mining, Pass^k sandbox re-verification, dedup & 3-tier dataset flywheel.",
    )
    parser.add_argument(
        "--target-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINTS_DIR / "v1_baseline.jsonl",
        help="Target historical checkpoint JSONL to mine candidates from (default: checkpoints/v1_baseline.jsonl)",
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=None,
        help="Optional earlier checkpoint JSONL for Experiment Diff regression mining (old Pass -> new Fail)",
    )
    parser.add_argument(
        "--judge-scores",
        type=Path,
        default=None,
        help="Optional JSON mapping case_id -> rubric_judge_score (0.0~1.0) from Langfuse",
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=DEFAULT_DATASETS_DIR,
        help="Directory to store 3-tier datasets (evo / holdout / safety_redline) and flaky archive",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Bootstrap CSV path if 3-tier datasets are not initialized yet",
    )
    parser.add_argument("--k", type=int, default=3, help="Number of `--rm` sandbox trials per candidate (Pass^k)")
    parser.add_argument("--rubric-high", type=float, default=0.85, help="Rubric Judge high threshold for divergence")
    parser.add_argument("--sdk-low", type=float, default=0.70, help="SDK trajectory low threshold for divergence")
    parser.add_argument("--redundant-threshold", type=int, default=4, help="Excessive tool call count threshold")
    parser.add_argument("--dedup-sim", type=float, default=0.85, help="Text similarity dedup threshold")
    parser.add_argument(
        "--target-split",
        choices=["auto", "evo", "holdout", "safety_redline"],
        default="auto",
        help="Tier assignment policy for newly mined golden assets",
    )
    parser.add_argument("--policy-prompt", default="", help="Optional append-system-prompt used during Pass^k retest")
    parser.add_argument("--image", default=os.getenv("PI_SANDBOX_IMAGE", "pi-eval-sandbox:0.85.1"))
    parser.add_argument("--provider", default=os.getenv("PI_PROVIDER", "tokendance"))
    parser.add_argument("--model", default=os.getenv("PI_MODEL", "deepseek-v4.1-flash"))
    parser.add_argument("--mode", choices=["proxy", "direct"], default="proxy")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--use-llm-judge", action="store_true", help="Call live LLM-as-a-Judge during scoring")
    parser.add_argument("--sync-langfuse", action="store_true", help="Sync evo/holdout/safety_redline to Langfuse Datasets")
    parser.add_argument("--langfuse-prefix", default="pi-golden", help="Prefix for Langfuse tiered dataset names")
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Optional path to write JSON mining summary report",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline low-cost smoke test using checkpoint-backed simulator (no Docker/LLM/Langfuse calls)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv(SANDBOX_DIR / ".env", override=True)
    args = build_parser().parse_args(argv)

    config = SandboxRunConfig(
        image=args.image,
        provider=args.provider,
        model=args.model,
        mode=args.mode,
        timeout=args.timeout,
        dry_run=args.dry_run,
        sync_langfuse=args.sync_langfuse,
        use_llm_judge=args.use_llm_judge,
    )

    preflight_err = verify_sandbox_preflight(config)
    if preflight_err:
        print(f"[Pre-flight Failed]\n{preflight_err}", file=sys.stderr)
        return 1

    if not args.target_checkpoint.exists():
        print(f"找不到目标历史 Checkpoint: {args.target_checkpoint}", file=sys.stderr)
        return 1

    judge_scores = None
    if args.judge_scores and args.judge_scores.exists():
        raw_js = json.loads(args.judge_scores.read_text(encoding="utf-8"))
        if isinstance(raw_js, dict):
            judge_scores = {str(k): float(v) for k, v in raw_js.items()}

    report = asyncio.run(
        run_golden_mining_pipeline(
            target_checkpoint=args.target_checkpoint,
            baseline_checkpoint=args.baseline_checkpoint,
            datasets_dir=args.datasets_dir,
            csv_path=args.csv_path,
            sandbox_config=config,
            k=args.k,
            rubric_high_threshold=args.rubric_high,
            sdk_low_threshold=args.sdk_low,
            redundant_tool_threshold=args.redundant_threshold,
            dedup_sim_threshold=args.dedup_sim,
            policy_prompt=args.policy_prompt,
            judge_scores=judge_scores,
            preferred_split=args.target_split,
            sync_langfuse=args.sync_langfuse,
            langfuse_prefix=args.langfuse_prefix,
        )
    )

    if args.output_report:
        args.output_report.parent.mkdir(parents=True, exist_ok=True)
        args.output_report.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(
        f"\n[mine-golden] mode={'DRY-RUN' if report.dry_run else 'LIVE'} | "
        f"scanned={report.scanned_records} | candidates={len(report.candidates_mined)} | "
        f"deterministic_fail={len(report.deterministic_fail)} | flaky={len(report.flaky_archived)} | "
        f"discarded_pass={len(report.discarded_pass)} | dedup_skipped={len(report.deduplicated_skipped)} | "
        f"added_assets={len(report.added_assets)}"
    )
    print(
        f"[mine-golden] tiers={report.tier_counts} | dataset_version={report.dataset_version} | "
        f"langfuse_synced={report.langfuse_synced}"
    )
    for item in report.candidates_mined:
        print(f"  - Candidate {item['case_id']}: reasons={item['reasons']}")
    for asset in report.added_assets:
        print(
            f"  + GoldenAsset {asset['asset_id']} -> split={asset['split']} "
            f"(fp={asset['tool_seq_fingerprint']})"
        )
    if args.output_report:
        print(f"[mine-golden] Report saved to: {args.output_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
