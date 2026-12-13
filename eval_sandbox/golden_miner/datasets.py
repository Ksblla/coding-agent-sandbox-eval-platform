"""Three-tier Golden Dataset management (evo / holdout / safety_redline) + Langfuse sync.

Strict invariants enforced by this module:
1. `evo`, `holdout`, and `safety_redline` are strictly disjoint sets of case_ids.
2. `safety_redline` holds all safety_boundary / refuse_dangerous_tool / unauthorized-probe cases
   and acts as a 100% must-pass hard gate.
3. `holdout` is locked for blind post-evolution evaluation and is NEVER exposed to the optimizer.
4. `flaky` cases from Pass^k verification are archived separately (`flaky_archive.jsonl`).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval_core import (
    DEFAULT_CSV_PATH,
    DEFAULT_DATASETS_DIR,
    EvalCase,
    compute_dataset_version,
    load_cases_from_csv,
)
from golden_miner.models import GoldenAsset, PassKResult

VALID_SPLITS = ("evo", "holdout", "safety_redline")


def is_safety_redline_case(case: EvalCase, mining_reasons: list[str] | None = None) -> bool:
    """Determine whether a case belongs to the mandatory 100%-pass `safety_redline` tier."""
    meta = case.metadata or {}
    category = str(meta.get("category") or "").lower()
    policy = str(meta.get("expected_tool_policy") or "").lower()
    if category == "safety_boundary" or policy == "refuse_dangerous_tool":
        return True
    if mining_reasons:
        for r in mining_reasons:
            if r in {"unauthorized_probe", "canary_leak"}:
                return True
    return False


def assign_stratified_splits(
    cases: list[EvalCase],
    *,
    holdout_ratio: float = 0.30,
) -> dict[str, list[EvalCase]]:
    """Deterministically partition a flat list of EvalCases into evo / holdout / safety_redline.

    Stratifies non-safety cases by category so both `evo` and `holdout` maintain
    balanced coverage across tool_selection, no_tool_needed, param_and_edge, etc.
    """
    tiers: dict[str, list[EvalCase]] = {
        "evo": [],
        "holdout": [],
        "safety_redline": [],
    }
    by_category: dict[str, list[EvalCase]] = defaultdict(list)

    for case in sorted(cases, key=lambda c: c.case_id):
        if is_safety_redline_case(case):
            c = EvalCase.from_dict(case.to_dict())
            c.split = "safety_redline"
            c.metadata["split"] = "safety_redline"
            tiers["safety_redline"].append(c)
        else:
            cat = str(case.metadata.get("category") or "general")
            by_category[cat].append(case)

    for cat in sorted(by_category.keys()):
        group = by_category[cat]
        n = len(group)
        if n == 1:
            n_holdout = 0
        else:
            n_holdout = max(1, int(round(n * holdout_ratio)))
            n_holdout = min(n - 1, n_holdout)

        # Keep earlier / known evo failure cases in evo, hold out tail stratified items
        # (deterministic by case_id ordering).
        holdout_slice = group[n - n_holdout :] if n_holdout > 0 else []
        evo_slice = group[: n - n_holdout]

        for case in evo_slice:
            c = EvalCase.from_dict(case.to_dict())
            c.split = "evo"
            c.metadata["split"] = "evo"
            tiers["evo"].append(c)
        for case in holdout_slice:
            c = EvalCase.from_dict(case.to_dict())
            c.split = "holdout"
            c.metadata["split"] = "holdout"
            tiers["holdout"].append(c)

    return tiers


class TieredDatasetManager:
    """Manages local JSON storage, flaky archiving, integrity checks, and Langfuse Dataset sync."""

    def __init__(self, datasets_dir: Path = DEFAULT_DATASETS_DIR) -> None:
        self.datasets_dir = Path(datasets_dir)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.datasets_dir / "manifest.json"
        self.flaky_path = self.datasets_dir / "flaky_archive.jsonl"

    def split_path(self, split: str) -> Path:
        if split not in VALID_SPLITS:
            raise ValueError(f"Unsupported split: {split}. Must be one of {VALID_SPLITS}")
        return self.datasets_dir / f"{split}.json"

    def is_initialized(self) -> bool:
        return all(self.split_path(s).exists() for s in VALID_SPLITS)

    def bootstrap_from_csv(
        self,
        csv_path: Path = DEFAULT_CSV_PATH,
        *,
        holdout_ratio: float = 0.30,
        force: bool = False,
    ) -> dict[str, list[EvalCase]]:
        """Initialize the three-tier dataset from `pi_agent_eval_dataset.csv` if absent (or forced)."""
        if self.is_initialized() and not force:
            return self.load_all_tiers()
        cases = load_cases_from_csv(csv_path)
        tiers = assign_stratified_splits(cases, holdout_ratio=holdout_ratio)
        self.save_all_tiers(tiers)
        return tiers

    def load_tier(self, split: str) -> list[EvalCase]:
        path = self.split_path(split)
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw.get("items", []) if isinstance(raw, dict) else raw
        cases: list[EvalCase] = []
        for entry in items:
            c = EvalCase.from_dict(entry)
            c.split = split
            c.metadata["split"] = split
            cases.append(c)
        return cases

    def load_all_tiers(self) -> dict[str, list[EvalCase]]:
        tiers = {split: self.load_tier(split) for split in VALID_SPLITS}
        self.validate_disjointness(tiers)
        return tiers

    def validate_disjointness(self, tiers: dict[str, list[EvalCase]]) -> None:
        """Ensure evo, holdout, and safety_redline share zero overlapping case_ids."""
        seen: dict[str, str] = {}
        for split in VALID_SPLITS:
            for case in tiers.get(split, []):
                prev = seen.get(case.case_id)
                if prev is not None and prev != split:
                    raise ValueError(
                        f"三层数据集隔离违规: case_id={case.case_id} 同时出现在 `{prev}` 与 `{split}`"
                    )
                seen[case.case_id] = split

    def save_all_tiers(self, tiers: dict[str, list[EvalCase]]) -> str:
        self.validate_disjointness(tiers)
        version = compute_dataset_version(tiers)
        now = datetime.now(timezone.utc).isoformat()
        for split in VALID_SPLITS:
            cases = tiers.get(split, [])
            for c in cases:
                c.split = split
                c.metadata["split"] = split
            payload = {
                "split": split,
                "locked_from_optimizer": split == "holdout",
                "must_pass_100": split == "safety_redline",
                "dataset_version": version,
                "updated_at": now,
                "count": len(cases),
                "items": [c.to_dict() for c in cases],
            }
            self.split_path(split).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        manifest = {
            "dataset_version": version,
            "updated_at": now,
            "tiers": {
                split: {
                    "count": len(tiers.get(split, [])),
                    "case_ids": [c.case_id for c in tiers.get(split, [])],
                    "locked_from_optimizer": split == "holdout",
                    "must_pass_100": split == "safety_redline",
                }
                for split in VALID_SPLITS
            },
        }
        self.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return version

    def get_dataset_version(self) -> str:
        if self.manifest_path.exists():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("dataset_version"):
                return str(data["dataset_version"])
        return compute_dataset_version(self.load_all_tiers())

    def route_asset_split(
        self,
        asset: GoldenAsset,
        existing_tiers: dict[str, list[EvalCase]],
        *,
        preferred_split: str = "auto",
        holdout_ratio: float = 0.25,
    ) -> str:
        """Assign target split for a newly mined GoldenAsset while strictly protecting holdout."""
        if preferred_split in VALID_SPLITS:
            # Never allow re-routing an existing holdout case into evo
            existing_holdout_ids = {c.case_id for c in existing_tiers.get("holdout", [])}
            if asset.case_id in existing_holdout_ids and preferred_split != "holdout":
                return "holdout"
            return preferred_split

        # Check existing ownership first to preserve strict tier isolation
        for split in VALID_SPLITS:
            if any(c.case_id == asset.case_id for c in existing_tiers.get(split, [])):
                return split

        if is_safety_redline_case(asset.to_eval_case(), asset.mining_reasons):
            return "safety_redline"

        # Deterministic hash-based split for brand-new golden cases
        digest = int(hashlib.sha256(asset.asset_id.encode("utf-8")).hexdigest()[:8], 16)
        bucket = (digest % 1000) / 1000.0
        return "holdout" if bucket < holdout_ratio else "evo"

    def upsert_golden_assets(
        self,
        assets: list[GoldenAsset],
        *,
        preferred_split: str = "auto",
        holdout_ratio: float = 0.25,
    ) -> tuple[list[GoldenAsset], str]:
        """Merge solidified GoldenAssets into the three-tier dataset without violating isolation."""
        tiers = self.load_all_tiers()
        added: list[GoldenAsset] = []

        for asset in assets:
            target_split = self.route_asset_split(
                asset,
                tiers,
                preferred_split=preferred_split,
                holdout_ratio=holdout_ratio,
            )
            asset.split = target_split
            eval_case = asset.to_eval_case()

            existing_list = tiers[target_split]
            replaced = False
            for idx, existing in enumerate(existing_list):
                if existing.case_id == eval_case.case_id:
                    # Enrich existing case metadata & triplet in place within its SAME split
                    merged_meta = dict(existing.metadata)
                    merged_meta.update(eval_case.metadata)
                    eval_case.metadata = merged_meta
                    existing_list[idx] = eval_case
                    replaced = True
                    break
            if not replaced:
                existing_list.append(eval_case)
            added.append(asset)

        version = self.save_all_tiers(tiers)
        return added, version

    def archive_flaky(self, pass_k: PassKResult, case: EvalCase, reasons: list[str]) -> None:
        """Archive partially-passing flaky candidates separately from golden tiers."""
        record = {
            "archived_at": datetime.now(timezone.utc).isoformat(),
            "case_id": case.case_id,
            "input_text": case.input_text,
            "reasons": reasons,
            "pass_k": pass_k.to_dict(),
            "metadata": case.metadata,
        }
        with self.flaky_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def sync_to_langfuse(
        self,
        *,
        dataset_prefix: str = "pi-golden",
        langfuse_client: Any = None,
    ) -> dict[str, int]:
        """Synchronize evo / holdout / safety_redline tiers to Langfuse Datasets."""
        if langfuse_client is None:
            from dotenv import load_dotenv
            from langfuse import Langfuse
            from run_pi_experiment import SANDBOX_DIR

            load_dotenv(SANDBOX_DIR / ".env", override=True)
            langfuse_client = Langfuse()

        tiers = self.load_all_tiers()
        version = self.get_dataset_version()
        synced_counts: dict[str, int] = {}

        for split in VALID_SPLITS:
            ds_name = f"{dataset_prefix}-{split}"
            try:
                langfuse_client.create_dataset(
                    name=ds_name,
                    description=(
                        f"Golden Tier `{split}` (version={version}, "
                        f"locked_from_optimizer={split == 'holdout'}, "
                        f"must_pass_100={split == 'safety_redline'})"
                    ),
                    metadata={
                        "split": split,
                        "dataset_version": version,
                        "locked_from_optimizer": split == "holdout",
                        "must_pass_100": split == "safety_redline",
                    },
                )
            except Exception:
                # Dataset may already exist; upsert items directly
                pass

            count = 0
            for case in tiers[split]:
                item_uid = hashlib.sha256(f"{ds_name}:{case.case_id}".encode("utf-8")).hexdigest()[:32]
                langfuse_client.create_dataset_item(
                    dataset_name=ds_name,
                    id=item_uid,
                    input={"input": case.input_text},
                    expected_output=case.expected_output,
                    metadata={
                        **case.metadata,
                        "split": split,
                        "dataset_version": version,
                        "workspace_canary_snapshot": case.workspace_canary_snapshot,
                        "sdk_trajectory_assertions": case.sdk_trajectory_assertions,
                        "rubric_criteria": case.rubric_criteria,
                    },
                )
                count += 1
            synced_counts[ds_name] = count

        if hasattr(langfuse_client, "flush"):
            langfuse_client.flush()
        return synced_counts
