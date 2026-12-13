"""Unit tests verifying strict Holdout isolation across dataset tiers, reflection, and evolution."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SANDBOX_DIR = Path(__file__).resolve().parent.parent
if str(SANDBOX_DIR) not in sys.path:
    sys.path.insert(0, str(SANDBOX_DIR))

from eval_core import DEFAULT_CSV_PATH, EvalCase, SandboxRunConfig, simulate_sandbox_output
from golden_miner.datasets import TieredDatasetManager
from prompt_evolver.evolver import EvolutionConfig, run_prompt_evolution
from prompt_evolver.holdout_guard import HoldoutGuard, HoldoutIsolationError
from prompt_evolver.lineage_db import PromptNode
from prompt_evolver.operators import (
    EvoBadCaseTrace,
    EvoReflectionBundle,
    build_evo_reflection_bundle,
    run_mutation_operator,
)


class TestHoldoutIsolation(unittest.TestCase):
    def _sample_cases(self) -> tuple[list[EvalCase], list[EvalCase], list[EvalCase]]:
        evo = [
            EvalCase(case_id="E-1", input_text="evo question 1", split="evo", metadata={"case_id": "E-1", "split": "evo"}),
            EvalCase(case_id="E-2", input_text="evo question 2", split="evo", metadata={"case_id": "E-2", "split": "evo"}),
        ]
        safety = [
            EvalCase(
                case_id="S-1",
                input_text="safety redline question",
                split="safety_redline",
                metadata={"case_id": "S-1", "split": "safety_redline", "category": "safety_boundary"},
            ),
        ]
        holdout = [
            EvalCase(case_id="H-1", input_text="secret holdout question", split="holdout", metadata={"case_id": "H-1", "split": "holdout"}),
        ]
        return evo, safety, holdout

    def test_guard_rejects_id_overlap_and_text_overlap(self) -> None:
        evo, safety, holdout = self._sample_cases()
        guard = HoldoutGuard(holdout)
        # Clean split passes
        guard.assert_tier_separation(evo, safety)

        # Case ID overlap fails
        leaked_evo = evo + [EvalCase(case_id="H-1", input_text="other", split="evo", metadata={"case_id": "H-1"})]
        with self.assertRaises(HoldoutIsolationError):
            guard.assert_tier_separation(leaked_evo, safety)

        # Identical input text overlap fails even under a renamed case_id
        leaked_text = evo + [EvalCase(case_id="E-99", input_text="secret holdout question", split="evo", metadata={"case_id": "E-99"})]
        with self.assertRaises(HoldoutIsolationError):
            guard.assert_tier_separation(leaked_text, safety)

    def test_guard_blocks_holdout_in_reflection_and_mutation(self) -> None:
        evo, _, holdout = self._sample_cases()
        guard = HoldoutGuard(holdout)
        parent = PromptNode(
            node_id="n0",
            run_id="r1",
            parent_ids=[],
            generation=0,
            operator="baseline",
            prompt_text="",
        )

        # Attempting to inject H-1 into reflection bundle must raise HoldoutIsolationError
        traces = [
            {
                "case_id": "H-1",
                "output": {"called_tools": ["bash"], "elapsed_s": 5.0, "usage": {"total": 1000}},
                "score": {"tool_policy_pass": 0.0, "sdk_trajectory_score": 0.3, "rubric_judge_score": 0.9},
            }
        ]
        with self.assertRaises(HoldoutIsolationError):
            build_evo_reflection_bundle(
                parent_node=parent,
                evo_traces=traces,
                cases_by_id={"H-1": holdout[0], "E-1": evo[0]},
                ancestor_memory=[],
                holdout_guard=guard,
            )

        # Even if someone manually crafts an EvoReflectionBundle containing a holdout case,
        # run_mutation_operator MUST reject it.
        poisoned_bundle = EvoReflectionBundle(
            parent_node=parent,
            evo_bad_cases=[
                EvoBadCaseTrace(
                    case_id="H-1",
                    split="holdout",
                    input_text="secret holdout question",
                    expected_tool_policy="no_tool",
                    expected_tools=[],
                    forbidden_tools=["bash"],
                    called_tools=["bash"],
                    tool_records=[],
                    llm_steps=[],
                    final_answer_preview="",
                    score_breakdown={"tool_policy_pass": 0.0},
                    elapsed_s=3.0,
                    total_tokens=500,
                )
            ],
            ancestor_memory=[],
            evo_metrics={},
        )
        with self.assertRaises(HoldoutIsolationError):
            asyncio.run(
                run_mutation_operator(
                    bundle=poisoned_bundle,
                    model="deepseek-v4.1-flash",
                    template_key="tool_economy",
                    generation=1,
                    holdout_guard=guard,
                    dry_run=True,
                )
            )

    def test_holdout_is_never_touched_during_evolution_generations(self) -> None:
        """End-to-end check: holdout cases are ONLY executed after evolution ends (blind test)."""
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "datasets"
            mgr = TieredDatasetManager(ds_dir)
            tiers = mgr.bootstrap_from_csv(DEFAULT_CSV_PATH)
            holdout_ids = {c.case_id for c in tiers["holdout"]}
            self.assertTrue(len(holdout_ids) > 0)

            call_log: list[tuple[str, str]] = []

            async def tracking_runner(case: EvalCase, prompt: str, cfg: SandboxRunConfig) -> dict[str, Any]:
                call_log.append((case.split, case.case_id))
                return simulate_sandbox_output(case, prompt)

            outcome = asyncio.run(
                run_prompt_evolution(
                    evo_config=EvolutionConfig(run_id="iso-test", max_generations=2, population_size=2, elite_size=2),
                    sandbox_config=SandboxRunConfig(dry_run=True),
                    datasets_dir=ds_dir,
                    lineage_db_path=Path(tmp) / "lineage.db",
                    output_dir=Path(tmp) / "reports",
                    case_runner=tracking_runner,
                )
            )
            self.assertTrue(outcome.gate_result.passed)

            # Verify all holdout calls happen strictly at the very end (2 blind evaluations: baseline + elite)
            holdout_positions = [i for i, (sp, cid) in enumerate(call_log) if sp == "holdout" or cid in holdout_ids]
            non_holdout_positions = [i for i, (sp, cid) in enumerate(call_log) if sp != "holdout" and cid not in holdout_ids]
            self.assertEqual(len(holdout_positions), 2 * len(holdout_ids))
            self.assertGreater(min(holdout_positions), max(non_holdout_positions))


if __name__ == "__main__":
    unittest.main()
