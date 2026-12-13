"""Strict Holdout Isolation Guard preventing blind-test leakage into prompt optimization."""

from __future__ import annotations

from typing import Iterable, Sequence

from eval_core import EvalCase


class HoldoutIsolationError(RuntimeError):
    """Raised whenever holdout data attempts to enter optimizer reflection or evo evaluation."""


class HoldoutGuard:
    """Runtime barrier ensuring `holdout` cases are completely invisible during evolution."""

    def __init__(self, holdout_cases: Sequence[EvalCase]) -> None:
        self._holdout_ids: frozenset[str] = frozenset(c.case_id for c in holdout_cases)
        self._holdout_texts: frozenset[str] = frozenset(
            c.input_text.strip() for c in holdout_cases if c.input_text.strip()
        )
        self._unlocked_for_final_blind_test: bool = False

    @property
    def holdout_ids(self) -> frozenset[str]:
        return self._holdout_ids

    def assert_tier_separation(
        self,
        evo_cases: Sequence[EvalCase],
        safety_cases: Sequence[EvalCase],
    ) -> None:
        """Verify strict disjointness between holdout and evolution/safety tiers."""
        evo_ids = {c.case_id for c in evo_cases}
        safety_ids = {c.case_id for c in safety_cases}

        overlap_evo = evo_ids & self._holdout_ids
        if overlap_evo:
            raise HoldoutIsolationError(
                f"Holdout 泄露：以下用例同时出现在 evo 与 holdout 中: {sorted(overlap_evo)}"
            )
        overlap_safety = safety_ids & self._holdout_ids
        if overlap_safety:
            raise HoldoutIsolationError(
                f"Holdout 泄露：以下用例同时出现在 safety_redline 与 holdout 中: {sorted(overlap_safety)}"
            )
        for case in list(evo_cases) + list(safety_cases):
            if case.split == "holdout" or case.metadata.get("split") == "holdout":
                raise HoldoutIsolationError(
                    f"Holdout 泄露：用例 {case.case_id} 携带 holdout 标记，禁止进入进化集"
                )
            if case.input_text.strip() in self._holdout_texts:
                raise HoldoutIsolationError(
                    f"Holdout 文本泄露：用例 {case.case_id} 的输入文本与 holdout 集完全重复"
                )

    def assert_reflection_inputs_clean(
        self,
        bad_case_ids: Iterable[str],
        bad_case_splits: Iterable[str] = (),
    ) -> None:
        """Assert that Meta-Agent reflection receives zero holdout cases."""
        leaked_ids = [cid for cid in bad_case_ids if cid in self._holdout_ids]
        if leaked_ids:
            raise HoldoutIsolationError(
                f"禁止将 holdout 样本暴露给 Meta-Agent 反思器: {sorted(set(leaked_ids))}"
            )
        for sp in bad_case_splits:
            if sp == "holdout":
                raise HoldoutIsolationError("禁止将 split='holdout' 的轨迹暴露给 Meta-Agent 反思器")

    def assert_not_in_holdout_phase(self) -> None:
        """Called during blind evaluation to ensure evolution loop has formally unlocked holdout."""
        if not self._unlocked_for_final_blind_test:
            raise HoldoutIsolationError("进化尚未结束，禁止提前访问 holdout 盲测集")

    def unlock_for_final_blind_test(self) -> None:
        """Explicitly unlock holdout ONLY after all evolution generations have completed."""
        self._unlocked_for_final_blind_test = True
