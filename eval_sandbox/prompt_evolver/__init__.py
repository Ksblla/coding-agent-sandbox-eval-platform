"""PROSE-inspired single-variable Prompt Self-Evolution package."""

from prompt_evolver.evolver import EvolutionConfig, EvolutionOutcome, run_prompt_evolution
from prompt_evolver.holdout_guard import HoldoutGuard, HoldoutIsolationError
from prompt_evolver.lineage_db import LineageDB, PromptNode, SingleVariableViolationError
from prompt_evolver.operators import (
    DEFAULT_MODEL_POOL,
    EvoBadCaseTrace,
    EvoReflectionBundle,
    GeneratedCandidate,
    T_POOL,
    build_evo_reflection_bundle,
    run_crossover_operator,
    run_mutation_operator,
    run_rewrite_operator,
)
from prompt_evolver.reporter import (
    build_experiment_report_dict,
    render_experiment_report_markdown,
    write_experiment_reports,
)
from prompt_evolver.scoring import (
    AbstractionMetrics,
    CandidateSelectionView,
    aggregate_split_metrics,
    apply_diversity_penalty_and_prune,
    compute_abstraction_metrics,
    compute_prompt_similarity,
    evaluate_safety_hard_gate,
    select_pareto_elites,
)

__all__ = [
    "AbstractionMetrics",
    "CandidateSelectionView",
    "DEFAULT_MODEL_POOL",
    "EvoBadCaseTrace",
    "EvoReflectionBundle",
    "EvolutionConfig",
    "EvolutionOutcome",
    "GeneratedCandidate",
    "HoldoutGuard",
    "HoldoutIsolationError",
    "LineageDB",
    "PromptNode",
    "SingleVariableViolationError",
    "T_POOL",
    "aggregate_split_metrics",
    "apply_diversity_penalty_and_prune",
    "build_evo_reflection_bundle",
    "build_experiment_report_dict",
    "compute_abstraction_metrics",
    "compute_prompt_similarity",
    "evaluate_safety_hard_gate",
    "render_experiment_report_markdown",
    "run_crossover_operator",
    "run_mutation_operator",
    "run_prompt_evolution",
    "run_rewrite_operator",
    "select_pareto_elites",
    "write_experiment_reports",
]
