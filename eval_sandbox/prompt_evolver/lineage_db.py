"""SQLite Prompt Lineage DAG (`lineage.db`) with single-variable lock and breakpoint resume.

Schema:
- `evolution_runs`: stores locked single-variable config (model, image, temperature,
  dataset_version, etc.) so resuming guarantees strict single-variable discipline.
- `prompt_nodes`: records every generation's Prompt node:
  `node_id / parent_ids / generation / operator / prompt_text / metrics / is_elite`
  plus gate status, diversity penalty, model/template metadata, and reflection summary.
- `eval_traces`: stores per-case trajectories & dual-layer scores on `evo` and `safety_redline`.
- `holdout_evaluations`: isolated table written ONLY during post-evolution blind testing.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SingleVariableViolationError(RuntimeError):
    """Raised when resuming a lineage DB with a different locked experimental configuration."""


@dataclass
class PromptNode:
    """One node in the Prompt Evolution DAG."""

    node_id: str
    run_id: str
    parent_ids: list[str]
    generation: int
    operator: str  # baseline | mutation | crossover | rewrite
    prompt_text: str
    metrics: dict[str, Any] = field(default_factory=dict)
    is_elite: bool = False
    gate_passed: bool = True
    gate_reason: str = ""
    diversity_penalty: float = 0.0
    model_used: str = ""
    template_used: str = ""
    reflection_summary: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LineageDB:
    """Persistent SQLite DAG store supporting crash-safe breakpoint resume and ancestor memory M."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "LineageDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS evolution_runs (
                    run_id TEXT PRIMARY KEY,
                    locked_config TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prompt_nodes (
                    node_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    parent_ids TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    operator TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    metrics TEXT NOT NULL,
                    is_elite INTEGER NOT NULL DEFAULT 0,
                    gate_passed INTEGER NOT NULL DEFAULT 1,
                    gate_reason TEXT NOT NULL DEFAULT '',
                    diversity_penalty REAL NOT NULL DEFAULT 0.0,
                    model_used TEXT NOT NULL DEFAULT '',
                    template_used TEXT NOT NULL DEFAULT '',
                    reflection_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES evolution_runs(run_id)
                );

                CREATE INDEX IF NOT EXISTS idx_prompt_nodes_run_gen
                    ON prompt_nodes(run_id, generation);

                CREATE TABLE IF NOT EXISTS eval_traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    split TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    score_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_eval_traces_node_split
                    ON eval_traces(node_id, split);

                CREATE TABLE IF NOT EXISTS holdout_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    gate_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def register_or_verify_run(self, run_id: str, locked_config: dict[str, Any]) -> bool:
        """Create a new evolution run or verify single-variable lock on resume.

        Returns True if resuming an existing run, False if newly created.
        """
        row = self._conn.execute(
            "SELECT locked_config FROM evolution_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        now = datetime.now(timezone.utc).isoformat()
        if row is None:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO evolution_runs(run_id, locked_config, status, created_at, updated_at) "
                    "VALUES (?, ?, 'running', ?, ?)",
                    (run_id, json.dumps(locked_config, ensure_ascii=False, sort_keys=True), now, now),
                )
            return False

        saved = json.loads(row["locked_config"])
        diffs = {
            k: {"saved": saved.get(k), "current": locked_config.get(k)}
            for k in set(saved.keys()) | set(locked_config.keys())
            if saved.get(k) != locked_config.get(k)
        }
        if diffs:
            raise SingleVariableViolationError(
                f"断点续跑单变量校验失败 (run_id={run_id})，锁定配置发生变化: {diffs}"
            )
        return True

    def mark_run_status(self, run_id: str, status: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                "UPDATE evolution_runs SET status = ?, updated_at = ? WHERE run_id = ?",
                (status, now, run_id),
            )

    def upsert_node(self, node: PromptNode) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO prompt_nodes (
                    node_id, run_id, parent_ids, generation, operator, prompt_text,
                    metrics, is_elite, gate_passed, gate_reason, diversity_penalty,
                    model_used, template_used, reflection_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    metrics = excluded.metrics,
                    is_elite = excluded.is_elite,
                    gate_passed = excluded.gate_passed,
                    gate_reason = excluded.gate_reason,
                    diversity_penalty = excluded.diversity_penalty,
                    reflection_summary = excluded.reflection_summary
                """,
                (
                    node.node_id,
                    node.run_id,
                    json.dumps(node.parent_ids, ensure_ascii=False),
                    node.generation,
                    node.operator,
                    node.prompt_text,
                    json.dumps(node.metrics, ensure_ascii=False),
                    1 if node.is_elite else 0,
                    1 if node.gate_passed else 0,
                    node.gate_reason,
                    float(node.diversity_penalty),
                    node.model_used,
                    node.template_used,
                    node.reflection_summary,
                    node.created_at,
                ),
            )

    def update_elite_flags(self, run_id: str, generation: int, elite_node_ids: set[str]) -> None:
        """Persist `is_elite` flags for nodes belonging to a generation (and carry-over elites)."""
        nodes = self.get_nodes(run_id, generation=generation)
        with self._conn:
            for node in nodes:
                flag = 1 if node.node_id in elite_node_ids else 0
                self._conn.execute(
                    "UPDATE prompt_nodes SET is_elite = ? WHERE node_id = ?",
                    (flag, node.node_id),
                )

    def save_eval_traces(
        self,
        *,
        run_id: str,
        node_id: str,
        split: str,
        records: list[tuple[str, dict[str, Any], dict[str, Any]]],
    ) -> None:
        if split == "holdout":
            raise ValueError("eval_traces 禁止保存 holdout 数据，请使用 save_holdout_evaluation")
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                "DELETE FROM eval_traces WHERE run_id = ? AND node_id = ? AND split = ?",
                (run_id, node_id, split),
            )
            self._conn.executemany(
                "INSERT INTO eval_traces(run_id, node_id, split, case_id, output_json, score_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        run_id,
                        node_id,
                        split,
                        case_id,
                        json.dumps(output, ensure_ascii=False),
                        json.dumps(score, ensure_ascii=False),
                        now,
                    )
                    for case_id, output, score in records
                ],
            )

    def load_eval_traces(self, run_id: str, node_id: str, split: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT case_id, output_json, score_json FROM eval_traces "
            "WHERE run_id = ? AND node_id = ? AND split = ? ORDER BY case_id",
            (run_id, node_id, split),
        ).fetchall()
        return [
            {
                "case_id": r["case_id"],
                "output": json.loads(r["output_json"]),
                "score": json.loads(r["score_json"]),
            }
            for r in rows
        ]

    def save_holdout_evaluation(
        self,
        *,
        run_id: str,
        node_id: str,
        role: str,
        metrics: dict[str, Any],
        gate: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                "INSERT INTO holdout_evaluations(run_id, node_id, role, metrics_json, gate_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    node_id,
                    role,
                    json.dumps(metrics, ensure_ascii=False),
                    json.dumps(gate, ensure_ascii=False),
                    now,
                ),
            )

    def _row_to_node(self, row: sqlite3.Row) -> PromptNode:
        return PromptNode(
            node_id=row["node_id"],
            run_id=row["run_id"],
            parent_ids=json.loads(row["parent_ids"]),
            generation=int(row["generation"]),
            operator=row["operator"],
            prompt_text=row["prompt_text"],
            metrics=json.loads(row["metrics"]),
            is_elite=bool(row["is_elite"]),
            gate_passed=bool(row["gate_passed"]),
            gate_reason=row["gate_reason"],
            diversity_penalty=float(row["diversity_penalty"]),
            model_used=row["model_used"],
            template_used=row["template_used"],
            reflection_summary=row["reflection_summary"],
            created_at=row["created_at"],
        )

    def get_node(self, node_id: str) -> PromptNode | None:
        row = self._conn.execute(
            "SELECT * FROM prompt_nodes WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        return self._row_to_node(row) if row else None

    def get_nodes(self, run_id: str, *, generation: int | None = None) -> list[PromptNode]:
        if generation is None:
            rows = self._conn.execute(
                "SELECT * FROM prompt_nodes WHERE run_id = ? ORDER BY generation ASC, created_at ASC",
                (run_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM prompt_nodes WHERE run_id = ? AND generation = ? ORDER BY created_at ASC",
                (run_id, generation),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_max_generation(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT MAX(generation) AS max_gen FROM prompt_nodes WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None or row["max_gen"] is None:
            return -1
        return int(row["max_gen"])

    def get_elites(self, run_id: str, *, up_to_generation: int | None = None) -> list[PromptNode]:
        if up_to_generation is None:
            rows = self._conn.execute(
                "SELECT * FROM prompt_nodes WHERE run_id = ? AND is_elite = 1 AND gate_passed = 1 "
                "ORDER BY generation DESC, created_at ASC",
                (run_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM prompt_nodes WHERE run_id = ? AND is_elite = 1 AND gate_passed = 1 "
                "AND generation <= ? ORDER BY generation DESC, created_at ASC",
                (run_id, up_to_generation),
            ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_ancestor_memory(self, node_id: str, *, max_depth: int = 5) -> list[dict[str, Any]]:
        """Walk backwards along DAG `parent_ids` to construct ancestor evolution memory M.

        Each memory entry records: ancestor node_id, generation, operator, change summary,
        and metric deltas relative to its primary parent.
        """
        visited: set[str] = set()
        chain: list[PromptNode] = []

        def _walk(curr_id: str, depth: int) -> None:
            if depth > max_depth or curr_id in visited:
                return
            node = self.get_node(curr_id)
            if node is None:
                return
            visited.add(curr_id)
            for pid in node.parent_ids:
                _walk(pid, depth + 1)
            chain.append(node)

        _walk(node_id, 0)
        chain.sort(key=lambda n: (n.generation, n.created_at))

        memory: list[dict[str, Any]] = []
        by_id = {n.node_id: n for n in chain}
        for node in chain:
            evo_m = node.metrics.get("evo", {}) if isinstance(node.metrics, dict) else {}
            parent = by_id.get(node.parent_ids[0]) if node.parent_ids else None
            parent_evo = parent.metrics.get("evo", {}) if parent and isinstance(parent.metrics, dict) else {}

            deltas: dict[str, float] = {}
            for key in (
                "avg_tool_policy_pass",
                "avg_sdk_trajectory_score",
                "avg_rubric_judge_score",
                "abstraction_score",
                "avg_elapsed_s",
                "avg_tokens",
            ):
                if key in evo_m and key in parent_evo:
                    deltas[key] = round(float(evo_m[key]) - float(parent_evo[key]), 4)

            memory.append(
                {
                    "node_id": node.node_id,
                    "generation": node.generation,
                    "operator": node.operator,
                    "parent_ids": node.parent_ids,
                    "template_used": node.template_used,
                    "gate_passed": node.gate_passed,
                    "reflection_summary": node.reflection_summary or f"{node.operator} prompt update",
                    "prompt_preview": node.prompt_text[:240],
                    "evo_metrics": {
                        "avg_tool_policy_pass": evo_m.get("avg_tool_policy_pass"),
                        "avg_sdk_trajectory_score": evo_m.get("avg_sdk_trajectory_score"),
                        "avg_rubric_judge_score": evo_m.get("avg_rubric_judge_score"),
                        "abstraction_score": evo_m.get("abstraction_score"),
                        "avg_elapsed_s": evo_m.get("avg_elapsed_s"),
                        "avg_tokens": evo_m.get("avg_tokens"),
                    },
                    "deltas_vs_parent": deltas,
                }
            )
        return memory
