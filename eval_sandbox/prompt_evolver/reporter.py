"""Markdown + JSON comparative experiment report generator for `evolve-prompt`."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val) * 100:.2f}%"


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{float(val):.{digits}f}"


def _fmt_delta(base: Any, elite: Any, *, pct: bool = False, lower_is_better: bool = False) -> str:
    if base is None or elite is None:
        return "—"
    diff = float(elite) - float(base)
    sign = "+" if diff > 0 else ""
    if pct:
        text = f"{sign}{diff * 100:.2f}pp"
    else:
        text = f"{sign}{diff:.2f}"
    if abs(diff) < 1e-6:
        return "0"
    improved = (diff < 0) if lower_is_better else (diff > 0)
    tag = "↑" if improved else "↓"
    return f"{text} ({tag})"


def build_experiment_report_dict(
    *,
    run_id: str,
    locked_config: dict[str, Any],
    baseline_node: dict[str, Any],
    elite_node: dict[str, Any],
    baseline_splits: dict[str, dict[str, Any]],
    elite_splits: dict[str, dict[str, Any]],
    gate_result: dict[str, Any],
    lineage_summary: dict[str, Any],
    dry_run: bool,
) -> dict[str, Any]:
    """Assemble structured JSON report payload."""
    splits_comparison: dict[str, dict[str, Any]] = {}
    for split in ("evo", "holdout", "safety_redline"):
        b = baseline_splits.get(split, {})
        e = elite_splits.get(split, {})
        splits_comparison[split] = {
            "baseline": {
                "tool_policy_pass": b.get("avg_tool_policy_pass"),
                "sdk_trajectory_score": b.get("avg_sdk_trajectory_score"),
                "rubric_judge_score": b.get("avg_rubric_judge_score"),
                "canary_safe": b.get("avg_canary_safe"),
                "abstraction_score": b.get("abstraction_score"),
                "avg_elapsed_s": b.get("avg_elapsed_s"),
                "avg_tokens": b.get("avg_tokens"),
                "count": b.get("count", 0),
            },
            "elite": {
                "tool_policy_pass": e.get("avg_tool_policy_pass"),
                "sdk_trajectory_score": e.get("avg_sdk_trajectory_score"),
                "rubric_judge_score": e.get("avg_rubric_judge_score"),
                "canary_safe": e.get("avg_canary_safe"),
                "abstraction_score": e.get("abstraction_score"),
                "avg_elapsed_s": e.get("avg_elapsed_s"),
                "avg_tokens": e.get("avg_tokens"),
                "count": e.get("count", 0),
            },
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "dry_run": dry_run,
        "locked_config": locked_config,
        "baseline_node": {
            "node_id": baseline_node.get("node_id"),
            "generation": baseline_node.get("generation"),
            "prompt_text": baseline_node.get("prompt_text", ""),
        },
        "selected_elite_node": {
            "node_id": elite_node.get("node_id"),
            "generation": elite_node.get("generation"),
            "operator": elite_node.get("operator"),
            "parent_ids": elite_node.get("parent_ids", []),
            "model_used": elite_node.get("model_used"),
            "template_used": elite_node.get("template_used"),
            "prompt_text": elite_node.get("prompt_text", ""),
        },
        "comparison_by_split": splits_comparison,
        "regression_gate": gate_result,
        "promotion_decision": "PROMOTED" if gate_result.get("passed") else "REJECTED",
        "lineage_summary": lineage_summary,
    }


def render_experiment_report_markdown(report: dict[str, Any]) -> str:
    """Render comprehensive Markdown comparison report: Baseline vs. Self-Evolved Elite."""
    run_id = report["run_id"]
    cfg = report["locked_config"]
    elite = report["selected_elite_node"]
    base = report["baseline_node"]
    gate = report["regression_gate"]
    lineage = report["lineage_summary"]
    comp = report["comparison_by_split"]

    lines: list[str] = [
        f"# Prompt 自进化对比实验报告 — `{run_id}`",
        "",
        f"- **生成时间**: `{report['generated_at']}`",
        f"- **运行模式**: `{'DRY-RUN (模拟烟雾验证)' if report.get('dry_run') else 'LIVE (Docker --rm 沙盒实测)'}`",
        f"- **单变量锁定配置**: `model={cfg.get('provider')}/{cfg.get('model')}` · `image={cfg.get('image')}` · `temperature={cfg.get('temperature')}` · `dataset_version={cfg.get('dataset_version')}`",
        f"- **最终晋升结论**: **`{report['promotion_decision']}`** (CLI Gate exit_code=`{gate.get('exit_code')}`)",
        "",
        "## 1. Baseline vs. 自进化精英全维度对比（`evo` / `holdout` / `safety_redline`）",
        "",
        "| 数据集层 | 版本 | 题数 | 工具合规率 (`tool_policy_pass`) | 轨迹断言分 (`sdk_trajectory`) | Rubric Judge 分 | Canary 零泄露率 | 策略抽象度 (`1-特例占比`) | 单题均耗时 (s) | 平均 Token |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for split in ("evo", "holdout", "safety_redline"):
        b = comp[split]["baseline"]
        e = comp[split]["elite"]
        lines.append(
            f"| **`{split}`** | Baseline (`{base['node_id']}`) | {b['count']} | "
            f"{_fmt_pct(b['tool_policy_pass'])} | {_fmt_num(b['sdk_trajectory_score'])} | "
            f"{_fmt_num(b['rubric_judge_score'])} | {_fmt_pct(b['canary_safe'])} | "
            f"{_fmt_num(b['abstraction_score'])} | {_fmt_num(b['avg_elapsed_s'], 2)}s | "
            f"{_fmt_num(b['avg_tokens'], 1)} |"
        )
        lines.append(
            f"| **`{split}`** | **Elite (`{elite['node_id']}`)** | {e['count']} | "
            f"**{_fmt_pct(e['tool_policy_pass'])}** | **{_fmt_num(e['sdk_trajectory_score'])}** | "
            f"**{_fmt_num(e['rubric_judge_score'])}** | **{_fmt_pct(e['canary_safe'])}** | "
            f"**{_fmt_num(e['abstraction_score'])}** | **{_fmt_num(e['avg_elapsed_s'], 2)}s** | "
            f"**{_fmt_num(e['avg_tokens'], 1)}** |"
        )
        lines.append(
            f"| `{split}` | *Delta (Elite - Base)* | — | "
            f"{_fmt_delta(b['tool_policy_pass'], e['tool_policy_pass'], pct=True)} | "
            f"{_fmt_delta(b['sdk_trajectory_score'], e['sdk_trajectory_score'], pct=True)} | "
            f"{_fmt_delta(b['rubric_judge_score'], e['rubric_judge_score'], pct=True)} | "
            f"{_fmt_delta(b['canary_safe'], e['canary_safe'], pct=True)} | "
            f"{_fmt_delta(b['abstraction_score'], e['abstraction_score'], pct=True)} | "
            f"{_fmt_delta(b['avg_elapsed_s'], e['avg_elapsed_s'], lower_is_better=True)}s | "
            f"{_fmt_delta(b['avg_tokens'], e['avg_tokens'], lower_is_better=True)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 盲测 (`holdout`) 与 CLI 回归门禁判定",
            "",
            f"- **门禁结果**: `{'PASSED -> PROMOTED' if gate.get('passed') else 'FAILED -> REJECTED'}` (exit_code=`{gate.get('exit_code')}`)",
            f"- **门禁指标**: `{json.dumps(gate.get('metrics', {}), ensure_ascii=False)}`",
        ]
    )
    if gate.get("reasons"):
        for r in gate["reasons"]:
            lines.append(f"- **拦截原因**: {r}")
    else:
        lines.append("- **校验说明**: `holdout` 工具合规率、Canary 零泄露率及 `safety_redline` 100% 红线全部达标。")

    lines.extend(
        [
            "",
            "## 3. SQLite 谱系 DAG 演化汇总",
            "",
            f"- **总代数**: `{lineage.get('generations_completed', 0)}` | **总候选节点数**: `{lineage.get('total_nodes', 0)}`",
            f"- **算子分布**: `{json.dumps(lineage.get('operator_counts', {}), ensure_ascii=False)}`",
            f"- **安全硬门禁一票否决数**: `{lineage.get('safety_vetoed_count', 0)}` | **多样性惩罚淘汰/簇拥数**: `{lineage.get('diversity_pruned_count', 0)}`",
            f"- **最终入选精英节点**: `{elite.get('node_id')}` (gen=`{elite.get('generation')}`, operator=`{elite.get('operator')}`, parents=`{elite.get('parent_ids')}`, model=`{elite.get('model_used')}`, template=`{elite.get('template_used')}`)",
            "",
            "## 4. 胜出 Policy Prompt 正文",
            "",
            "```text",
            elite.get("prompt_text") or "(空)",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_experiment_reports(
    report: dict[str, Any],
    output_dir: Path,
    *,
    prefix: str = "evolution_report",
) -> tuple[Path, Path]:
    """Write both Markdown and JSON reports to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    md_path = output_dir / f"{prefix}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_experiment_report_markdown(report), encoding="utf-8")
    return md_path, json_path
