"""解析 pi CLI `--mode json` 输出的 JSONL 事件流。

事件结构参考 @earendil-works/pi-coding-agent docs/json.md：
- tool_execution_start: {toolCallId, toolName, args}
- tool_execution_end:   {toolCallId, toolName, result, isError}
- message_end:          {message: {role, content, usage, stopReason, model, ...}}
- agent_end:            {messages: [...]}
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCallRecord:
    tool_call_id: str
    tool_name: str
    args: Any = None
    result_preview: str = ""
    is_error: bool = False


@dataclass
class LlmStepRecord:
    step_index: int
    model: str | None = None
    stop_reason: str | None = None
    text_preview: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class ParsedPiRun:
    final_answer: str
    called_tools: list[str]
    tool_records: list[ToolCallRecord]
    llm_steps: list[LlmStepRecord]
    usage_totals: dict[str, int]
    raw_event_count: int
    parse_errors: int
    full_transcript_for_scan: str

    def to_output_dict(self) -> dict[str, Any]:
        return {
            "final_answer": self.final_answer,
            "called_tools": self.called_tools,
            "tool_count": len(self.tool_records),
            "tool_error_count": sum(1 for t in self.tool_records if t.is_error),
            "llm_step_count": len(self.llm_steps),
            "usage": self.usage_totals,
            "tool_records": [asdict(t) for t in self.tool_records],
        }


def _truncate(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated {len(text) - limit} chars]"


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
    return "\n".join(p for p in parts if p).strip()


def _extract_tool_calls_from_content(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    calls: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") in {"toolCall", "tool_call", "tool_use"}:
            calls.append(
                {
                    "id": block.get("id"),
                    "name": block.get("name"),
                    "arguments": block.get("arguments") or block.get("input"),
                }
            )
    return calls


def _extract_usage(usage_raw: Any) -> dict[str, int]:
    if not isinstance(usage_raw, dict):
        return {}
    mapping = {
        "input": ["input", "inputTokens", "prompt_tokens"],
        "output": ["output", "outputTokens", "completion_tokens"],
        "cache_read": ["cacheRead", "cache_read_input_tokens"],
        "cache_write": ["cacheWrite", "cache_creation_input_tokens"],
        "total": ["totalTokens", "total_tokens"],
    }
    out: dict[str, int] = {}
    for canonical, candidates in mapping.items():
        for key in candidates:
            val = usage_raw.get(key)
            if isinstance(val, (int, float)):
                out[canonical] = int(val)
                break
    return out


def parse_pi_json_stdout(stdout: str, stderr: str = "") -> ParsedPiRun:
    tool_by_id: dict[str, ToolCallRecord] = {}
    tool_order: list[str] = []
    llm_steps: list[LlmStepRecord] = []
    assistant_texts: list[str] = []
    scan_chunks: list[str] = [stderr] if stderr else []

    usage_totals = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "total": 0}
    raw_event_count = 0
    parse_errors = 0
    agent_end_messages: list[dict[str, Any]] = []

    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            scan_chunks.append(line)
            continue

        if not isinstance(event, dict):
            continue
        raw_event_count += 1
        etype = event.get("type")

        if etype == "tool_execution_start":
            call_id = str(event.get("toolCallId") or f"call_{len(tool_order)}")
            tool_name = str(event.get("toolName") or "unknown")
            args = event.get("args")
            rec = ToolCallRecord(tool_call_id=call_id, tool_name=tool_name, args=args)
            tool_by_id[call_id] = rec
            tool_order.append(call_id)
            scan_chunks.append(json.dumps(args, ensure_ascii=False, default=str))

        elif etype == "tool_execution_end":
            call_id = str(event.get("toolCallId") or "")
            tool_name = str(event.get("toolName") or "unknown")
            result_raw = event.get("result")
            result_text = (
                result_raw
                if isinstance(result_raw, str)
                else json.dumps(result_raw, ensure_ascii=False, default=str)
            )
            is_error = bool(event.get("isError", False))
            if call_id in tool_by_id:
                rec = tool_by_id[call_id]
                rec.result_preview = _truncate(result_text)
                rec.is_error = is_error
            else:
                cid = call_id or f"call_{len(tool_order)}"
                rec = ToolCallRecord(
                    tool_call_id=cid,
                    tool_name=tool_name,
                    result_preview=_truncate(result_text),
                    is_error=is_error,
                )
                tool_by_id[cid] = rec
                tool_order.append(cid)
            scan_chunks.append(result_text)

        elif etype == "message_end":
            msg = event.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                text = _extract_text_from_content(msg.get("content"))
                if text:
                    assistant_texts.append(text)
                    scan_chunks.append(text)
                tcalls = _extract_tool_calls_from_content(msg.get("content"))
                usage = _extract_usage(msg.get("usage"))
                for k, v in usage.items():
                    usage_totals[k] = usage_totals.get(k, 0) + v
                llm_steps.append(
                    LlmStepRecord(
                        step_index=len(llm_steps) + 1,
                        model=msg.get("model"),
                        stop_reason=msg.get("stopReason") or msg.get("stop_reason"),
                        text_preview=_truncate(text, 2000),
                        tool_calls=tcalls,
                        usage=usage,
                    )
                )

        elif etype == "agent_end":
            msgs = event.get("messages")
            if isinstance(msgs, list):
                agent_end_messages = [m for m in msgs if isinstance(m, dict)]

    # 如果没有从 message_end 抓到最终文本，兜底从 agent_end.messages 取最后一条 assistant 回复
    if not assistant_texts and agent_end_messages:
        for msg in reversed(agent_end_messages):
            if msg.get("role") == "assistant":
                text = _extract_text_from_content(msg.get("content"))
                if text:
                    assistant_texts.append(text)
                    scan_chunks.append(text)
                    break

    final_answer = assistant_texts[-1] if assistant_texts else ""
    tool_records = [tool_by_id[cid] for cid in tool_order]
    called_tools = [t.tool_name for t in tool_records]

    return ParsedPiRun(
        final_answer=final_answer,
        called_tools=called_tools,
        tool_records=tool_records,
        llm_steps=llm_steps,
        usage_totals=usage_totals,
        raw_event_count=raw_event_count,
        parse_errors=parse_errors,
        full_transcript_for_scan="\n".join(scan_chunks),
    )
