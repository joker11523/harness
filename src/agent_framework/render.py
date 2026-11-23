"""事件显示渲染层：把 SessionEvent 序列变成"人能观察"的输出。

## 解决什么问题

``/events`` 老版本只打印 ``3 step/start`` 这种裸类型标签：看不出谁说了什么、
工具调了什么参数、结果是成是败、耗时多少——审计等于对着密文做算术。

本模块提供两套渲染：

1. **树状审计视图**（``render_events``）：按 轮次 → 步骤 分组缩进，每条事件
   一行语义化摘要（用户/助手说了什么、工具带了什么参数、结果如何、耗时多少），
   末尾给统计。``/events`` 用它。
2. **实时过程行**（``render_tool_started`` / ``render_tool_result``）：
   turn 进行中把每次工具调用/结果即时打成一行，REPL 里能"看到 agent 在干什么"。

设计约定：
- 渲染层是**纯函数**：只吃事件/数据，返回字符串，不做 IO、不改状态；
- 原始事实仍以 SessionLog JSONL 为准（``/events json`` 可看原始审计）；
  本层只是投影，绝不反向影响日志；
- 颜色默认跟随终端（``NO_COLOR`` 关、非 tty 关），调用方可显式开/关。
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from typing import Any

from agent_framework.events import (
    AssistantMessage,
    ContextCompacted,
    StepEnd,
    StepStart,
    ToolCall,
    ToolResultEvent,
    TurnEnd,
    TurnStart,
    UserMessage,
)

DEFAULT_WIDTH = 100          # 单行内容截断长度（字符数）
DEFAULT_ARG_WIDTH = 48      # 参数摘要截断
_DEFAULT_RESULT_WIDTH = 80  # 结果摘要截断


# ---------------------------------------------------------------------------
# 颜色
# ---------------------------------------------------------------------------

class _C:
    """ANSI 转义集合。color=False 时全部退化为空串（输出即纯文本）。"""

    def __init__(self, enabled: bool) -> None:
        self.bold = "\x1b[1m" if enabled else ""
        self.dim = "\x1b[2m" if enabled else ""
        self.green = "\x1b[32m" if enabled else ""
        self.red = "\x1b[31m" if enabled else ""
        self.yellow = "\x1b[33m" if enabled else ""
        self.cyan = "\x1b[36m" if enabled else ""
        self.reset = "\x1b[0m" if enabled else ""


def supports_color() -> bool:
    """终端是否用颜色：NO_COLOR 优先关，tty 才开（重定向/管道输出纯文本）。"""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return sys.stdout.isatty()
    except Exception:  # pragma: no cover - 防御异常环境
        return False


# ---------------------------------------------------------------------------
# 基础格式化
# ---------------------------------------------------------------------------

def fmt_duration(seconds: float | None) -> str:
    """秒 → 人类可读时长：0.08s / 1.2s / 2m03s。"""
    if seconds is None:
        return "-"
    if seconds < 0:
        seconds = 0.0
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes}m{sec:02d}s"


def fmt_time(ts: datetime) -> str:
    """事件时间戳 → 本地 HH:MM:SS（审计定位用；绝对值仍以日志为准）。"""
    try:
        local = ts.astimezone()
        return local.strftime("%H:%M:%S")
    except Exception:  # pragma: no cover
        return str(ts)


def _clip(text: str, limit: int) -> str:
    """单行化并截断：换行压成空格，超长打省略号标记。"""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"


def summarize_args(args: dict | None, limit: int = DEFAULT_ARG_WIDTH) -> str:
    """参数摘要：{"path": ".", "offset": 1} → ``path="." offset=1``。"""
    if not args:
        return ""
    parts: list[str] = []
    for key, value in args.items():
        if isinstance(value, str):
            shown = value if len(value) <= 32 else value[:31] + "…"
            parts.append(f'{key}="{shown}"')
        elif isinstance(value, bool):
            parts.append(f"{key}={str(value).lower()}")
        else:
            parts.append(f"{key}={value}")
    return _clip(" ".join(parts), limit)


def summarize_result(result: Any, limit: int = _DEFAULT_RESULT_WIDTH) -> str:
    """结果摘要：按常见结构化字段提取观察点，最后统一截断。

    规则刻意通用（键驱动），不按工具硬编码——新插件的结果也能直接可读。
    """
    if result is None:
        return "∅"
    if isinstance(result, bool):
        return "成功" if result else "失败"
    if isinstance(result, (int, float)):
        return str(result)
    if isinstance(result, str):
        return _clip(result, limit)
    if isinstance(result, list):
        if not result:
            return "空列表"
        return _clip(f"{len(result)} 项: " + summarize_result(result[0], 40), limit)
    if isinstance(result, dict):
        parts: list[str] = []
        if isinstance(result.get("path"), str):
            parts.append(result["path"])
        if "exit_code" in result:
            parts.append(f"exit {result['exit_code']}")
        entries = result.get("entries")
        if isinstance(entries, list):
            parts.append(f"{len(entries)} 条目")
        hits = result.get("hits")
        if isinstance(hits, list):
            parts.append(f"{len(hits)} 处命中")
        if "total_lines" in result:
            start, end = result.get("start_line"), result.get("end_line")
            if isinstance(start, int) and isinstance(end, int) and start <= end:
                parts.append(f"第 {start}-{end} 行/共 {result['total_lines']} 行")
            else:
                parts.append(f"共 {result['total_lines']} 行")
        if "bytes_written" in result:
            parts.append(f"写入 {result['bytes_written']} B")
        if "replacements" in result:
            parts.append(f"{result['replacements']} 处替换")
        if "files_scanned" in result:
            parts.append(f"扫描 {result['files_scanned']} 文件")
        content = result.get("content")
        if isinstance(content, str) and content:
            parts.append(f"{content.count(chr(10)) + 1} 行内容")
        if not parts:
            parts = list(result.keys()) or ["(空对象)"]
        if result.get("truncated"):
            parts.append("已截断")
        return _clip(" · ".join(str(p) for p in parts), limit)
    return _clip(str(result), limit)


# ---------------------------------------------------------------------------
# 实时过程行（turn 进行中打印）
# ---------------------------------------------------------------------------

def render_tool_started(payload: dict, *, color: bool = False) -> str:
    """``tool/started`` → ``→ list_dir(path=".")``。"""
    c = _C(color)
    name = str(payload.get("tool_name", "?"))
    args_text = summarize_args(payload.get("args") or {})
    return f"{c.cyan}→ 调用 {name}({args_text}){c.reset}"


def render_tool_result(payload: dict, *, color: bool = False) -> str:
    """``tool/result`` → ``✓ list_dir · 5 条目 · 0.2s``（失败为 ✗ 红色）。"""
    c = _C(color)
    name = str(payload.get("tool_name", "?"))
    summary = summarize_result(payload.get("result"))
    duration = fmt_duration(payload.get("duration"))
    if payload.get("is_error"):
        return f"{c.red}✗ 失败 {name} · {summary} · {duration}{c.reset}"
    return f"{c.green}✓ 完成 {name} · {summary} · {duration}{c.reset}"


# ---------------------------------------------------------------------------
# 树状审计视图（/events）
# ---------------------------------------------------------------------------

def _durations_by_ts(events: list[Any]) -> dict[str, dict]:
    """扫描一遍，算出每个 turn/step/工具调用的耗时（ts 差）。

    返回 {step_id: {"duration": float}}，工具耗时由 call/result 的 ts 差现算。
    """
    turn_start_ts: dict[str, datetime] = {}
    turn_end_ts: dict[str, datetime] = {}
    step_span: dict[str, dict] = {}
    for e in events:
        if isinstance(e, TurnStart):
            turn_start_ts[e.turn_id] = e.ts
        elif isinstance(e, TurnEnd):
            turn_end_ts[e.turn_id] = e.ts
        elif isinstance(e, StepStart):
            step_span[e.step_id] = {"start": e.ts}
        elif isinstance(e, StepEnd):
            span = step_span.get(e.step_id)
            if span is not None:
                span["end"] = e.ts
    for span in step_span.values():
        end = span.get("end")
        span["duration"] = (
            (end - span["start"]).total_seconds()
            if isinstance(end, datetime)
            else None
        )
    return step_span


def _tool_durations(events: list[Any]) -> dict[str, float]:
    """call_id → 耗时（tool/call ts 与 tool/result ts 的差）。"""
    call_ts: dict[str, datetime] = {}
    durations: dict[str, float] = {}
    for e in events:
        if isinstance(e, ToolCall):
            call_ts[e.call_id] = e.ts
        elif isinstance(e, ToolResultEvent):
            started = call_ts.get(e.call_id)
            if isinstance(started, datetime):
                durations[e.call_id] = (e.ts - started).total_seconds()
    return durations


def render_events(events: list[Any], *, color: bool = False,
                  width: int = DEFAULT_WIDTH) -> str:
    """事件序列 → 树状审计文本（轮次 → 步骤两级缩进 + 末尾统计）。"""
    c = _C(color)
    step_span = _durations_by_ts(events)
    tool_dur = _tool_durations(events)

    lines: list[str] = []
    turn_no = 0
    in_turn = False
    turn_steps = 0
    turn_calls = 0
    turn_errors = 0

    total_turns = 0
    total_steps = 0
    total_calls = 0
    total_errors = 0

    def end_turn_line(e_ts: datetime, start_ts: datetime | None) -> None:
        dur = (
            (e_ts - start_ts).total_seconds()
            if isinstance(start_ts, datetime)
            else None
        )
        parts = [f"{turn_steps} 步"]
        if turn_calls:
            parts.append(f"{turn_calls} 次工具调用")
        if turn_errors:
            parts.append(f"{turn_errors} 次失败")
        parts.append(fmt_duration(dur))
        lines.append(f"└─ 结束 · " + " · ".join(parts))

    pending_turn_start_ts: datetime | None = None
    for e in events:
        if isinstance(e, TurnStart):
            if in_turn:  # 崩溃恢复场景：上一轮没有 turn/end
                lines.append("└─ （轮次中断，无 turn/end）")
            turn_no += 1
            in_turn = True
            turn_steps = 0
            turn_calls = 0
            turn_errors = 0
            pending_turn_start_ts = e.ts
            lines.append(
                f"{c.bold}▶ 轮次 {turn_no} · {fmt_time(e.ts)} · {e.turn_id}{c.reset} "
                f"{c.dim}──────────{c.reset}"
            )
        elif isinstance(e, TurnEnd):
            if in_turn:
                end_turn_line(e.ts, pending_turn_start_ts)
                total_turns += 1
                total_steps += turn_steps
                total_calls += turn_calls
                total_errors += turn_errors
                lines.append("")  # 轮次之间空一行
            in_turn = False
            turn_steps = 0  # 轮计数归零：进行中轮次与已结束轮次不重复统计
            turn_calls = 0
            turn_errors = 0
        elif isinstance(e, UserMessage):
            if e.source == "user":
                head = f"{c.bold}用户{c.reset}"
            else:
                head = f"{c.yellow}注入[{e.source}]{c.reset}"
            lines.append(f"│ {head}    {_clip(e.content, width)}")
        elif isinstance(e, AssistantMessage):
            lines.append(f"│ 助手    {_clip(e.content, width)}")
        elif isinstance(e, StepStart):
            turn_steps += 1
            dur = fmt_duration(step_span.get(e.step_id, {}).get("duration"))
            lines.append(f"│ ○ 步骤 {turn_steps} · {dur}")
        elif isinstance(e, StepEnd):
            pass  # 耗时已并入 StepStart 行
        elif isinstance(e, ToolCall):
            turn_calls += 1
            lines.append(
                f"│   {c.cyan}→ 调用{c.reset}  {e.tool_name}"
                f"({summarize_args(e.args)})"
            )
        elif isinstance(e, ToolResultEvent):
            dur = fmt_duration(tool_dur.get(e.call_id))
            summary = summarize_result(e.result, width - 40)
            if e.is_error:
                turn_errors += 1
                lines.append(f"│   {c.red}✗ 失败{c.reset}  {e.tool_name} · {summary} · {dur}")
            else:
                lines.append(f"│   {c.green}✓ 完成{c.reset}  {e.tool_name} · {summary} · {dur}")
        elif isinstance(e, ContextCompacted):
            lines.append(
                f"{c.yellow}⟲ 压缩{c.reset}    seq ≤ {e.covered_until_seq} 的历史已替换为摘要"
                f"（{_clip(e.summary, 40)}…）"
            )
        else:  # 未知事件类型：保底显示 type，不丢事实
            lines.append(f"│ ? {getattr(e, 'type', type(e).__name__)}")

    if in_turn:
        lines.append("└─ （轮次进行中）")

    if not events:
        return "（会话还没有事件）"

    stats = [f"{turn_no} 轮", f"{total_steps + turn_steps} 步"]
    calls = total_calls + turn_calls
    errors = total_errors + turn_errors
    if calls:
        stats.append(f"{calls} 次工具调用")
    if errors:
        stats.append(f"{errors} 次失败")
    header = f"{c.bold}统计{c.reset}: " + " · ".join(stats)
    lines.append(header)
    return "\n".join(lines)


def render_events_json(events: list[Any]) -> str:
    """/events json 的原始审计输出：每事件一行 JSON（与落盘 JSONL 同构）。"""
    return "\n".join(e.model_dump_json() for e in events)


__all__ = [
    "DEFAULT_WIDTH",
    "supports_color",
    "fmt_duration",
    "fmt_time",
    "summarize_args",
    "summarize_result",
    "render_tool_started",
    "render_tool_result",
    "render_events",
    "render_events_json",
]
