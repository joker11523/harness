"""render.py 的渲染行为测试。

验证目标：事件序列渲染后"人能观察"——语义标签、参数/结果摘要、
耗时、树状缩进、统计行，以及 json 保底输出与日志同构。
"""
from datetime import datetime, timedelta, timezone

from agent_framework.events import (
    AssistantMessage,
    ContextCompacted,
    EVENT_ADAPTER,
    StepEnd,
    StepStart,
    ToolCall,
    ToolResultEvent,
    TurnEnd,
    TurnStart,
    UserMessage,
)
from agent_framework.render import (
    fmt_duration,
    render_events,
    render_events_json,
    render_tool_result,
    render_tool_started,
    summarize_args,
    summarize_result,
    supports_color,
)

NOW = datetime(2026, 11, 23, 12, 0, 0, tzinfo=timezone.utc)


def _at(ms: float) -> datetime:
    return NOW + timedelta(milliseconds=ms)


def _with_seq(events: list, start: int = 0) -> list:
    """给测试剧本分配 seq（真实运行时由 SessionLog.append 分配）。"""
    return [e.model_copy(update={"seq": start + i}) for i, e in enumerate(events)]


def _sample_events() -> list:
    """一轮含工具调用的完整事件剧本（ts 手工编排，耗时可断言）。"""
    return _with_seq([
        TurnStart(session_id="s1", turn_id="t1", ts=_at(0)),
        UserMessage(session_id="s1", content="帮我看看目录", ts=_at(10)),
        StepStart(session_id="s1", step_id="t1-s1", ts=_at(20)),
        AssistantMessage(session_id="s1", content="我看一下目录内容", ts=_at(60)),
        ToolCall(session_id="s1", call_id="c1", tool_name="list_dir",
                 args={"path": "."}, ts=_at(100)),
        ToolResultEvent(session_id="s1", call_id="c1", tool_name="list_dir",
                        result={"path": ".",
                                "entries": [{"name": "a"}, {"name": "b"}]},
                        ts=_at(300)),
        StepEnd(session_id="s1", step_id="t1-s1", ts=_at(320)),
        StepStart(session_id="s1", step_id="t1-s2", ts=_at(340)),
        AssistantMessage(session_id="s1", content="目录里有 a、b 两项", ts=_at(600)),
        StepEnd(session_id="s1", step_id="t1-s2", ts=_at(620)),
        TurnEnd(session_id="s1", turn_id="t1", ts=_at(700)),
    ])


# ---------------------------------------------------------------------------
# 基础格式化
# ---------------------------------------------------------------------------

def test_fmt_duration():
    assert fmt_duration(0.05) == "50ms"
    assert fmt_duration(1.234) == "1.2s"
    assert fmt_duration(12.0) == "12.0s"
    assert fmt_duration(63) == "1m03s"
    assert fmt_duration(None) == "-"


def test_summarize_args():
    assert summarize_args({"path": ".", "offset": 1}) == 'path="." offset=1'
    assert summarize_args({}) == ""
    assert summarize_args(None) == ""
    long_value = "x" * 80
    text = summarize_args({"content": long_value}, limit=20)
    assert len(text) <= 20 and text.endswith("…")


def test_summarize_result_common_shapes():
    # 字典型工具结果：提取观察点字段
    out = summarize_result({"path": "src", "entries": [{"n": 1}] * 5})
    assert "src" in out and "5 条目" in out
    out = summarize_result({"exit_code": 0, "stdout": "hello\nworld"})
    assert "exit 0" in out
    out = summarize_result({"total_lines": 100, "start_line": 1, "end_line": 50})
    assert "第 1-50 行/共 100 行" in out
    out = summarize_result({"hits": [1, 2], "files_scanned": 7, "truncated": True})
    assert "2 处命中" in out and "扫描 7 文件" in out and "已截断" in out
    # 字符串/标量/空
    assert summarize_result("plain text") == "plain text"
    assert summarize_result(None) == "∅"
    assert summarize_result(True) == "成功"
    assert summarize_result([1, 2, 3]).startswith("3 项")
    # 未知键字典不炸：退化为键名列表
    out = summarize_result({"foo": "bar"})
    assert "foo" in out


# ---------------------------------------------------------------------------
# 实时过程行
# ---------------------------------------------------------------------------

def test_render_tool_lines_plain():
    started = render_tool_started(
        {"call_id": "c1", "tool_name": "read_file", "args": {"path": "a.py"}}, color=False
    )
    assert started == '→ 调用 read_file(path="a.py")'

    ok = render_tool_result(
        {"call_id": "c1", "tool_name": "read_file", "result": {"total_lines": 10},
         "is_error": False, "duration": 0.12}, color=False
    )
    assert ok.startswith("✓ 完成 read_file") and "共 10 行" in ok and "120ms" in ok

    bad = render_tool_result(
        {"call_id": "c2", "tool_name": "read_file", "result": "file not found",
         "is_error": True, "duration": 0.02}, color=False
    )
    assert bad.startswith("✗ 失败 read_file") and "file not found" in bad


def test_render_tool_lines_color():
    text = render_tool_started(
        {"call_id": "c1", "tool_name": "x", "args": {}}, color=True
    )
    assert "\x1b[" in text
    text = render_tool_result(
        {"call_id": "c1", "tool_name": "x", "result": "ok", "is_error": True,
         "duration": 1}, color=True
    )
    assert "\x1b[31m" in text  # 失败红色


def test_supports_color_off_with_no_color(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    assert supports_color() is False
    monkeypatch.setenv("NO_COLOR", "")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert supports_color() is True


# ---------------------------------------------------------------------------
# 树状审计视图
# ---------------------------------------------------------------------------

def test_render_events_tree_structure():
    out = render_events(_sample_events(), color=False)
    assert "轮次 1" in out
    assert "用户    帮我看看目录" in out
    assert "助手    我看一下目录内容" in out
    assert "→ 调用  list_dir(path=\".\")" in out
    assert "✓ 完成  list_dir · " in out and "2 条目" in out and "200ms" in out
    assert "步骤 1 · 300ms" in out      # step1 耗时 320-20
    assert "步骤 2 · 280ms" in out      # step2 耗时 620-340
    assert "└─ 结束 · 2 步 · 1 次工具调用 · 700ms" in out
    assert "统计: 1 轮 · 2 步 · 1 次工具调用" in out


def test_render_events_error_and_injection():
    events = [
        TurnStart(session_id="s1", turn_id="t1", ts=_at(0)),
        UserMessage(session_id="s1", content="删掉所有文件", ts=_at(5)),
        StepStart(session_id="s1", step_id="t1-s1", ts=_at(10)),
        ToolCall(session_id="s1", call_id="c1", tool_name="run_command",
                 args={"command": "rm -rf /"}, ts=_at(20)),
        ToolResultEvent(session_id="s1", call_id="c1", tool_name="run_command",
                        result="禁止删除命令", is_error=True, ts=_at(30)),
        UserMessage(session_id="s1", content="请勿重复调用",
                    source="repeat-tool-reminder", ts=_at(40)),
        StepEnd(session_id="s1", step_id="t1-s1", ts=_at(50)),
        TurnEnd(session_id="s1", turn_id="t1", ts=_at(60)),
    ]
    out = render_events(events, color=False)
    assert "✗ 失败  run_command · 禁止删除命令" in out
    assert "注入[repeat-tool-reminder]" in out
    assert "1 次失败" in out


def test_render_events_compacted():
    events = [
        TurnStart(session_id="s1", turn_id="t1", ts=_at(0)),
        ContextCompacted(session_id="s1", summary="此前讨论了目录结构",
                         covered_until_seq=17, ts=_at(1)),
        UserMessage(session_id="s1", content="继续", ts=_at(2)),
        AssistantMessage(session_id="s1", content="好的", ts=_at(3)),
        TurnEnd(session_id="s1", turn_id="t1", ts=_at(4)),
    ]
    out = render_events(events, color=False)
    assert "⟲ 压缩" in out and "seq ≤ 17" in out and "此前讨论了目录结构" in out


def test_render_events_empty():
    assert render_events([], color=False) == "（会话还没有事件）"


def test_render_events_json_roundtrip():
    events = _sample_events()
    text = render_events_json(events)
    lines = [line for line in text.splitlines() if line]
    assert len(lines) == len(events)
    for line in lines:
        parsed = EVENT_ADAPTER.validate_json(line)  # 与落盘 JSONL 同构可解析
        assert parsed.seq >= 0
