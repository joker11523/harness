"""session_log.py 的行为测试。

跑法（项目根目录下）：
    F:/anaconda/envs/deepseek-harness-python/python.exe -m pytest -v
"""
import json

import pytest

from agent_framework.events import (
    EVENT_ADAPTER,
    TurnStart,
    UserMessage,
    ToolCall,
    ToolResultEvent,
)
from agent_framework.session_log import SessionLog


@pytest.fixture
def make_log(tmp_path):
    """每个用例独立临时目录（pytest 自动清理），互不污染。"""

    def _make(session_id="s1"):
        return SessionLog(session_id=session_id, logdir_path=str(tmp_path))

    return _make


def _sample_events():
    """3 条不同类型的样例事件（覆盖判别联合体的多个分支）。"""
    return [
        TurnStart(session_id="s1", turn_id="t1"),
        UserMessage(session_id="s1", content="你好"),
        ToolCall(session_id="s1", call_id="c1", tool_name="shell", args={"cmd": "dir"}),
    ]


# ---------------------------------------------------------------------------
# append：分配序号 + 内存 + 落盘
# ---------------------------------------------------------------------------

def test_append_assigns_monotonic_unique_seq(make_log):
    """append 分配的 seq 严格递增且无重复（append-only 日志的审计前提）。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)

    seqs = [e.seq for e in log._events]
    assert seqs == sorted(set(seqs))  # 严格递增（无重复、单调）
    assert all(s >= 0 for s in seqs)  # 起点合理（当前实现从 0 起）


def test_append_does_not_mutate_caller_event(make_log):
    """append 不得修改调用方传入的原对象（原对象 seq 保持 -1 占位）。"""
    log = make_log()
    original = UserMessage(session_id="s1", content="你好")

    log.append(original)

    assert original.seq == -1


def test_append_writes_jsonl_lines(make_log):
    """每次 append 在 jsonl 文件里追加一行合法 JSON。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)

    with open(log.jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f.read().splitlines() if line.strip()]

    assert len(lines) == 3
    for line in lines:
        json.loads(line)  # 每行都必须是合法 JSON（不是 repr 字符串）


def test_jsonl_lines_reparse_to_same_types(make_log):
    """落盘的每一行能被 EVENT_ADAPTER 解析回正确的事件子类（写读对称）。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)

    with open(log.jsonl_path, "r", encoding="utf-8") as f:
        lines = [line for line in f.read().splitlines() if line.strip()]

    reparsed = [EVENT_ADAPTER.validate_json(line) for line in lines]
    assert [type(e) for e in reparsed] == [TurnStart, UserMessage, ToolCall]
    assert reparsed[1].content == "你好"
    assert reparsed[2].args == {"cmd": "dir"}


def test_append_creates_logdir_if_missing(tmp_path):
    """目标目录不存在时，SessionLog 自己创建。"""
    logdir = tmp_path / "sessions" / "nested"
    log = SessionLog(session_id="s9", logdir_path=str(logdir))
    log.append(UserMessage(session_id="s9", content="hi"))

    assert (logdir / "s9.jsonl").exists()


# ---------------------------------------------------------------------------
# replay：从文件重建历史
# ---------------------------------------------------------------------------

def test_replay_rebuilds_identical_event_list(make_log):
    """replay：新实例从文件重建出与写入前逐字段相等的事件序列。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)
    log.append(ToolResultEvent(session_id="s1", call_id="c1", tool_name="shell", result="ok"))

    expected = log._events           # append 后实际存进内存的副本（seq 已分配）

    fresh = make_log()               # 全新实例（模拟进程重启）
    rebuilt = fresh.replay()         # ← replay 未实现时这条会红

    assert len(rebuilt) == len(expected)
    for got, expect in zip(rebuilt, expected):
        assert type(got) is type(expect)   # 类型逐一对应
        assert got == expect               # pydantic 按字段比较，逐字段相等


def test_replay_then_append_continues_seq(make_log):
    """replay 之后继续 append：seq 必须接续文件中的历史，不得回卷或重复。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)
    max_seq_in_file = max(e.seq for e in log._events)

    fresh = make_log()
    fresh.replay()
    fresh.append(UserMessage(session_id="s1", content="继续"))

    last = fresh._events[-1]
    assert last.seq > max_seq_in_file   # 新事件的 seq 必须大于文件里已有的最大 seq


def test_replay_rejects_corrupted_line(make_log):
    """坏行必须 fail loud（带上下文报错），不能静默跳过或吞掉。"""
    log = make_log()
    log.append(UserMessage(session_id="s1", content="好数据"))

    # 前置：干净文件必须能正常回放（replay 未实现时在这里就红，避免假绿）
    make_log().replay()

    # 手工写入一行非法 JSON，模拟文件损坏
    with open(log.jsonl_path, "a", encoding="utf-8") as f:
        f.write("{{这不是JSON\n")

    fresh = make_log()
    with pytest.raises(Exception):
        fresh.replay()


# ---------------------------------------------------------------------------
# replay 修复：崩溃遗留的孤儿 tool/call 自动补结果
# ---------------------------------------------------------------------------

def test_replay_repairs_open_tool_call(make_log):
    """有 tool/call 无 tool/result（进程中断）：replay 后自动补一条 is_error 结果。"""
    log = make_log()
    log.append(UserMessage(session_id="s1", content="开始"))
    log.append(ToolCall(session_id="s1", call_id="c1", tool_name="shell", args={"cmd": "dir"}))
    # 故意不写 c1 的 result，模拟崩溃

    fresh = make_log()          # 模拟进程重启
    events = fresh.replay()

    repaired = [e for e in events if e.type == "tool/result" and e.call_id == "c1"]
    assert len(repaired) == 1
    assert repaired[0].is_error is True
    assert repaired[0].tool_name == "shell"

    # 修复结果已落盘：再开一个实例回放，不应重复补
    again = make_log()
    again_events = again.replay()
    assert len([e for e in again_events if e.type == "tool/result" and e.call_id == "c1"]) == 1


def test_replay_does_not_repair_paired_calls(make_log):
    """正常配对的调用：replay 不得凭空补结果。"""
    log = make_log()
    log.append(ToolCall(session_id="s1", call_id="c9", tool_name="shell", args={}))
    log.append(ToolResultEvent(session_id="s1", call_id="c9", tool_name="shell", result="ok"))

    fresh = make_log()
    events = fresh.replay()
    results = [e for e in events if e.type == "tool/result" and e.call_id == "c9"]
    assert len(results) == 1
    assert results[0].is_error is False
