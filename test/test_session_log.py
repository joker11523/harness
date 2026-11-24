"""session_log.py 的行为测试（sqlite 存储版）。

跑法（项目根目录下）：
    F:/anaconda/envs/deepseek-harness-python/python.exe -m pytest -v
"""
import json
import sqlite3

import pytest

from agent_framework.events import (
    EVENT_ADAPTER,
    TurnStart,
    UserMessage,
    ToolCall,
    ToolResultEvent,
)
from agent_framework.session_log import SESSION_DB_FILENAME, SessionLog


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


def _db(tmp_path):
    return sqlite3.connect(str(tmp_path / SESSION_DB_FILENAME))


def _payloads(tmp_path, session_id="s1"):
    conn = _db(tmp_path)
    try:
        return [row[0] for row in conn.execute(
            "SELECT payload FROM events WHERE session_id = ? ORDER BY seq", (session_id,)
        )]
    finally:
        conn.close()


def _row_count(tmp_path, session_id):
    conn = _db(tmp_path)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM events WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# append：分配序号 + 内存 + 落库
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


def test_append_writes_rows_to_sqlite(make_log, tmp_path):
    """每次 append 在 sqlite 里落一行合法 JSON。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)

    payloads = _payloads(tmp_path)
    assert len(payloads) == 3
    for payload in payloads:
        json.loads(payload)  # 每行都必须是合法 JSON（不是 repr 字符串）
    # 不再产生 jsonl 文件
    assert not list(tmp_path.glob("*.jsonl"))


def test_stored_payloads_reparse_to_same_types(make_log, tmp_path):
    """落库的每一行能被 EVENT_ADAPTER 解析回正确的事件子类（写读对称）。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)

    reparsed = [EVENT_ADAPTER.validate_json(p) for p in _payloads(tmp_path)]
    assert [type(e) for e in reparsed] == [TurnStart, UserMessage, ToolCall]
    assert reparsed[1].content == "你好"
    assert reparsed[2].args == {"cmd": "dir"}


def test_append_creates_logdir_if_missing(tmp_path):
    """目标目录不存在时，SessionLog 自己创建。"""
    logdir = tmp_path / "sessions" / "nested"
    log = SessionLog(session_id="s9", logdir_path=str(logdir))
    log.append(UserMessage(session_id="s9", content="hi"))

    assert (logdir / SESSION_DB_FILENAME).exists()


# ---------------------------------------------------------------------------
# replay：从库重建历史
# ---------------------------------------------------------------------------

def test_replay_rebuilds_identical_event_list(make_log):
    """replay：新实例从库重建出与写入前逐字段相等的事件序列。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)
    log.append(ToolResultEvent(session_id="s1", call_id="c1", tool_name="shell", result="ok"))

    expected = log._events           # append 后实际存进内存的副本（seq 已分配）

    fresh = make_log()               # 全新实例（模拟进程重启）
    rebuilt = fresh.replay()

    assert len(rebuilt) == len(expected)
    for got, expect in zip(rebuilt, expected):
        assert type(got) is type(expect)   # 类型逐一对应
        assert got == expect               # pydantic 按字段比较，逐字段相等


def test_replay_then_append_continues_seq(make_log):
    """replay 之后继续 append：seq 必须接续库中的历史，不得回卷或重复。"""
    log = make_log()
    for event in _sample_events():
        log.append(event)
    max_seq_in_db = max(e.seq for e in log._events)

    fresh = make_log()
    fresh.replay()
    fresh.append(UserMessage(session_id="s1", content="继续"))

    last = fresh._events[-1]
    assert last.seq > max_seq_in_db   # 新事件的 seq 必须大于库里已有的最大 seq


def test_replay_rejects_corrupted_row(make_log, tmp_path):
    """坏行必须 fail loud（带上下文报错），不能静默跳过或吞掉。"""
    log = make_log()
    log.append(UserMessage(session_id="s1", content="好数据"))

    # 前置：干净库必须能正常回放（避免假绿）
    make_log().replay()

    # 手工把库里一行改成非法 JSON，模拟存储损坏
    conn = _db(tmp_path)
    conn.execute("UPDATE events SET payload = '{not json' WHERE session_id = 's1' AND seq = 0")
    conn.commit()
    conn.close()

    fresh = make_log()
    with pytest.raises(ValueError):
        fresh.replay()


# ---------------------------------------------------------------------------
# replay 修复：崩溃遗留的孤儿 tool/call 自动补结果
# ---------------------------------------------------------------------------

def test_replay_repairs_open_tool_call(make_log, tmp_path):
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

    # 修复结果已落库：再开一个实例回放，不应重复补
    again = make_log()
    again_events = again.replay()
    assert len([e for e in again_events if e.type == "tool/result" and e.call_id == "c1"]) == 1
    assert _row_count(tmp_path, "s1") == 3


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


# ---------------------------------------------------------------------------
# sqlite 专有：主/子会话共库、旧 jsonl 兼容迁移、会话列表
# ---------------------------------------------------------------------------

def test_sub_sessions_share_db_without_collision(tmp_path):
    main = SessionLog(session_id="S9", logdir_path=str(tmp_path))
    sub = SessionLog(session_id="S9-sub1", logdir_path=str(tmp_path))
    main.append(UserMessage(session_id="S9", content="主"))
    sub.append(UserMessage(session_id="S9-sub1", content="子"))
    sub.append(UserMessage(session_id="S9-sub1", content="子2"))

    # 各会话 seq 独立，主键 (session_id, seq) 不冲突
    assert [e.seq for e in sub.replay()] == [0, 1]
    assert [e.seq for e in main.replay()] == [0]


def _write_legacy_jsonl(tmp_path, sid, events):
    lines = [e.model_copy(update={"seq": i}).model_dump_json() for i, e in enumerate(events)]
    (tmp_path / f"{sid}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_legacy_jsonl_imported_once_and_file_kept(tmp_path):
    """构造时自动导入旧版单会话 jsonl；幂等，原文件保留为冷备。"""
    _write_legacy_jsonl(tmp_path, "S100", [
        TurnStart(session_id="S100", turn_id="t1"),
        UserMessage(session_id="S100", content="历史消息"),
    ])

    log = SessionLog(session_id="S100", logdir_path=str(tmp_path))
    events = log.replay()
    assert [e.type for e in events] == ["turn/start", "user/message"]
    assert events[1].content == "历史消息"
    assert (tmp_path / "S100.jsonl").is_file()   # 原文件保留

    SessionLog(session_id="S100", logdir_path=str(tmp_path))   # 再构造不会重复导入
    assert _row_count(tmp_path, "S100") == 2


def test_corrupt_legacy_jsonl_fails_loud(tmp_path):
    (tmp_path / "s_bad.jsonl").write_text('{"type": "user/mess"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        SessionLog(session_id="s_bad", logdir_path=str(tmp_path))


def test_migrate_legacy_jsonl_dir_idempotent(tmp_path):
    assert SessionLog.migrate_legacy_jsonl(tmp_path) == 0   # 空目录不建库
    assert not (tmp_path / SESSION_DB_FILENAME).exists()

    _write_legacy_jsonl(tmp_path, "S1", [UserMessage(session_id="S1", content="老会话一")])
    _write_legacy_jsonl(tmp_path, "S2", [UserMessage(session_id="S2", content="老会话二")])

    assert SessionLog.migrate_legacy_jsonl(tmp_path) == 2
    assert _row_count(tmp_path, "S1") == 1
    assert _row_count(tmp_path, "S2") == 1
    assert SessionLog.migrate_legacy_jsonl(tmp_path) == 0     # 幂等：第二次零导入
    assert _row_count(tmp_path, "S1") == 1


def test_list_sessions_summary(tmp_path):
    from datetime import datetime, timezone

    main = SessionLog(session_id="S5", logdir_path=str(tmp_path))
    main.append(UserMessage(
        session_id="S5", content="主会话开头",
        ts=datetime(2026, 1, 1, tzinfo=timezone.utc),
    ))
    sub = SessionLog(session_id="S5-sub1", logdir_path=str(tmp_path))
    sub.append(UserMessage(
        session_id="S5-sub1", content="子任务",
        ts=datetime(2026, 1, 2, tzinfo=timezone.utc),
    ))

    items = SessionLog.list_sessions(tmp_path)
    by_id = {s["id"]: s for s in items}
    assert set(by_id) == {"S5", "S5-sub1"}
    assert by_id["S5"]["events"] == 1
    assert by_id["S5"]["preview"] == "主会话开头"
    assert by_id["S5"]["last_ts"]
    assert by_id["S5"]["is_sub"] is False
    assert by_id["S5-sub1"]["is_sub"] is True
    # 新→旧排序：子会话事件更晚，应排前面
    assert items[0]["id"] == "S5-sub1"

    assert SessionLog.list_sessions(tmp_path / "nope") == []


def test_list_sessions_after_dir_migration_sees_legacy(tmp_path):
    """目录级迁移后，纯 jsonl 老会话立即可见于 /sessions。"""
    _write_legacy_jsonl(tmp_path, "S777", [UserMessage(session_id="S777", content="远古会话")])
    SessionLog.migrate_legacy_jsonl(tmp_path)

    items = SessionLog.list_sessions(tmp_path)
    assert [s["id"] for s in items] == ["S777"]
    assert items[0]["preview"] == "远古会话"
    assert items[0]["events"] == 1
