"""会话日志：sqlite 追加式事件存储（append-only）。

存储布局：
- 整个 logdir 只有一个库文件 sessions.db，所有会话（含 -subN 子会话）共库，
  一行一个事件，主键 (session_id, seq)。
- payload 列存事件完整 JSON（model_dump_json），是唯一真相源；
  type / ts 是冗余列，取自同一事件对象，专供 SQL 过滤/排序（便于审计查询）。
- 写入即 INSERT + commit（WAL 模式）：持久性强于旧版 jsonl 的 append+flush。

兼容迁移（一次性、幂等、fail loud）：
- 旧版按 {session_id}.jsonl 每会话一文件。构造 SessionLog 时若库中该会话
  零行且旧文件存在，则只读导入；原 jsonl 保留不删（冷备），库成为事实来源。
- migrate_legacy_jsonl()：目录级批量迁移，CLI 启动时调用一次，
  保证 /sessions 与 /resume 对全部历史会话立即生效。
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from agent_framework.events import _EventBase, EVENT_ADAPTER, ToolResultEvent
from agent_framework.log import logger

SESSION_DB_FILENAME = "sessions.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    session_id TEXT    NOT NULL,
    seq        INTEGER NOT NULL,
    type       TEXT    NOT NULL,
    ts         TEXT    NOT NULL,
    payload    TEXT    NOT NULL,
    PRIMARY KEY (session_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_events_session_type
    ON events (session_id, type, seq);
"""


def _open_db(db_path: str | os.PathLike) -> sqlite3.Connection:
    """打开（必要时创建）会话库并确保表结构。用完记得 close。"""
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")    # 主/子会话并发读写不互相阻塞
    conn.execute("PRAGMA synchronous=NORMAL")  # WAL 下进程崩溃不丢已提交事务
    conn.executescript(_SCHEMA)
    return conn


def _import_jsonl_file(
    conn: sqlite3.Connection, session_id: str, jsonl_path: str | os.PathLike
) -> int:
    """把旧版单会话 jsonl 导入 events 表（payload 原样保留文本）。

    坏行 fail loud：任何一行解析失败立即抛错，不做静默跳过/截断。
    返回导入的行数；库中已有该会话记录时应由调用方先判重。
    """
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # 空行跳过（文件末尾常有一个）
            try:
                event = EVENT_ADAPTER.validate_json(line)
            except Exception as e:
                raise ValueError(
                    f"会话 {session_id} 旧日志 {jsonl_path} 第 {line_no} 行损坏，无法导入: {line!r}"
                ) from e
            rows.append((session_id, event.seq, event.type, event.ts.isoformat(), line))
    if rows:
        with conn:
            conn.executemany(
                "INSERT INTO events (session_id, seq, type, ts, payload) VALUES (?,?,?,?,?)",
                rows,
            )
    return len(rows)


def _session_row_count(conn: sqlite3.Connection, session_id: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM events WHERE session_id = ?", (session_id,)
    ).fetchone()[0]


class SessionLog():
    def __init__(self, session_id: str, logdir_path: str):
        self.session_id = session_id
        self._events: list[_EventBase] = []
        self._seq_counter = 0
        if not os.path.exists(logdir_path):
            os.makedirs(logdir_path, exist_ok=True)
        self.db_path = os.path.join(logdir_path, SESSION_DB_FILENAME)
        self._conn = _open_db(self.db_path)
        self._maybe_import_legacy_jsonl(logdir_path)

    def events(self) -> list[_EventBase]:
        """返回当前内存中的事件序列（投影/查询用，返回副本防止外部误改）。"""
        return list(self._events)

    def _next_seq(self):
        self._seq_counter += 1
        return self._seq_counter-1

    def append(self, event):
        event = event.model_copy(update={"seq": self._next_seq()})
        self._events.append(event)
        with self._conn:
            self._conn.execute(
                "INSERT INTO events (session_id, seq, type, ts, payload) VALUES (?,?,?,?,?)",
                (
                    self.session_id,
                    event.seq,
                    event.type,
                    event.ts.isoformat(),
                    event.model_dump_json(),
                ),
            )

    def replay(self):
        """从 sqlite 重建事件列表并返回；坏行 fail loud（不静默跳过）。"""
        events = []
        for seq, payload in self._conn.execute(
            "SELECT seq, payload FROM events WHERE session_id = ? ORDER BY seq",
            (self.session_id,),
        ):
            try:
                event = EVENT_ADAPTER.validate_json(payload)   # 判别联合体自动分派
            except Exception as e:
                raise ValueError(
                    f"会话 {self.session_id} 日志 seq={seq} 损坏，无法解析: {payload!r}"
                ) from e
            events.append(event)
            # seq 接续：计数器取"已有最大 seq + 1"，后续 append 不与之重复
            self._seq_counter = max(self._seq_counter, event.seq + 1)

        self._events = events
        self._repair_open_tool_calls()
        return self._events

    def close(self) -> None:
        """释放常驻连接（进程退出前可显式调用；不调用也会随 GC 关闭）。"""
        self._conn.close()

    # ------------------------------------------------------------------
    # 兼容：旧版 {session_id}.jsonl 一次性导入
    # ------------------------------------------------------------------

    def _maybe_import_legacy_jsonl(self, logdir_path: str) -> None:
        legacy = os.path.join(logdir_path, f"{self.session_id}.jsonl")
        if not os.path.exists(legacy):
            return
        if _session_row_count(self._conn, self.session_id):
            return  # 库里已有该会话（此前导入过或本就是 sqlite 写入），幂等跳过
        imported = _import_jsonl_file(self._conn, self.session_id, legacy)
        if imported:
            logger.info(
                "[session-log] 会话 {} 旧 jsonl 已导入 sqlite（{} 个事件，原文件保留）",
                self.session_id, imported,
            )
        self._sync_seq_counter_from_db()

    def _sync_seq_counter_from_db(self) -> None:
        max_seq = self._conn.execute(
            "SELECT COALESCE(MAX(seq), -1) FROM events WHERE session_id = ?",
            (self.session_id,),
        ).fetchone()[0]
        self._seq_counter = max(self._seq_counter, max_seq + 1)

    # ------------------------------------------------------------------
    # 目录级迁移与会话列表（供 CLI / 其他装配入口）
    # ------------------------------------------------------------------

    @classmethod
    def migrate_legacy_jsonl(cls, logdir_path: str | os.PathLike) -> int:
        """把目录下全部旧 jsonl 会话导入 sqlite（幂等；已有记录的跳过）。

        返回本次导入的会话文件数；目录不存在或没有旧文件返回 0。
        坏行 fail loud：任何一个旧文件损坏都会抛 ValueError 中断启动。
        """
        logdir = Path(logdir_path)
        if not logdir.is_dir():
            return 0
        jsonl_files = sorted(logdir.glob("*.jsonl"))
        if not jsonl_files:
            return 0
        conn = _open_db(logdir / SESSION_DB_FILENAME)
        try:
            imported = 0
            for legacy in jsonl_files:
                session_id = legacy.stem
                if _session_row_count(conn, session_id):
                    continue
                _import_jsonl_file(conn, session_id, legacy)
                imported += 1
                logger.info(
                    "[session-log] 会话 {} 旧 jsonl 已导入 sqlite（原文件保留）", session_id
                )
            return imported
        finally:
            conn.close()

    @classmethod
    def list_sessions(cls, logdir_path: str | os.PathLike) -> list[dict]:
        """列出库中全部会话摘要（新→旧），供 /sessions 展示。

        返回字段：id / events（事件数）/ last_ts（最后事件时间，ISO 8601 UTC）/
        preview（首条用户消息）/ last（最后一条用户消息）/ is_sub（子会话）。
        """
        db_path = Path(logdir_path) / SESSION_DB_FILENAME
        if not db_path.is_file():
            return []
        conn = _open_db(db_path)
        try:
            items = []
            for sid, event_count, last_ts in conn.execute(
                "SELECT session_id, COUNT(*), MAX(ts) FROM events "
                "GROUP BY session_id ORDER BY MAX(ts) DESC"
            ):
                first_user = ""
                last_user = ""
                for (payload,) in conn.execute(
                    "SELECT payload FROM events "
                    "WHERE session_id = ? AND type = 'user/message' ORDER BY seq",
                    (sid,),
                ):
                    try:
                        content = json.loads(payload).get("content", "")
                    except json.JSONDecodeError:
                        continue  # 摘要展示容忍个别坏行；replay 路径仍 fail loud
                    if not first_user:
                        first_user = content
                    last_user = content
                items.append({
                    "id": sid,
                    "events": event_count,
                    "last_ts": last_ts or "",
                    "preview": (first_user or "（无用户消息）")[:24],
                    "last": (last_user or "")[:24],
                    "is_sub": "-sub" in sid,
                })
            return items
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # 回放自洽修复
    # ------------------------------------------------------------------

    def _repair_open_tool_calls(self) -> None:
        """修复崩溃遗留的孤儿 tool/call：为每个没有结果的开调用补一条 is_error 结果。

        背景：append 先记 tool/call、执行后再记 tool/result。若进程在这两者之间被
        杀死，replay 出的历史里就会出现"有工具调用、无工具结果"的断裂；下一次
        请求投影成 assistant(tool_calls) 却没有对应 tool 消息，OpenAI 兼容接口会
        直接 400。这里在回放末尾补齐结果（并落盘），让日志重新自洽。
        """
        open_calls: dict[str, object] = {}
        closed: set[str] = set()
        for event in self._events:
            if event.type == "tool/call":
                open_calls[event.call_id] = event
            elif event.type == "tool/result":
                closed.add(event.call_id)

        for call_id, call in open_calls.items():
            if call_id in closed:
                continue
            logger.warning("[session-log] 回放发现孤儿工具调用 {}({})，补记缺失结果", call.tool_name, call_id)
            self.append(
                ToolResultEvent(
                    session_id=self.session_id,
                    call_id=call_id,
                    tool_name=call.tool_name,
                    result="进程中断：工具结果缺失（回放时自动补齐，视为失败）",
                    is_error=True,
                )
            )
