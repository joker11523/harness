from agent_framework.events import _EventBase, EVENT_ADAPTER
from agent_framework.log import logger
import os
import json
class SessionLog():
    def __init__(self, session_id: str, logdir_path: str):
        self.session_id = session_id
        self._events: list[_EventBase] = []
        self._seq_counter = 0
        self.jsonl_path = os.path.join(logdir_path, f"{session_id}.jsonl")
        if not os.path.exists(logdir_path):
            os.makedirs(logdir_path, exist_ok=True)

    def events(self) -> list[_EventBase]:
        """返回当前内存中的事件序列（投影/查询用，返回副本防止外部误改）。"""
        return list(self._events)

    def _next_seq(self):
        self._seq_counter += 1
        return self._seq_counter-1

    def append(self,event):
        event = event.model_copy(update={"seq": self._next_seq()})
        self._events.append(event)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(event.model_dump_json() + "\n")

    def replay(self):
        """从 jsonl 文件重建事件列表并返回；坏行 fail loud（不静默跳过）。"""
        events = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue                      # 空行跳过（文件末尾常有一个）
                try:
                    event = EVENT_ADAPTER.validate_json(line)   # 判别联合体自动分派
                except Exception as e:
                    raise ValueError(
                        f"会话日志第 {line_no} 行损坏，无法解析: {line!r}"
                    ) from e
                events.append(event)
                # seq 接续：计数器取"已有最大 seq + 1"，后续 append 不与之重复
                self._seq_counter = max(self._seq_counter, event.seq + 1)

        self._events = events
        return events

