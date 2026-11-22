from agent_framework.events import _EventBase, EVENT_ADAPTER, ToolResultEvent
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
        self._repair_open_tool_calls()
        return self._events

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
            logger.warning("[session-log] 回放发现孤儿工具调用 %s(%s)，补记缺失结果", call.tool_name, call_id)
            self.append(
                ToolResultEvent(
                    session_id=self.session_id,
                    call_id=call_id,
                    tool_name=call.tool_name,
                    result="进程中断：工具结果缺失（回放时自动补齐，视为失败）",
                    is_error=True,
                )
            )

