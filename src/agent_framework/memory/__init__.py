"""memory 包：插件化的记忆子系统（核心只留缝 + 参考实现）。

分层纪律（与 plugins/ 的分工）：
- backend.MemoryBackend    协议缝（remember / recall / dispose）
- jsonl_backend.JsonlMemory 零依赖参考实现（测试基线 / 回退方案）
- plugin.MemoryPlugin      接入点（召回注入 + 闭轮沉淀 + memory_search 工具）

具体后端住在 plugins/（可装可卸，核心包不 import 外部依赖）：
- plugins/memory_core.py   TencentDB Agent Memory（MemoryCore v2）
- plugins/cognee_backend.py（未来）
"""
from agent_framework.memory.backend import MemoryBackend
from agent_framework.memory.jsonl_backend import JsonlMemory
from agent_framework.memory.plugin import MemoryPlugin

__all__ = ["MemoryBackend", "JsonlMemory", "MemoryPlugin"]