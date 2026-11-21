"""记忆后端协议（缝）。

“记忆方案插件化”的三层结构：
    【接入点】（框架固定）     turn/started 召回注入、turn/finished 沉淀、memory_search 工具
    【协议缝】（本文件）       MemoryBackend Protocol：remember / recall
    【后端插件】（随便换）     JsonlMemory / 未来的 CogneeBackend / MemoryCoreBackend ...

缝的设计纪律（最小公倍数）：
- 契约只用两个动作：存（remember）、取（recall）。
- 各后端的独有高级能力（图谱查询、L0-L3 分层）不进本契约，
  由该后端插件 setup 时自行注册额外工具。
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class MemoryBackend(Protocol):
    """记忆后端协议：长得像就算数，不要求继承。"""

    async def remember(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        """存入一条记忆（text 为正文；metadata 携带 turn_id/session 等来源信息）。"""
        ...

    async def recall(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """按 query 检索最相关的 top_k 条记忆。

        返回 [{"text": ..., "score": ..., "metadata": ...}, ...]，
        按 score 降序；无命中返回空列表（不许抛"没找到"）。
        """
        ...

    async def dispose(self) -> None:
        """后端清理（关连接/落盘）。无资源可返回 None（默认实现）。"""
        ...
