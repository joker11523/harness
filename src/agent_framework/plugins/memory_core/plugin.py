"""MemoryCoreBackend：TencentDB Agent Memory（MemoryCore）的记忆后端插件。

本文件属于 plugins/ 层：实现 memory 包的 MemoryBackend 协议缝，
核心包不 import 本文件（分离契约与实现）。

对接的是 v2 网关（本地 Docker 镜像 agentmemory/memory-core，默认 :8420）：
- remember() → ``add_conversation``（L0 对话沉淀）
- recall()   → ``search_conversation``（L0 检索）
- 隔离：构造时传 team/agent/user 三元组（方法级传参，v2 SDK 语义）；
  缺省落在 default 桶。

依赖：仓库 ``sdk/memory-core/python`` 在 sys.path 上（v2 MemoryClient）。
连接参数：endpoint / api_key / service_id。

已知边界（诚实声明）：
- v2 镜像里 search_atomic 的检索索引对刚写入数据有延迟（异步管线），
  故 recall 走 L0 conversation 检索（实测即时可查）。
- v3（team/agent/user 必填 + /v3 路径）是镜像是 v2，未来升 v3 时
  改本文件的 client 构造与调用即可，插件层零改动。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_DEFAULT_SDK_PATH = Path(
    r"F:\pycharmproject\gitproject\TencentDB-Agent-Memory-2.0.1\sdk\memory-core\python"
)


def _ensure_sdk(sdk_path: str | Path | None) -> None:
    """把 TencentDB memory v2 SDK 的路径加进 sys.path（幂等）。"""
    path = str(Path(sdk_path).resolve()) if sdk_path else str(_DEFAULT_SDK_PATH)
    if path not in sys.path:
        sys.path.insert(0, path)


class MemoryCoreBackend:
    """TencentDB MemoryCore 的 MemoryBackend 实现（v2 接口）。"""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8420",
        api_key: str = "local",
        service_id: str = "default",
        session_id: str = "agent-framework",
        *,
        team_id: str | None = None,
        agent_id: str | None = None,
        user_id: str | None = None,
        sdk_path: str | Path | None = None,
        timeout: float = 60.0,
    ) -> None:
        _ensure_sdk(sdk_path)
        from tencentdb_agent_memory.v2 import MemoryClient

        # v2 SDK：构造器不收隔离三元组，隔离在方法级传（v3 才提到构造器）。
        # 这里存下三元组，remember/recall 调用时逐方法传入。
        self._isolation = {
            "team_id": team_id,
            "agent_id": agent_id,
            "user_id": user_id,
        }
        self._client = MemoryClient(
            endpoint=endpoint,
            api_key=api_key,
            service_id=service_id,
            timeout=timeout,
        )
        self._session_id = session_id

    # ------------------------------------------------------------------
    # MemoryBackend 协议实现
    # ------------------------------------------------------------------

    async def remember(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        """一条记忆 = 用户消息（text 原文入 L0，保证可检索到原文）。"""
        messages = [{"role": "user", "content": text}]
        self._client.add_conversation(
            session_id=self._session_id,
            messages=messages,
            **self._isolation_dict(),
        )

    async def recall(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """L0 检索：BM25/向量命中，score 归一到 0-1 命名。"""
        result = self._client.search_conversation(
            query=query, limit=top_k, **self._isolation_dict()
        )
        hits: list[dict[str, Any]] = []
        for msg in result.get("messages", []):
            hits.append(
                {
                    "text": msg.get("content", ""),
                    "score": round(float(msg.get("score", 0.0)), 4),
                    "metadata": {
                        "id": msg.get("id"),
                        "role": msg.get("role"),
                        "timestamp": msg.get("timestamp"),
                    },
                }
            )
        return hits

    async def dispose(self) -> None:
        """关闭底层 HTTP 连接。"""
        self._client.close()

    def _isolation_dict(self) -> dict[str, str]:
        """去掉 None 的隔离参数（避免显式传 None 覆盖默认桶）。"""
        return {k: v for k, v in self._isolation.items() if v}


def create_plugin(config: dict):
    """清单驱动工厂：TencentDB 后端 + MemoryPlugin 装配。

    config: endpoint/api_key/service_id/session_id/team_id/agent_id/user_id/sdk_path
    （均可选；缺省走本地 8420 与 default 桶。需要 docker start tdai-memory-core）
    """
    from agent_framework.memory import MemoryPlugin

    backend = MemoryCoreBackend(
        endpoint=config.get("endpoint", "http://127.0.0.1:8420"),
        api_key=config.get("api_key", "local"),
        service_id=config.get("service_id", "default"),
        session_id=config.get("session_id", "agent-framework"),
        team_id=config.get("team_id"),
        agent_id=config.get("agent_id"),
        user_id=config.get("user_id"),
        sdk_path=config.get("sdk_path"),
    )
    return MemoryPlugin(backend)
