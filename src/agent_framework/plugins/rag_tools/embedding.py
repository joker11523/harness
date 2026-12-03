"""embedding 后端：``EmbeddingBackend`` 协议 + OpenAI 兼容 ``/v1/embeddings`` 实现。

## 设计要点

- **协议鸭子类型**：任何提供 ``embed(texts) -> list[list[float]]`` 的对象都算
  embedding 后端（测试替身、未来本地模型实现无需继承）；
- **OpenAI 兼容端点**：``POST {base_url}/embeddings``，body
  ``{"model": ..., "input": [texts...]}``，响应 ``data[i].embedding`` 按
  ``index`` 字段排序后取向量（防服务端乱序）；
- **凭证不落盘**：``api_key_env`` 存环境变量名，调用时读取；配置了但变量缺失
  → fail loud（宁可拒绝不用静默无鉴权）；未配置（空串）→ 不发鉴权头
  （兼容本地网关免鉴权场景）；
- **trust_env 默认 False**：本机网关（127.0.0.1）场景下，系统代理（如 Clash）
  会劫持请求导致 502——显式关闭环境代理继承；
- **批量**：batch_size 条/请求，单次 embed 调用复用同一个 Client；
- **维度守卫**：返回向量长度 ≠ 配置 dim → EmbeddingError（fail loud，
  防错配静默产出垃圾向量）。

测试用 ``httpx.MockTransport`` 注入假端点，全程不联网。
"""
from __future__ import annotations

import os
from typing import Protocol

import httpx


class EmbeddingError(Exception):
    """embedding 业务失败：配置/鉴权/网络/维度不符，转 is_error 结果。"""


class EmbeddingBackend(Protocol):
    """embedding 后端协议：``embed(texts) -> list[list[float]]``，长度一一对应。"""

    def embed(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        ...


class OpenAICompatEmbedder:
    """OpenAI 兼容 /v1/embeddings 后端（短连接、批量、维度守卫）。"""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        dim: int,
        api_key_env: str = "",
        timeout: float = 60.0,
        trust_env: bool = False,
        batch_size: int = 64,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if dim <= 0:
            raise EmbeddingError(f"dim 必须 > 0，实际: {dim}")
        if not base_url.strip():
            raise EmbeddingError("base_url 不能为空")
        if not model.strip():
            raise EmbeddingError("model 不能为空")
        if batch_size <= 0:
            raise EmbeddingError(f"batch_size 必须 > 0，实际: {batch_size}")
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dim = dim
        self._api_key_env = api_key_env
        self._timeout = timeout
        self._trust_env = trust_env
        self._batch_size = batch_size
        # transport 仅供测试注入 MockTransport；生产为 None（真实网络）
        self._transport = transport

    # ------------------------------------------------------------------
    # 协议实现
    # ------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量向量化：空输入返回空列表；其余按批请求，顺序与输入一一对应。"""
        if not texts:
            return []
        headers = self._auth_headers()
        url = f"{self._base_url}/embeddings"
        vectors: list[list[float]] = []
        with httpx.Client(
            timeout=self._timeout, trust_env=self._trust_env, transport=self._transport
        ) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                vectors.extend(self._embed_batch(client, url, headers, batch))
        return vectors

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _auth_headers(self) -> dict[str, str]:
        """api_key_env 未配置 → 无鉴权头；配置了但环境变量缺失 → fail loud。"""
        if not self._api_key_env:
            return {}
        key = os.environ.get(self._api_key_env)
        if not key:
            raise EmbeddingError(
                f"embedding 鉴权环境变量 {self._api_key_env} 未设置"
                f"（凭证不落盘：请在启动前设置该变量）"
            )
        return {"Authorization": f"Bearer {key}"}

    def _embed_batch(
        self,
        client: httpx.Client,
        url: str,
        headers: dict[str, str],
        batch: list[str],
    ) -> list[list[float]]:
        try:
            resp = client.post(
                url,
                json={"model": self._model, "input": batch},
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"embedding 请求失败: {type(exc).__name__}: {exc}"
            ) from exc
        if resp.status_code != 200:
            raise EmbeddingError(
                f"embedding 端点返回 HTTP {resp.status_code}: {resp.text[:200]}"
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise EmbeddingError(f"embedding 响应不是合法 JSON: {resp.text[:200]}") from exc
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(batch):
            raise EmbeddingError(
                f"embedding 响应缺 data 或数量不符（期望 {len(batch)} 条）: "
                f"{str(payload)[:200]}"
            )
        # 按 index 排序防服务端乱序；缺 index 字段按原顺序兜底
        def _index(item: dict) -> int:
            idx = item.get("index")
            return idx if isinstance(idx, int) else 0

        ordered = sorted(data, key=_index)
        out: list[list[float]] = []
        for i, item in enumerate(ordered):
            if not isinstance(item, dict):
                raise EmbeddingError(f"data[{i}] 不是对象")
            vec = item.get("embedding")
            if not isinstance(vec, list) or len(vec) != self._dim:
                raise EmbeddingError(
                    f"data[{i}] 向量维度不符：期望 {self._dim}，实际 "
                    f"{len(vec) if isinstance(vec, list) else type(vec).__name__}"
                )
            try:
                out.append([float(x) for x in vec])
            except (TypeError, ValueError) as exc:
                raise EmbeddingError(f"data[{i}] 含非数值元素: {exc}") from exc
        return out


__all__ = ["EmbeddingError", "EmbeddingBackend", "OpenAICompatEmbedder"]
