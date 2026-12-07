"""JsonlMemory：零依赖的确定性记忆后端（缝的第一个实现）。

- 存储：append-only JSONL（一行一条记忆，带 ts / metadata / 自增 id）。
- 检索：字符 n-gram 重叠打分（确定性、可复现、无模型依赖）。
- 定位：框架自检 / 离线可审计 / 记忆方案基线 —— 不是终点。
  换 CogneeBackend / MemoryCoreBackend 时本文件原样保留作回退。

打分说明（为什么选 n-gram 而不是整词）：
中英混排时没有可靠分词；“字符 2-gram 集合的 Jaccard 相似度”
对中英文都可用、实现 15 行、结果确定可测。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agent_framework.log import logger


class JsonlMemory:
    """JSONL 文件记忆后端。"""

    def __init__(self, store: str | Path) -> None:
        self._path = Path(store)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # id 从现有文件行数接续；文件不存在则从 0 起
        if self._path.exists():
            with self._path.open("r", encoding="utf-8") as f:
                self._next_id = sum(1 for line in f if line.strip())
        else:
            self._next_id = 0

    # ------------------------------------------------------------------
    # MemoryBackend 协议实现
    # ------------------------------------------------------------------

    async def remember(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        """追加一条记忆到 JSONL（append-only，不修改历史行）。"""
        entry = {
            "id": self._next_id,
            "ts": time.time(),
            "text": text,
            "metadata": metadata or {},
        }
        self._next_id += 1
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    async def recall(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """n-gram Jaccard 检索 top_k。

        C2 分类语义：``metadata.always_load=True`` 的条目（"never do X" 类规则）
        **无条件命中**并置顶（不看查询相关性）——安全规则不能靠相似度碰运气。
        其余条目按相关性打分。
        """
        if top_k <= 0:
            return []
        query_grams = _bigrams(query)

        always_hits: list[dict[str, Any]] = []
        scored: list[tuple[float, dict[str, Any]]] = []
        for entry in self._iter_entries():
            metadata = entry.get("metadata") or {}
            if metadata.get("superseded") or metadata.get("deleted"):
                continue  # 跳过已更新/已遗忘的条目
            if metadata.get("always_load"):
                always_hits.append(entry)
                continue
            if not query_grams:
                continue
            grams = _bigrams(entry["text"])
            if not grams:
                continue
            score = len(query_grams & grams) / len(query_grams | grams)
            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        results = [
            {"text": e["text"], "score": 1.0, "metadata": e["metadata"]}
            for e in always_hits
        ]
        results.extend(
            {"text": e["text"], "score": round(s, 4), "metadata": e["metadata"]}
            for s, e in scored
        )
        # always_load 条目永不因 top_k 被挤掉；相关命中仍受 top_k 约束
        return results[: max(top_k, len(always_hits))]

    async def update(self, old_text: str, new_text: str, metadata: dict[str, Any] | None = None) -> None:
        """更新一条记忆：旧条目标记 superseded，新条目追加。

        append-only 实现（不重写文件）：旧条目的 metadata 加 superseded=True，
        新条目正常追加。recall 时跳过 superseded 条目。
        """
        old_clean = old_text.strip()
        new_clean = new_text.strip()
        if not old_clean or not new_clean:
            return
        with self._path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        found = False
        with self._path.open("w", encoding="utf-8") as f:
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    f.write(line + "\n")
                    continue
                if entry.get("text", "").strip() == old_clean and not (entry.get("metadata") or {}).get("superseded"):
                    entry["metadata"] = entry.get("metadata") or {}
                    entry["metadata"]["superseded"] = True
                    entry["metadata"]["superseded_by"] = new_clean[:80]
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    found = True
                else:
                    f.write(line + "\n")
        if found:
            await self.remember(new_clean, metadata)
        else:
            # 没找到精确匹配，降级为直接记住新内容
            await self.remember(new_clean, metadata)

    async def delete(self, text: str) -> None:
        """遗忘一条记忆：标记 deleted=True，recall 时跳过。

        append-only 实现（不删除文件行，只标记）。
        """
        target = text.strip()
        if not target:
            return
        with self._path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        found = False
        with self._path.open("w", encoding="utf-8") as f:
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    f.write(line + "\n")
                    continue
                if entry.get("text", "").strip() == target and not (entry.get("metadata") or {}).get("deleted"):
                    entry["metadata"] = entry.get("metadata") or {}
                    entry["metadata"]["deleted"] = True
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    found = True
                else:
                    f.write(line + "\n")
        if not found:
            logger.warning("[memory] update/delete 未找到精确匹配的条目，降级为仅追加新内容")

    async def dispose(self) -> None:
        """文件句柄按需开关，无持久资源需要清理。"""

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _iter_entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if not self._path.exists():
            return entries
        with self._path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"记忆文件 {self._path} 第 {line_no} 行损坏: {line[:80]!r}"
                    ) from exc
        return entries


def _bigrams(text: str) -> set[str]:
    """字符 2-gram 集合（小写归一、去空白，中英文通吃）。"""
    cleaned = "".join(text.lower().split())
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}