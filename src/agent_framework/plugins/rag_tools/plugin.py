"""rag_tools 插件：本地知识库语义检索 + 幂等索引（pgvector + OpenAI 兼容 embedding）。

## 工具（3 个）

| 工具 | 权限要求 | 说明 |
|---|---|---|
| ``rag_search`` | search | 语义检索 top-k，带引用（source_path / heading_path / score） |
| ``rag_index``  | index  | 幂等索引：文件哈希比对，未变跳过、变更整文档替换 |
| ``rag_status`` | 无     | 自省：知识库统计与配置摘要（先看边界，减少无效调用） |

## 安全模型（确定性可审计）

1. **操作白名单**（rag_permissions.json）：默认只读（search）；
   rag_status 是自省，不要求权限。
2. **路径守卫**：rag_index 的 path 解析后必须落在该知识库的语料根内
   （语料根本身已在装载期校验必须位于 workspace 内）——越界即拒。
3. **凭证不落盘**：PG 密码与 embedding API key 都只存环境变量名；
   实际值放插件专属 env 文件（见下），不进系统环境变量。

## 插件专属 env 文件（随插件目录走，可随解挂带走）

- 默认路径 ``<插件目录>/.env``（即本文件所在目录）——插件目录是自包含单元：
  拷贝/迁移/解挂插件时 env 一起带走，workspace 不留垃圾；
- 构造参数 ``env_file=...`` 显式指定时文件必须存在（拼错路径立即暴露）；
- **setup 时注入、dispose 时回收**：只注入 os.environ 里不存在的键
  （已存在的环境变量优先，文件只补缺），回收只删自己注入的键——
  插件解挂后核心环境零污染；
- 模板见本目录 ``env.example``（随插件分发），实际 ``.env`` 已被 .gitignore
  排除（``.env`` 模式匹配任意层级）。

## 失败分级

- 业务失败（权限拒绝/未知知识库/路径越界/检索失败/embedding 失败）
  抛 ``RagError`` → 由 ToolRegistry 兜底转 ``is_error=True`` 结果回灌模型；
- 框架错误照常上抛。

## 用法

    plugin = RagTools(kbs_file=..., permissions_file=..., workspace=...)
    dispose = plugin.setup(ctx)   # 注册 3 个工具；dispose() 整组撤销

    # 或走文件夹插件工厂（--plugins-dir 外部装载）：
    def create_plugin(config) -> RagTools  # 取 rag_sources_file / rag_permissions_file / workspace
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Callable

from agent_framework.envfile import (
    EnvFileError,
    apply_env_vars,
    parse_env_file,
    remove_env_vars,
)
from agent_framework.plugins.rag_tools.chunking import chunk_file
from agent_framework.plugins.rag_tools.config import (
    EmbeddingConfig,
    KbConfig,
    KbPermissionsError,
    KbPermissions,
    RagConfigError,
    StoreConfig,
    load_kbs,
)
from agent_framework.plugins.rag_tools.embedding import (
    EmbeddingBackend,
    EmbeddingError,
    OpenAICompatEmbedder,
)
from agent_framework.plugins.rag_tools.vectorstore import (
    PgVectorStore,
    StoreError,
)
from agent_framework.tools import ToolSpec

# 检索结果单块正文截断长度（进上下文的每一条都要省着用）
MAX_SNIPPET_CHARS = 500
SUPPORTED_SUFFIXES = (".md", ".markdown", ".txt")


class RagError(Exception):
    """rag 工具的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


class RagTools:
    """本地知识库 RAG 插件：搜索 / 索引 / 自省三工具。"""

    name = "rag_tools"
    version = "0.1.0"

    def __init__(
        self,
        *,
        kbs_file: str | Path,
        permissions_file: str | Path | None = None,
        workspace: str | Path = ".",
        embedder: EmbeddingBackend | None = None,
        store=None,
        env_file: str | Path | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        # 构造期校验（fail loud）：坏配置不装载，绝不静默降级
        try:
            self._kbs: dict[str, KbConfig] = load_kbs(kbs_file, self.workspace)
        except RagConfigError:
            raise
        perm_path = (
            Path(permissions_file)
            if permissions_file
            else Path(kbs_file).parent / "rag_permissions.json"
        )
        self._permissions = KbPermissions.load(perm_path)
        # 权限文件里配置了、但定义文件里不存在的知识库 → 提前暴露拼写错误
        unknown = set(self._permissions.kbs) - set(self._kbs)
        if unknown:
            raise RagConfigError(
                f"权限文件配置了未知知识库 {sorted(unknown)}——"
                f"请在 rag_sources.json 里补充，或修正权限文件里的名字"
            )
        # 测试替身注入点：传入则对所有知识库生效；缺省按各自配置构造真实实现
        self._embedder_override = embedder
        self._store_override = store
        self._embedders: dict[str, EmbeddingBackend] = {}
        self._stores: dict[str, object] = {}
        # 插件专属 env 文件：默认 <插件目录>/.env（随插件目录走）；显式传入必须存在
        self._env_required = env_file is not None
        self._env_file = (
            Path(env_file) if env_file
            else Path(__file__).resolve().parent / ".env"
        )

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        # 先注入插件专属 env（缺文件按 required 决定）；已存在的环境变量优先，文件只补缺
        env_vars = parse_env_file(self._env_file, required=self._env_required)
        injected_env_keys = apply_env_vars(env_vars)  # 闭包捕获，dispose 只回收自注入键
        registry = ctx.get_service("tools")
        disposers = [
            registry.register(self._spec_search(), self.rag_search),
            registry.register(self._spec_index(), self.rag_index),
            registry.register(self._spec_status(), self.rag_status),
        ]

        def dispose() -> None:
            for disposer in reversed(disposers):  # LIFO：先撤工具
                disposer()
            remove_env_vars(injected_env_keys)  # 再回收本插件注入的 env 键，外部环境零污染

        return dispose

    # ------------------------------------------------------------------
    # 工具实现（签名统一为 async fn(args) -> 可 JSON 化结果）
    # ------------------------------------------------------------------

    async def rag_search(self, args: dict) -> dict:
        kb = self._kb(args)
        self._authorize(kb, "search")
        query = self._require_str(args, "query")
        top_k = self._top_k(args.get("top_k", 5))
        min_score = self._min_score(args.get("min_score", 0.0))
        store, embedder = self._store_for(kb), self._embedder_for(kb)

        def op():
            vec = embedder.embed([query])[0]
            return store.search(kb, vec, top_k, min_score), store.stats(kb)

        results, stats = await self._run(kb.name, op)
        clipped = [
            {
                "rank": i + 1,
                "score": r["score"],
                "source_path": r["source_path"],
                "heading_path": r["heading_path"],
                "chunk_seq": r["chunk_seq"],
                "text": self._clip_text(r["text"]),
            }
            for i, r in enumerate(results)
        ]
        return {
            "kb": kb.name,
            "results": clipped,
            "result_count": len(clipped),
            "total_indexed": stats["chunks"],
            "embedding": {"backend": kb.embedding.backend, "model": kb.embedding.model},
        }

    async def rag_index(self, args: dict) -> dict:
        kb = self._kb(args)
        self._authorize(kb, "index")
        raw_path = self._require_str(args, "path")
        store, embedder = self._store_for(kb), self._embedder_for(kb)
        target = self._resolve_in_corpus(kb, raw_path)
        files = self._collect_files(target)

        def op():
            store.ensure_schema(kb)
            indexed = skipped = added = removed = 0
            errors: list[dict] = []
            for file in files:
                doc_id = file.relative_to(kb.corpus_path).as_posix()
                try:
                    content = file.read_bytes()
                except OSError as exc:
                    errors.append({"file": doc_id, "error": f"读取失败: {exc}"})
                    continue
                content_hash = hashlib.sha256(content).hexdigest()
                if store.doc_content_hash(kb, doc_id) == content_hash:
                    skipped += 1  # 内容未变：幂等跳过，不调 embedding
                    continue
                try:
                    text = content.decode("utf-8")
                except UnicodeDecodeError as exc:
                    errors.append({"file": doc_id, "error": f"UTF-8 解码失败: {exc}"})
                    continue
                chunks = chunk_file(text, path=file.name)
                if not chunks:
                    skipped += 1  # 空文件无块可索引
                    continue
                vectors = embedder.embed([c.text for c in chunks])
                removed += store.replace_doc(
                    kb,
                    doc_id,
                    source_path=doc_id,
                    content_hash=content_hash,
                    chunk_texts=[c.text for c in chunks],
                    heading_paths=[c.heading_path for c in chunks],
                    vectors=vectors,
                )
                added += len(chunks)
                indexed += 1
            return indexed, skipped, added, removed, errors

        indexed, skipped, added, removed, errors = await self._run(kb.name, op)
        return {
            "kb": kb.name,
            "indexed_files": indexed,
            "skipped_unchanged": skipped,
            "chunks_added": added,
            "chunks_removed": removed,
            "errors": errors,
        }

    async def rag_status(self, args: dict) -> dict:
        """自省：不触库不查权限的配置摘要 + 触库统计（表缺失按全零报告）。"""
        items = []
        for kb in self._kbs.values():
            try:
                stats = await self._run(kb.name, lambda: self._store_for(kb).stats(kb))
            except (RagError, StoreError):
                stats = {"docs": 0, "chunks": 0, "last_indexed": None, "unreachable": True}
            items.append(
                {
                    "name": kb.name,
                    "corpus_path": str(kb.corpus_path),
                    "store": {
                        "type": kb.store.type,
                        "host": kb.store.host,
                        "port": kb.store.port,
                        "database": kb.store.database,
                    },
                    "embedding": {
                        "backend": kb.embedding.backend,
                        "model": kb.embedding.model,
                        "dim": kb.embedding.dim,
                    },
                    "operations": list(self._permissions.allowed_operations(kb.name)),
                    **stats,
                }
            )
        return {"kbs": items, "permissions": self._permissions.describe()}

    # ------------------------------------------------------------------
    # 内部：知识库 / 权限 / 路径守卫 / 执行
    # ------------------------------------------------------------------

    def _kb(self, args: dict) -> KbConfig:
        name = self._require_str(args, "kb")
        kb = self._kbs.get(name)
        if kb is None:
            known = ", ".join(sorted(self._kbs)) or "（无）"
            raise RagError(f"未知知识库 {name!r}（已配置: {known}）")
        return kb

    def _authorize(self, kb: KbConfig, operation: str) -> None:
        if not self._permissions.allows(kb.name, operation):
            raise RagError(self._permissions.denied_message(kb.name, operation))

    def _resolve_in_corpus(self, kb: KbConfig, raw: str) -> Path:
        """path 相对知识库语料根解析；越出语料根 → RagError（路径守卫）。"""
        p = Path(raw)
        resolved = (p if p.is_absolute() else kb.corpus_path / p).resolve()
        corpus = kb.corpus_path.resolve()
        if not resolved.is_relative_to(corpus):
            raise RagError(
                f"路径越界: {raw!r} 不在知识库 {kb.name!r} 的语料根内"
                f"（{kb.corpus_path}）——只允许索引语料区内的文件"
            )
        return resolved

    @staticmethod
    def _collect_files(target: Path) -> list[Path]:
        if target.is_file():
            if target.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise RagError(
                    f"不支持的文件类型 {target.suffix!r}（v1 仅支持: "
                    f"{', '.join(SUPPORTED_SUFFIXES)}）"
                )
            return [target]
        if target.is_dir():
            files = [
                f
                for f in sorted(target.rglob("*"))
                if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
            ]
            return files
        raise RagError(f"路径不存在: {target}")

    def _embedder_for(self, kb: KbConfig) -> EmbeddingBackend:
        if self._embedder_override is not None:
            return self._embedder_override
        if kb.name not in self._embedders:
            cfg = kb.embedding
            self._embedders[kb.name] = OpenAICompatEmbedder(
                base_url=cfg.base_url,
                model=cfg.model,
                dim=cfg.dim,
                api_key_env=cfg.api_key_env,
                timeout=cfg.timeout,
                trust_env=cfg.trust_env,
            )
        return self._embedders[kb.name]

    def _store_for(self, kb: KbConfig):
        if self._store_override is not None:
            return self._store_override
        if kb.name not in self._stores:
            self._stores[kb.name] = PgVectorStore(kb.store)
        return self._stores[kb.name]

    async def _run(self, kb_name: str, fn: Callable):
        """同步阻塞操作放线程池；低层业务错误统一包成 RagError 上抛。"""
        try:
            return await asyncio.to_thread(fn)
        except (RagError, RagConfigError, KbPermissionsError, EmbeddingError, StoreError):
            raise
        except Exception as exc:
            raise RagError(
                f"知识库 {kb_name!r} 操作失败: {type(exc).__name__}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # 小工具
    # ------------------------------------------------------------------

    @staticmethod
    def _require_str(args: dict, key: str, message: str = "") -> str:
        value = args.get(key)
        if not isinstance(value, str) or not value.strip():
            raise RagError(message or f"缺少参数 {key}")
        return value

    @staticmethod
    def _top_k(raw) -> int:
        try:
            top_k = int(raw)
        except (TypeError, ValueError):
            raise RagError(f"top_k 必须是整数，实际: {raw!r}") from None
        if not 1 <= top_k <= 50:
            raise RagError("top_k 必须在 1..50 之间")
        return top_k

    @staticmethod
    def _min_score(raw) -> float:
        try:
            min_score = float(raw)
        except (TypeError, ValueError):
            raise RagError(f"min_score 必须是数字，实际: {raw!r}") from None
        if not 0.0 <= min_score <= 1.0:
            raise RagError("min_score 必须在 0.0..1.0 之间")
        return min_score

    @staticmethod
    def _clip_text(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
        if len(text) <= limit:
            return text
        return text[:limit].rstrip() + "…"

    # ------------------------------------------------------------------
    # 工具声明（给模型看的 schema）
    # ------------------------------------------------------------------

    @staticmethod
    def _spec_search() -> ToolSpec:
        return ToolSpec(
            name="rag_search",
            description=(
                "在本地知识库中做语义检索，返回最相关的文本块（带来源路径、标题链、"
                "相似度分）。回答知识库相关问题前先调用本工具，按来源引用，不得编造。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "kb": {"type": "string", "description": "知识库名（可用 rag_status 查询）"},
                    "query": {"type": "string", "description": "自然语言查询"},
                    "top_k": {"type": "integer", "description": "最多返回块数，默认 5"},
                    "min_score": {"type": "number", "description": "最低相似度分（0..1），默认 0"},
                },
                "required": ["kb", "query"],
            },
        )

    @staticmethod
    def _spec_index() -> ToolSpec:
        return ToolSpec(
            name="rag_index",
            description=(
                "把文件或目录索引进知识库（幂等：内容未变的文件自动跳过）。"
                "path 相对该知识库语料根；v1 支持 .md/.markdown/.txt。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "kb": {"type": "string", "description": "知识库名"},
                    "path": {
                        "type": "string",
                        "description": "语料根内的文件或目录（相对路径），如 '.' 或 'guide/intro.md'",
                    },
                },
                "required": ["kb", "path"],
            },
        )

    @staticmethod
    def _spec_status() -> ToolSpec:
        return ToolSpec(
            name="rag_status",
            description=(
                "查看知识库工具的自省信息：已配置的知识库、语料位置、embedding 配置、"
                "索引统计与权限边界（调用前先看，减少无效调用）。"
            ),
            parameters={"type": "object", "properties": {}},
        )


def create_plugin(config: dict) -> RagTools:
    """文件夹插件工厂：从宿主 config 取路径。

    config 约定（缺省全部落在**插件目录内**——插件是自包含单元，
    定义/权限/数据随插件目录走，与 env 同惯例）：
    - ``workspace``：工作区根（语料相对路径基准，宿主必传）
    - ``rag_sources_file``：知识库定义（缺省取插件目录 rag_sources.json）
    - ``rag_permissions_file``：权限白名单（缺省取定义文件同目录 rag_permissions.json）
    - ``rag_env_file``：插件专属 env 文件（缺省取插件目录内 .env，随插件目录走）
    """
    workspace = Path(config.get("workspace", "."))
    plugin_dir = Path(__file__).resolve().parent
    kbs_file = config.get("rag_sources_file") or plugin_dir / "rag_sources.json"
    return RagTools(
        kbs_file=kbs_file,
        permissions_file=config.get("rag_permissions_file"),
        workspace=workspace,
        env_file=config.get("rag_env_file"),
    )


__all__ = ["RagError", "RagTools", "create_plugin", "MAX_SNIPPET_CHARS"]
