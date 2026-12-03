"""pgvector 向量存储：精确 KNN + 幂等 upsert（每个知识库一张表）。

## 设计要点

- **一库一表**：表名由知识库名确定性派生（``kb_table_name``，白名单字符），
  维度随配置固定（``vector({dim})``），维度错配在建表/写入时 fail loud；
- **精确 KNN**：v1 不建 HNSW——全量扫描保证同输入同结果（可审计），
  个人知识库规模（<10 万块）毫秒级；规模大了再加 ``hnsw`` 索引；
- **幂等 upsert**：``doc_content_hash`` 比对文件哈希（未变跳过）；
  ``replace_doc`` 先删后插（变更整文档替换），返回被删除的旧块数；
- **凭证不落盘**：密码只存环境变量名（``password_env``），连接时读取；
- **短连接**：每次操作建连/提交/回滚/关闭（agent 场景 QPS 极低，无状态最稳）；
- **向量传参**：pgvector 字符串字面量 ``'[0.1,0.2,...]'`` + 参数绑定
  ``%s::vector``——零 numpy 依赖；
- **自愈建表**：search 遇到表不存在（SQLSTATE 42P01）→ 自动 ensure 后重试一次。

扩展启用：``CREATE EXTENSION IF NOT EXISTS vector`` 需要超级用户；已启用时
对普通用户是无害 no-op。
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import datetime
from typing import Iterator

from agent_framework.plugins.rag_tools.config import KbConfig, StoreConfig

_DRIVER_HINT = "pip install 'agent-framework[pgsql]'"


class StoreError(Exception):
    """向量存储业务失败：连接/驱动/执行错误，转 is_error 结果。"""


def vector_literal(vec: list[float]) -> str:
    """向量 → pgvector 字符串字面量（6 位小数足够语义检索精度）。"""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _is_undefined_table(exc: Exception) -> bool:
    """PostgreSQL SQLSTATE 42P01 = relation does not exist。"""
    return getattr(exc, "pgcode", None) == "42P01"


class PgVectorStore:
    """pgvector 存储（按 KbConfig 操作对应表；短连接、确定性检索）。"""

    def __init__(self, store: StoreConfig) -> None:
        self._store = store

    # ------------------------------------------------------------------
    # 连接
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self) -> Iterator[object]:
        """短连接上下文：建连 → 操作 → commit/rollback → close。"""
        password = os.environ.get(self._store.password_env)
        if not password:
            raise StoreError(
                f"知识库 PG 密码环境变量 {self._store.password_env} 未设置"
                f"（凭证不落盘：请在启动前设置该变量）"
            )
        try:
            import psycopg2
        except ImportError as exc:
            raise StoreError(f"需要 psycopg2 驱动（未安装）。安装: {_DRIVER_HINT}") from exc
        try:
            conn = psycopg2.connect(
                host=self._store.host,
                port=self._store.port,
                user=self._store.user,
                password=password,
                dbname=self._store.database,
                connect_timeout=10,
            )
        except Exception as exc:
            raise StoreError(
                f"pgvector 连接失败（{self._store.host}:{self._store.port}/"
                f"{self._store.database}）: {type(exc).__name__}: {exc}"
            ) from exc
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:  # pragma: no cover - 回滚失败不掩盖原异常
                pass
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # schema
    # ------------------------------------------------------------------

    def ensure_schema(self, kb: KbConfig) -> None:
        """启用扩展 + 建表（均幂等）；扩展缺失且无权限时给出可操作提示。"""
        with self._conn() as conn, conn.cursor() as cur:
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            except Exception as exc:
                raise StoreError(
                    f"启用 pgvector 扩展失败（{type(exc).__name__}: {exc}）——"
                    f"请用超级用户在库 {self._store.database!r} 先执行: "
                    f"CREATE EXTENSION IF NOT EXISTS vector;"
                ) from exc
            cur.execute(
                f"CREATE TABLE IF NOT EXISTS {kb.table} ("
                f"  doc_id       TEXT NOT NULL,"
                f"  chunk_seq    INT  NOT NULL,"
                f"  source_path  TEXT NOT NULL,"
                f"  heading_path TEXT NOT NULL DEFAULT '',"
                f"  text         TEXT NOT NULL,"
                f"  content_hash TEXT NOT NULL,"
                f"  indexed_at   TIMESTAMPTZ NOT NULL DEFAULT now(),"
                f"  embedding    vector({kb.embedding.dim}) NOT NULL,"
                f"  PRIMARY KEY (doc_id, chunk_seq)"
                f")"
            )

    # ------------------------------------------------------------------
    # upsert（幂等）
    # ------------------------------------------------------------------

    def doc_content_hash(self, kb: KbConfig, doc_id: str) -> str | None:
        """该文档当前入库的内容哈希；未入库返回 None。"""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT content_hash FROM {kb.table} WHERE doc_id = %s LIMIT 1",
                (doc_id,),
            )
            row = cur.fetchone()
            return row[0] if row else None

    def replace_doc(
        self,
        kb: KbConfig,
        doc_id: str,
        source_path: str,
        content_hash: str,
        chunk_texts: list[str],
        heading_paths: list[str],
        vectors: list[list[float]],
    ) -> int:
        """整文档替换：先删旧块再插新块；返回被删除的旧块数（幂等对账用）。"""
        if not chunk_texts:
            return 0
        if len(chunk_texts) != len(vectors) or len(chunk_texts) != len(heading_paths):
            raise StoreError(
                f"replace_doc 入参长度不一致: chunks={len(chunk_texts)}, "
                f"headings={len(heading_paths)}, vectors={len(vectors)}"
            )
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {kb.table} WHERE doc_id = %s", (doc_id,))
            removed = int(cur.fetchone()[0])
            cur.execute(f"DELETE FROM {kb.table} WHERE doc_id = %s", (doc_id,))
            rows = [
                (
                    doc_id,
                    seq,
                    source_path,
                    heading_paths[seq],
                    chunk_texts[seq],
                    content_hash,
                    vector_literal(vectors[seq]),
                )
                for seq in range(len(chunk_texts))
            ]
            cur.executemany(
                f"INSERT INTO {kb.table} "
                f"(doc_id, chunk_seq, source_path, heading_path, text, content_hash, embedding) "
                f"VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
                rows,
            )
            return removed

    # ------------------------------------------------------------------
    # 检索（精确 KNN，确定性）
    # ------------------------------------------------------------------

    def search(
        self, kb: KbConfig, query_vec: list[float], top_k: int, min_score: float
    ) -> list[dict]:
        """余弦相似度精确 KNN：score = 1 - <=> 距离 ∈ [-1, 1]，降序取 top_k。

        表不存在 → 自愈建表后重试一次（首次 search 未先 index 的场景）。
        """
        try:
            rows = self._search_once(kb, query_vec, top_k)
        except Exception as exc:
            if not _is_undefined_table(exc):
                raise StoreError(f"向量检索失败: {type(exc).__name__}: {exc}") from exc
            self.ensure_schema(kb)
            rows = self._search_once(kb, query_vec, top_k)
        results = []
        for source_path, heading_path, seq, text, score in rows:
            score = float(score)
            if score < min_score:
                continue
            results.append(
                {
                    "source_path": source_path,
                    "heading_path": heading_path,
                    "chunk_seq": int(seq),
                    "text": text,
                    "score": round(score, 4),
                }
            )
        return results

    def _search_once(
        self, kb: KbConfig, query_vec: list[float], top_k: int
    ) -> list[tuple]:
        literal = vector_literal(query_vec)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT source_path, heading_path, chunk_seq, text, "
                f"       1 - (embedding <=> %s::vector) AS score "
                f"FROM {kb.table} "
                f"ORDER BY embedding <=> %s::vector "
                f"LIMIT %s",
                (literal, literal, top_k),
            )
            return cur.fetchall()

    # ------------------------------------------------------------------
    # 统计（rag_status 自省用）
    # ------------------------------------------------------------------

    def stats(self, kb: KbConfig) -> dict:
        """{docs, chunks, last_indexed(isoformat|None)}；表不存在 → 全零。"""
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = %s",
                (kb.table,),
            )
            if not int(cur.fetchone()[0]):
                return {"docs": 0, "chunks": 0, "last_indexed": None}
            cur.execute(
                f"SELECT COUNT(DISTINCT doc_id), COUNT(*), MAX(indexed_at) "
                f"FROM {kb.table}"
            )
            docs, chunks, last = cur.fetchone()
            last_iso = last.isoformat() if isinstance(last, datetime) else None
            return {"docs": int(docs), "chunks": int(chunks), "last_indexed": last_iso}


__all__ = ["StoreError", "PgVectorStore", "vector_literal"]
