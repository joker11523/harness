"""pgvector 向量存储集成测试（打真库；未配置 RAG_TEST_PG_DSN 时整文件跳过）。

环境准备（一次性）::

    # 容器内先启用扩展（超级用户），再建测试角色与专属库
    docker exec pgvector psql -U postgres -c "CREATE EXTENSION IF NOT EXISTS vector;"
    docker exec pgvector psql -U postgres -c "CREATE ROLE dsh_test LOGIN PASSWORD 'dsh_test_only';"
    docker exec pgvector psql -U postgres -c "CREATE DATABASE dsh_test OWNER dsh_test;"
    docker exec pgvector psql -U postgres -d dsh_test -c "CREATE EXTENSION IF NOT EXISTS vector;"

运行::

    $env:RAG_TEST_PG_DSN = "postgresql://dsh_test:dsh_test_only@127.0.0.1:5432/dsh_test"
    python -m pytest test/test_rag_vectorstore.py -v

测试表名随机后缀，结束 DROP，不污染库。
"""
import os
import uuid
from pathlib import Path

import pytest

from agent_framework.plugins.rag_tools.config import (
    EmbeddingConfig,
    KbConfig,
    StoreConfig,
    kb_table_name,
)
from agent_framework.plugins.rag_tools.vectorstore import (
    PgVectorStore,
    StoreError,
    vector_literal,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("RAG_TEST_PG_DSN"),
    reason="未设置 RAG_TEST_PG_DSN（指向带 pgvector 扩展的 PostgreSQL），跳过集成测试",
)

DIM = 8


def _vec(unit_index: int, dim: int = DIM) -> list[float]:
    """单位正交向量：e0、e1、e2...（余弦相似度可精确断言）。"""
    return [1.0 if i == unit_index else 0.0 for i in range(dim)]


@pytest.fixture
def env(tmp_path):
    """真库环境：随机表名 + 测试结束 DROP。"""
    import psycopg2
    from psycopg2.extensions import parse_dsn

    dsn = os.environ["RAG_TEST_PG_DSN"]
    parts = parse_dsn(dsn)
    os.environ["RAG_TEST_PG_PASSWORD"] = parts["password"]
    store_cfg = StoreConfig(
        type="pgvector",
        host=parts.get("host", "127.0.0.1"),
        port=int(parts.get("port", 5432)),
        database=parts["dbname"],
        user=parts["user"],
        password_env="RAG_TEST_PG_PASSWORD",
    )
    kb_name = f"pytest_{uuid.uuid4().hex[:8]}"
    kb = KbConfig(
        name=kb_name,
        corpus_path=tmp_path,
        table=kb_table_name(kb_name),
        store=store_cfg,
        embedding=EmbeddingConfig(
            backend="openai",
            base_url="http://fake.local/v1",
            model="fake",
            dim=DIM,
        ),
    )
    store = PgVectorStore(store_cfg)
    yield type("E", (), {"store": store, "kb": kb, "dsn": dsn})()
    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {kb.table}")


def test_vector_literal_format():
    assert vector_literal([0.1, 0.5, 1.0]) == "[0.100000,0.500000,1.000000]"


def test_ensure_schema_and_full_cycle(env):
    store, kb = env.store, env.kb
    store.ensure_schema(kb)

    # 两个文档、三块：doc_a(e0/e1)，doc_b(e2)
    store.replace_doc(
        kb, "doc_a", "docs/a.md", "hash-a",
        chunk_texts=["苹果块", "香蕉块"],
        heading_paths=["水果", "水果"],
        vectors=[_vec(0), _vec(1)],
    )
    store.replace_doc(
        kb, "doc_b", "docs/b.md", "hash-b",
        chunk_texts=["樱桃块"],
        heading_paths=["水果"],
        vectors=[_vec(2)],
    )

    # 哈希回读（幂等对账依据）
    assert store.doc_content_hash(kb, "doc_a") == "hash-a"

    # 精确 KNN：query=e0 → 苹果块第一、相似度 1.0
    hits = store.search(kb, _vec(0), top_k=3, min_score=0.0)
    assert hits[0]["source_path"] == "docs/a.md"
    assert hits[0]["chunk_seq"] == 0
    assert hits[0]["score"] == 1.0
    assert hits[0]["heading_path"] == "水果"
    assert len(hits) == 3  # 库里只有 3 块
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]  # 降序

    # top_k 裁剪
    assert len(store.search(kb, _vec(0), top_k=1, min_score=0.0)) == 1

    # min_score 过滤：正交向量相似度为 0
    assert len(store.search(kb, _vec(0), top_k=10, min_score=0.5)) == 1


def test_replace_doc_idempotent_accounting(env):
    store, kb = env.store, env.kb
    store.ensure_schema(kb)
    removed = store.replace_doc(
        kb, "doc_a", "docs/a.md", "hash-1",
        chunk_texts=["v1", "v2", "v3"],
        heading_paths=["", "", ""],
        vectors=[_vec(0), _vec(1), _vec(2)],
    )
    assert removed == 0  # 首次插入无旧块
    removed = store.replace_doc(
        kb, "doc_a", "docs/a.md", "hash-2",
        chunk_texts=["w1"],
        heading_paths=[""],
        vectors=[_vec(3)],
    )
    assert removed == 3  # 旧 3 块被删
    assert store.doc_content_hash(kb, "doc_a") == "hash-2"
    stats = store.stats(kb)
    assert stats["docs"] == 1 and stats["chunks"] == 1
    assert stats["last_indexed"] is not None  # TIMESTAMPTZ → isoformat


def test_search_self_heals_missing_table(env):
    """跳过 index 直接 search：表不存在 → 自动建表 → 返回空结果。"""
    store, kb = env.store, env.kb
    hits = store.search(kb, _vec(0), top_k=5, min_score=0.0)
    assert hits == []
    stats = store.stats(kb)
    assert stats == {"docs": 0, "chunks": 0, "last_indexed": None}


def test_replace_doc_length_mismatch_fails_loud(env):
    store, kb = env.store, env.kb
    store.ensure_schema(kb)
    with pytest.raises(StoreError, match="长度不一致"):
        store.replace_doc(
            kb, "doc_x", "x.md", "h",
            chunk_texts=["a", "b"],
            heading_paths=[""],
            vectors=[_vec(0)],
        )
