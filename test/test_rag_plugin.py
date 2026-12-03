"""rag_tools 插件装配测试：注册/撤销、权限拒绝、路径守卫、索引幂等、检索引用。

不打真库、不联网：store/embedder 全部用确定性测试替身注入。
另含 loader 集成：create_plugin 工厂 + load_plugin 装载链路。
"""
import asyncio
import hashlib
import json
import math
from pathlib import Path

import pytest

from agent_framework import Context
from agent_framework.plugins.loader import load_plugin
from agent_framework.plugins.rag_tools import RagError, RagTools
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


def _write(path: Path, data) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _kbs_file(tmp_path: Path, workspace: Path, kb: str = "self_docs", corpus: str = "corpus/self_docs") -> Path:
    return _write(
        tmp_path / "rag_sources.json",
        {"kbs": {
            kb: {
                "corpus_path": corpus,
                "store": {"type": "pgvector", "database": "postgres", "user": "u",
                          "password_env": "RAG_PG_PASSWORD"},
                "embedding": {"backend": "openai", "base_url": "http://fake/v1",
                              "model": "fake", "dim": 8},
            }
        }},
    )


class FakeEmbedder:
    """确定性假后端：sha256 字节流折成 dim 维。"""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def embed(self, texts):
        out = []
        for t in texts:
            digest = int(hashlib.sha256(t.encode("utf-8")).hexdigest(), 16)
            out.append([(digest >> (8 * i)) % 100 / 100.0 for i in range(self.dim)])
        return out


class FakeStore:
    """内存版存储替身：实现与 PgVectorStore 相同的方法契约。"""

    def __init__(self):
        self.docs: dict[str, dict] = {}
        self.schemas: set[str] = set()

    def ensure_schema(self, kb):
        self.schemas.add(kb.table)

    def doc_content_hash(self, kb, doc_id):
        d = self.docs.get(doc_id)
        return d["hash"] if d else None

    def replace_doc(self, kb, doc_id, source_path, content_hash, chunk_texts, heading_paths, vectors):
        removed = len(self.docs.get(doc_id, {}).get("chunks", []))
        self.docs[doc_id] = {
            "hash": content_hash, "source": source_path,
            "chunks": list(chunk_texts), "headings": list(heading_paths),
            "vectors": [list(v) for v in vectors],
        }
        return removed

    def search(self, kb, query_vec, top_k, min_score):
        rows = []
        for d in self.docs.values():
            for i, vec in enumerate(d["vectors"]):
                score = _cosine(query_vec, vec)
                rows.append((score, {
                    "source_path": d["source"], "heading_path": d["headings"][i],
                    "chunk_seq": i, "text": d["chunks"][i], "score": round(score, 4),
                }))
        rows.sort(key=lambda r: -r[0])
        return [item for score, item in rows[:top_k] if score >= min_score]

    def stats(self, kb):
        docs = len(self.docs)
        return {
            "docs": docs,
            "chunks": sum(len(d["chunks"]) for d in self.docs.values()),
            "last_indexed": "2026-12-03T00:00:00+00:00" if docs else None,
        }


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


@pytest.fixture
def env(tmp_path):
    workspace = tmp_path / "ws"
    corpus = workspace / "corpus" / "self_docs"
    corpus.mkdir(parents=True)
    kbs = _kbs_file(tmp_path, workspace)
    perms = _write(
        tmp_path / "rag_permissions.json",
        {"version": 1, "default": ["search"], "kbs": {"self_docs": ["search", "index"]}},
    )
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    plugin = RagTools(
        kbs_file=kbs, permissions_file=perms, workspace=workspace,
        embedder=FakeEmbedder(), store=FakeStore(),
    )
    dispose = plugin.setup(ctx)
    yield type("E", (), {
        "plugin": plugin, "ctx": ctx, "registry": registry, "workspace": workspace,
        "corpus": corpus, "kbs": kbs, "perms": perms,
        "dispose": staticmethod(dispose),  # type() 动态类里函数会变绑定方法，需 staticmethod
    })()
    dispose()


# ---------------------------------------------------------------------------
# 生命周期与自省
# ---------------------------------------------------------------------------


def test_setup_registers_and_dispose_unregisters(env):
    assert {s["function"]["name"] for s in env.registry.schema()} == {
        "rag_search", "rag_index", "rag_status",
    }
    env.dispose()
    assert env.registry.schema() == []  # 整组撤销
    env.plugin.setup(env.ctx)  # 可重复装载（先卸再装，同名不会冲突）
    assert len(env.registry.schema()) == 3


def test_rag_status_no_permission_needed(env):
    out = run(env.plugin.rag_status({}))
    assert out["kbs"][0]["name"] == "self_docs"
    assert out["kbs"][0]["docs"] == 0
    assert out["kbs"][0]["store"]["type"] == "pgvector"
    assert out["kbs"][0]["embedding"]["dim"] == 8
    assert out["permissions"]["default"] == ["search"]


# ---------------------------------------------------------------------------
# 权限与参数校验
# ---------------------------------------------------------------------------


def test_index_denied_when_default_readonly(tmp_path):
    workspace = tmp_path / "ws2"
    (workspace / "corpus" / "self_docs").mkdir(parents=True)
    plugin = RagTools(
        kbs_file=_kbs_file(tmp_path, workspace),
        workspace=workspace,  # 权限文件缺省自动生成只读模板
        embedder=FakeEmbedder(), store=FakeStore(),
    )
    with pytest.raises(RagError, match="权限拒绝"):
        run(plugin.rag_index({"kb": "self_docs", "path": "."}))


def test_unknown_kb_fails(env):
    with pytest.raises(RagError, match="未知知识库"):
        run(env.plugin.rag_search({"kb": "nope", "query": "x"}))


def test_permissions_configuring_unknown_kb_fails_at_load(tmp_path):
    workspace = tmp_path / "ws3"
    workspace.mkdir()
    _write(tmp_path / "rag_permissions.json", {"default": ["search"], "kbs": {"typo": ["search"]}})
    with pytest.raises(Exception, match="未知知识库"):
        RagTools(
            kbs_file=_kbs_file(tmp_path, workspace),
            permissions_file=tmp_path / "rag_permissions.json",
            workspace=workspace,
        )


@pytest.mark.parametrize("bad_top_k", [0, 51, "abc"])
def test_search_top_k_bounds(env, bad_top_k):
    with pytest.raises(RagError, match="top_k"):
        run(env.plugin.rag_search({"kb": "self_docs", "query": "x", "top_k": bad_top_k}))


# ---------------------------------------------------------------------------
# 路径守卫
# ---------------------------------------------------------------------------


def test_index_path_escape_rejected(env):
    outside = env.workspace.parent / "outside.md"
    outside.write_text("# 越界", encoding="utf-8")
    with pytest.raises(RagError, match="路径越界"):
        run(env.plugin.rag_index({"kb": "self_docs", "path": str(outside)}))
    with pytest.raises(RagError, match="路径越界"):
        run(env.plugin.rag_index({"kb": "self_docs", "path": "../../outside.md"}))


def test_index_unsupported_suffix(env):
    f = env.corpus / "data.csv"
    f.write_text("a,b", encoding="utf-8")
    with pytest.raises(RagError, match="不支持的文件类型"):
        run(env.plugin.rag_index({"kb": "self_docs", "path": "data.csv"}))


# ---------------------------------------------------------------------------
# 索引幂等 + 检索引用
# ---------------------------------------------------------------------------


def test_index_then_reindex_skips_unchanged(env):
    (env.corpus / "intro.md").write_text("# 简介\n本地知识库检索说明。", encoding="utf-8")
    (env.corpus / "sub").mkdir()
    (env.corpus / "sub" / "guide.txt").write_text("第一段。\n\n第二段。", encoding="utf-8")

    out = run(env.plugin.rag_index({"kb": "self_docs", "path": "."}))
    assert out["indexed_files"] == 2
    assert out["skipped_unchanged"] == 0
    assert out["chunks_added"] >= 2
    assert out["errors"] == []

    out2 = run(env.plugin.rag_index({"kb": "self_docs", "path": "."}))
    assert out2["indexed_files"] == 0
    assert out2["skipped_unchanged"] == 2  # 哈希比对全跳过（幂等）


def test_index_replaces_changed_file(env):
    f = env.corpus / "intro.md"
    f.write_text("# v1\n旧内容", encoding="utf-8")
    first = run(env.plugin.rag_index({"kb": "self_docs", "path": "intro.md"}))
    assert first["chunks_added"] >= 1

    f.write_text("# v2\n新内容更长了", encoding="utf-8")
    second = run(env.plugin.rag_index({"kb": "self_docs", "path": "intro.md"}))
    assert second["indexed_files"] == 1
    assert second["chunks_removed"] == first["chunks_added"]  # 旧块被整文档替换
    assert second["chunks_added"] >= 1


def test_index_reports_undecodable_file(env):
    (env.corpus / "bad.txt").write_bytes(b"\xff\xfe\x00bad")
    (env.corpus / "good.md").write_text("# 好\n正常内容", encoding="utf-8")
    out = run(env.plugin.rag_index({"kb": "self_docs", "path": "."}))
    assert out["indexed_files"] == 1
    assert len(out["errors"]) == 1 and "UTF-8" in out["errors"][0]["error"]


def test_search_returns_citations(env):
    (env.corpus / "intro.md").write_text("# 简介\n守卫管线三层防护。", encoding="utf-8")
    run(env.plugin.rag_index({"kb": "self_docs", "path": "intro.md"}))

    out = run(env.plugin.rag_search({"kb": "self_docs", "query": "守卫管线"}))
    assert out["total_indexed"] >= 1
    assert out["result_count"] >= 1
    top = out["results"][0]
    assert top["rank"] == 1
    assert top["source_path"] == "intro.md"
    assert top["heading_path"] == "简介"
    assert "守卫管线" in top["text"]
    assert out["embedding"]["model"] == "fake"


def test_search_clips_long_text(env):
    store = env.plugin._store_for(env.plugin._kbs["self_docs"])
    vec = FakeEmbedder().embed(["长块"])[0]
    store.replace_doc(
        env.plugin._kbs["self_docs"], "long.md", "long.md", "h",
        chunk_texts=["字" * 800], heading_paths=[""], vectors=[vec],
    )
    out = run(env.plugin.rag_search({"kb": "self_docs", "query": "长块"}))
    assert len(out["results"][0]["text"]) <= 501  # 500 + 省略号
    assert out["results"][0]["text"].endswith("…")


# ---------------------------------------------------------------------------
# 插件专属 env 文件（setup 注入 / dispose 回收）
# ---------------------------------------------------------------------------


def test_setup_injects_env_and_dispose_recovers(env, tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_TEST_PASSWORD", raising=False)
    env_file = tmp_path / "plugin.env"
    env_file.write_text("RAG_TEST_PASSWORD=from-plugin-env\n", encoding="utf-8")

    env.dispose()  # 先卸 fixture 装载，避免同名重复注册
    plugin = RagTools(
        kbs_file=env.kbs, permissions_file=env.perms, workspace=env.workspace,
        embedder=FakeEmbedder(), store=FakeStore(), env_file=env_file,
    )
    dispose = plugin.setup(env.ctx)
    import os
    assert os.environ.get("RAG_TEST_PASSWORD") == "from-plugin-env"

    dispose()
    assert "RAG_TEST_PASSWORD" not in os.environ  # 解挂后环境零残留


def test_setup_env_does_not_override_existing(env, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_TEST_PASSWORD", "from-shell")
    env_file = tmp_path / "plugin.env"
    env_file.write_text("RAG_TEST_PASSWORD=from-plugin-env\n", encoding="utf-8")

    env.dispose()  # 先卸 fixture 装载
    plugin = RagTools(
        kbs_file=env.kbs, permissions_file=env.perms, workspace=env.workspace,
        embedder=FakeEmbedder(), store=FakeStore(), env_file=env_file,
    )
    dispose = plugin.setup(env.ctx)
    import os
    assert os.environ["RAG_TEST_PASSWORD"] == "from-shell"  # 已存在优先，文件只补缺
    dispose()
    assert os.environ["RAG_TEST_PASSWORD"] == "from-shell"  # 外部变量不被回收


def test_explicit_env_file_missing_fails_loud_at_setup(tmp_path):
    workspace = tmp_path / "ws5"
    workspace.mkdir()
    plugin = RagTools(
        kbs_file=_kbs_file(tmp_path, workspace),
        workspace=workspace,
        env_file=tmp_path / "nope.env",  # 显式指定 → 必须存在
    )
    from agent_framework.envfile import EnvFileError
    with pytest.raises(EnvFileError, match="不存在"):
        plugin.setup(Context())


def test_default_env_path_is_plugin_dir(tmp_path):
    """默认 env 路径 = 插件目录内 .env（随插件目录走，解挂即带走）。"""
    import agent_framework.plugins.rag_tools.plugin as rag_plugin_module

    expected = Path(rag_plugin_module.__file__).resolve().parent / ".env"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    plugin = RagTools(kbs_file=_kbs_file(tmp_path, workspace), workspace=workspace)
    assert plugin._env_file == expected


# ---------------------------------------------------------------------------
# loader 集成：create_plugin 工厂 + 文件夹装载链路
# ---------------------------------------------------------------------------


def test_load_plugin_via_folder_contract(tmp_path):
    workspace = tmp_path / "ws4"
    (workspace / "corpus" / "self_docs").mkdir(parents=True)
    kbs = _kbs_file(tmp_path, workspace)
    _write(
        tmp_path / "rag_permissions.json",
        {"default": ["search"], "kbs": {"self_docs": ["search", "index"]}},
    )
    plugin_dir = (
        Path(__file__).resolve().parents[1]
        / "src" / "agent_framework" / "plugins" / "rag_tools"
    )
    loaded = load_plugin(plugin_dir, {
        "workspace": str(workspace),
        "rag_sources_file": str(kbs),
        "rag_permissions_file": str(tmp_path / "rag_permissions.json"),
    })
    assert loaded.manifest.name == "rag_tools"
    assert loaded.plugin.name == "rag_tools"
    ctx = Context()
    ctx.set_service("tools", ToolRegistry(ctx))
    dispose = loaded.plugin.setup(ctx)
    assert len(ctx.get_service("tools").schema()) == 3
    dispose()
    assert ctx.get_service("tools").schema() == []
