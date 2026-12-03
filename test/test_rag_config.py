"""rag_tools 配置层测试：load_kbs / KbPermissions / kb_table_name。

覆盖面：
- kb_table_name：合法派生、数字前缀、非法字符折叠、空名拒绝；
- load_kbs：正常装载、文件缺失/坏 JSON/空 kbs、corpus_path 逃逸、
  store/embedding 坏配置、表名冲突检测；
- KbPermissions：模板自动生成（只读兜底）、未知操作 fail loud、
  allows / denied_message / describe。
"""
import json
from pathlib import Path

import pytest

from agent_framework.plugins.rag_tools.config import (
    EmbeddingConfig,
    KbPermissions,
    KbPermissionsError,
    RagConfigError,
    kb_table_name,
    load_kbs,
)


def _write(path: Path, data) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _good_kb(corpus: str = "kb/docs") -> dict:
    return {
        "corpus_path": corpus,
        "store": {
            "type": "pgvector",
            "host": "127.0.0.1",
            "port": 5432,
            "database": "postgres",
            "user": "postgres",
            "password_env": "RAG_PG_PASSWORD",
        },
        "embedding": {
            "backend": "openai",
            "base_url": "http://127.0.0.1:10001/v1",
            "model": "bge-m3",
            "api_key_env": "EMBED_API_KEY",
            "dim": 1024,
        },
    }


# ---------------------------------------------------------------------------
# kb_table_name
# ---------------------------------------------------------------------------


def test_kb_table_name_basic():
    assert kb_table_name("self_docs") == "rag_chunks_self_docs"
    assert kb_table_name("Self Docs!") == "rag_chunks_self_docs"


def test_kb_table_name_digit_prefix():
    assert kb_table_name("1kb") == "rag_chunks_kb_1kb"


def test_kb_table_name_empty_rejected():
    with pytest.raises(RagConfigError):
        kb_table_name("---")


# ---------------------------------------------------------------------------
# load_kbs
# ---------------------------------------------------------------------------


def test_load_kbs_ok(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    file = _write(tmp_path / "rag_sources.json", {"kbs": {"self_docs": _good_kb()}})

    kbs = load_kbs(file, workspace)
    assert set(kbs) == {"self_docs"}
    kb = kbs["self_docs"]
    assert kb.table == "rag_chunks_self_docs"
    # 相对语料路径解析到 workspace 内，且为绝对路径
    assert kb.corpus_path.is_absolute()
    assert kb.corpus_path == (workspace / "kb" / "docs").resolve()
    assert kb.embedding.dim == 1024
    assert kb.embedding.api_key_env == "EMBED_API_KEY"
    assert kb.store.password_env == "RAG_PG_PASSWORD"
    assert kb.store.port == 5432


def test_load_kbs_missing_file(tmp_path):
    with pytest.raises(RagConfigError, match="不存在"):
        load_kbs(tmp_path / "nope.json", tmp_path)


def test_load_kbs_bad_json(tmp_path):
    file = tmp_path / "rag_sources.json"
    file.write_text("{not json", encoding="utf-8")
    with pytest.raises(RagConfigError, match="无法解析"):
        load_kbs(file, tmp_path)


def test_load_kbs_empty_kbs(tmp_path):
    file = _write(tmp_path / "rag_sources.json", {"kbs": {}})
    with pytest.raises(RagConfigError, match="非空 kbs"):
        load_kbs(file, tmp_path)


def test_load_kbs_corpus_escape_rejected(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = str((tmp_path / "outside").resolve())
    file = _write(
        tmp_path / "rag_sources.json",
        {"kbs": {"evil": _good_kb(corpus=outside)}},
    )
    with pytest.raises(RagConfigError, match="越出 workspace"):
        load_kbs(file, workspace)


def test_load_kbs_bad_store_type(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    kb = _good_kb()
    kb["store"]["type"] = "sqlite"
    file = _write(tmp_path / "rag_sources.json", {"kbs": {"a": kb}})
    with pytest.raises(RagConfigError, match="store.type"):
        load_kbs(file, workspace)


def test_load_kbs_store_missing_password_env(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    kb = _good_kb()
    del kb["store"]["password_env"]
    file = _write(tmp_path / "rag_sources.json", {"kbs": {"a": kb}})
    with pytest.raises(RagConfigError, match="password_env"):
        load_kbs(file, workspace)


def test_load_kbs_bad_embedding_backend(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    kb = _good_kb()
    kb["embedding"]["backend"] = "unknown"
    file = _write(tmp_path / "rag_sources.json", {"kbs": {"a": kb}})
    with pytest.raises(RagConfigError, match="embedding.backend"):
        load_kbs(file, workspace)


@pytest.mark.parametrize("bad_dim", [0, -1, "1024", 1.5, None])
def test_load_kbs_bad_dim(tmp_path, bad_dim):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    kb = _good_kb()
    kb["embedding"]["dim"] = bad_dim
    file = _write(tmp_path / "rag_sources.json", {"kbs": {"a": kb}})
    with pytest.raises(RagConfigError, match="dim"):
        load_kbs(file, workspace)


def test_load_kbs_duplicate_table_rejected(tmp_path):
    """不同名字折算出同一表名 → 提前暴露（a-b 与 a_b 同表）。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    file = _write(
        tmp_path / "rag_sources.json",
        {"kbs": {"a-b": _good_kb(), "a_b": _good_kb()}},
    )
    with pytest.raises(RagConfigError, match="同一张表"):
        load_kbs(file, workspace)


# ---------------------------------------------------------------------------
# EmbeddingConfig 细节
# ---------------------------------------------------------------------------


def test_embedding_config_api_key_optional():
    cfg = EmbeddingConfig.from_dict(
        {
            "backend": "openai",
            "base_url": "http://127.0.0.1:10001/v1",
            "model": "bge-m3",
            "dim": 8,
        },
        "test",
    )
    assert cfg.api_key_env == ""  # 本地网关可不配鉴权
    assert cfg.trust_env is False  # 默认关系统代理
    assert cfg.timeout == 60.0


# ---------------------------------------------------------------------------
# KbPermissions
# ---------------------------------------------------------------------------


def test_permissions_template_autocreated(tmp_path):
    path = tmp_path / "sub" / "rag_permissions.json"
    perms = KbPermissions.load(path)
    assert path.is_file()  # 模板已落盘
    assert perms.default == ("search",)  # 只读兜底
    assert perms.kbs == {}
    assert perms.allows("any_kb", "search")
    assert not perms.allows("any_kb", "index")


def test_permissions_unknown_op_fails_loud(tmp_path):
    file = _write(
        tmp_path / "rag_permissions.json",
        {"version": 1, "default": ["search", "drop"]},
    )
    with pytest.raises(KbPermissionsError, match="未知操作"):
        KbPermissions.load(file)


def test_permissions_bad_format(tmp_path):
    file = _write(tmp_path / "rag_permissions.json", {"default": "search"})
    with pytest.raises(KbPermissionsError, match="操作名数组"):
        KbPermissions.load(file)


def test_permissions_allow_and_deny(tmp_path):
    file = _write(
        tmp_path / "rag_permissions.json",
        {"version": 1, "default": ["search"], "kbs": {"writable": ["search", "index"]}},
    )
    perms = KbPermissions.load(file)
    assert perms.allows("writable", "index")
    assert not perms.allows("readonly_kb", "index")
    msg = perms.denied_message("readonly_kb", "index")
    assert "权限拒绝" in msg and "index" in msg
    assert perms.describe()["kbs"] == {"writable": ["search", "index"]}
