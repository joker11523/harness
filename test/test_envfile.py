"""envfile 模块测试：解析规则 / 注入补缺 / 幂等回收 / 失败路径。"""
import os
from pathlib import Path

import pytest

from agent_framework.envfile import (
    EnvFileError,
    apply_env_vars,
    parse_env_file,
    remove_env_vars,
)


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


def test_parse_kv_quotes_comments(tmp_path):
    f = _write(
        tmp_path / "a.env",
        "# 注释行\n"
        "\n"
        "KEY1=value1\n"
        "  KEY2 = spaced value  \n"
        'KEY3="double quoted"\n'
        "KEY4='single quoted'\n"
        "export KEY5=exported\n"
        "DSN=postgresql://u:p@h:5432/db?opt=1\n"
        "EMPTY=\n",
    )
    vars = parse_env_file(f)
    assert vars == {
        "KEY1": "value1",
        "KEY2": "spaced value",
        "KEY3": "double quoted",
        "KEY4": "single quoted",
        "KEY5": "exported",
        "DSN": "postgresql://u:p@h:5432/db?opt=1",  # 值里的 = 不被切断
        "EMPTY": "",
    }


def test_parse_crlf_and_utf8_bom(tmp_path):
    f = tmp_path / "win.env"
    # utf-8-sig 编码自动前置 BOM，模拟 Windows 记事本保存的文件
    f.write_bytes("# 第一行带 BOM\r\nPASSWORD=abc123\r\n".encode("utf-8-sig"))
    vars = parse_env_file(f)
    assert vars == {"PASSWORD": "abc123"}  # BOM 被吞，键名干净


def test_parse_duplicate_key_last_wins(tmp_path):
    f = _write(tmp_path / "dup.env", "A=1\nA=2\n")
    assert parse_env_file(f) == {"A": "2"}


def test_parse_missing_file_optional_vs_required(tmp_path):
    missing = tmp_path / "nope.env"
    assert parse_env_file(missing) == {}  # 默认路径未配置属正常
    with pytest.raises(EnvFileError, match="不存在"):
        parse_env_file(missing, required=True)  # 显式指定则 fail loud


def test_parse_bad_line_fails_loud_with_lineno(tmp_path):
    f = _write(tmp_path / "bad.env", "GOOD=1\n这行没有等号\n")
    with pytest.raises(EnvFileError, match="第 2 行"):
        parse_env_file(f)


def test_parse_empty_key_fails_loud(tmp_path):
    f = _write(tmp_path / "nokey.env", "=value\n")
    with pytest.raises(EnvFileError, match="键名为空"):
        parse_env_file(f)


# ---------------------------------------------------------------------------
# 注入与回收
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_env(monkeypatch):
    """隔离 RAG_TEST_VAR / CORE_VAR，避免依赖机器环境。"""
    monkeypatch.delenv("RAG_TEST_VAR", raising=False)
    monkeypatch.delenv("CORE_VAR", raising=False)
    yield
    remove_env_vars(["RAG_TEST_VAR", "CORE_VAR"])


def test_apply_injects_missing_keys(clean_env):
    injected = apply_env_vars({"RAG_TEST_VAR": "from-file", "CORE_VAR": "x"})
    assert injected == ["RAG_TEST_VAR", "CORE_VAR"]
    assert os.environ["RAG_TEST_VAR"] == "from-file"


def test_apply_does_not_override_existing(clean_env, monkeypatch):
    monkeypatch.setenv("RAG_TEST_VAR", "from-shell")
    injected = apply_env_vars({"RAG_TEST_VAR": "from-file"})
    assert injected == []  # 已存在的环境变量优先，文件只补缺
    assert os.environ["RAG_TEST_VAR"] == "from-shell"


def test_remove_only_listed_keys(clean_env):
    injected = apply_env_vars({"RAG_TEST_VAR": "v"})
    assert injected == ["RAG_TEST_VAR"]
    remove_env_vars(injected)
    assert "RAG_TEST_VAR" not in os.environ
    remove_env_vars(injected)  # 幂等：再回收一次不报错


# ---------------------------------------------------------------------------
# upsert_env_file
# ---------------------------------------------------------------------------


def test_upsert_creates_new_file_with_parents(tmp_path):
    from agent_framework.envfile import upsert_env_file

    target = tmp_path / "deep" / "dir" / ".env"
    upsert_env_file(target, "LLM_API_KEY", "sk-123")
    assert parse_env_file(target) == {"LLM_API_KEY": "sk-123"}


def test_upsert_replaces_existing_key_preserving_comments(tmp_path):
    from agent_framework.envfile import upsert_env_file

    f = _write(
        tmp_path / ".env",
        "# 核心层配置\nLLM_API_KEY=old\nLLM_MODEL=chat-lite\n# 尾注释\n",
    )
    upsert_env_file(f, "LLM_API_KEY", "new-key")
    content = f.read_text(encoding="utf-8")
    assert "LLM_API_KEY=new-key" in content
    assert "LLM_MODEL=chat-lite" in content  # 其他行原样保留
    assert "# 核心层配置" in content  # 注释原样保留
    assert "old" not in content  # 旧值被替换而非追加
    assert parse_env_file(f)["LLM_API_KEY"] == "new-key"


def test_upsert_appends_when_key_missing(tmp_path):
    from agent_framework.envfile import upsert_env_file

    f = _write(tmp_path / ".env", "# 注释\nA=1\n")
    upsert_env_file(f, "B", "2")
    vars = parse_env_file(f)
    assert vars == {"A": "1", "B": "2"}


def test_upsert_only_touches_target_key(tmp_path):
    """值里含 = 的键（如 DSN）不会被误匹配替换。"""
    from agent_framework.envfile import upsert_env_file

    f = _write(tmp_path / ".env", "DSN=postgresql://u:p@h/db?x=1\nKEY=old\n")
    upsert_env_file(f, "KEY", "new")
    assert parse_env_file(f)["DSN"] == "postgresql://u:p@h/db?x=1"
    assert parse_env_file(f)["KEY"] == "new"


def test_upsert_rejects_bad_key(tmp_path):
    from agent_framework.envfile import upsert_env_file

    with pytest.raises(EnvFileError, match="非法 env 键名"):
        upsert_env_file(tmp_path / ".env", "BAD=KEY", "v")
