"""plugins/fs_tools.py 的行为测试。

覆盖：五个工具的 schema/读写编辑/搜索、路径沙箱、截断、业务失败分级、整组撤销。
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def ws(tmp_path):
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    plugin = FsTools(tmp_path)
    dispose = plugin.setup(ctx)
    (tmp_path / "hello.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    return SimpleNamespace(ctx=ctx, registry=registry, root=tmp_path, dispose=dispose, plugin=plugin)


def call(ws, name, **args):
    return run(ws.registry.execute_tool(name, "cid", args))


# ---------------------------------------------------------------------------
# 注册与 schema
# ---------------------------------------------------------------------------

def test_schema_registers_five_tools(ws):
    """setup() 一次注册五个工具，schema 可直接给模型。"""
    names = {t["function"]["name"] for t in ws.registry.schema()}
    assert names == {"read_file", "write_file", "edit_file", "list_dir", "grep"}


def test_dispose_removes_all_tools(ws):
    """整组撤销：dispose() 后五个工具全部不可用。"""
    ws.dispose()

    for name in ("read_file", "write_file", "edit_file", "list_dir", "grep"):
        result = call(ws, name, path="hello.txt", pattern="x", content="x", old_string="x", new_string="y")
        assert result.is_error is True
        assert "unknown tool" in str(result.result)


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------

def test_read_file_numbered_lines(ws):
    result = call(ws, "read_file", path="hello.txt")

    assert result.is_error is False
    assert "line1" in result.result["content"]
    assert result.result["total_lines"] == 3
    assert result.result["truncated"] is False


def test_read_file_offset_and_limit(ws):
    result = call(ws, "read_file", path="hello.txt", offset=2, limit=1)

    body = result.result
    assert body["start_line"] == 2
    assert body["end_line"] == 2
    assert "line2" in body["content"]
    assert "line1" not in body["content"]
    assert body["truncated"] is True  # 后面还有 line3


def test_read_file_default_limit_truncates_big_file(ws):
    big = "\n".join(f"row{i}" for i in range(2500))
    (ws.root / "big.txt").write_text(big, encoding="utf-8")

    result = call(ws, "read_file", path="big.txt")

    assert result.result["total_lines"] == 2500
    assert result.result["truncated"] is True


def test_read_file_missing_is_error(ws):
    result = call(ws, "read_file", path="nope.txt")

    assert result.is_error is True
    assert "file not found" in str(result.result)


# ---------------------------------------------------------------------------
# write_file / edit_file
# ---------------------------------------------------------------------------

def test_write_file_creates_parent_dirs(ws):
    result = call(ws, "write_file", path="a/b/c.txt", content="你好")

    assert result.is_error is False
    assert result.result["created"] is True
    assert (ws.root / "a" / "b" / "c.txt").read_text(encoding="utf-8") == "你好"


def test_write_file_overwrite_marks_not_created(ws):
    result = call(ws, "write_file", path="hello.txt", content="new")

    assert result.result["created"] is False
    assert (ws.root / "hello.txt").read_text(encoding="utf-8") == "new"


def test_edit_file_unique_replacement(ws):
    result = call(ws, "edit_file", path="hello.txt", old_string="line2", new_string="LINE2")

    assert result.is_error is False
    assert result.result["replacements"] == 1
    assert (ws.root / "hello.txt").read_text(encoding="utf-8") == "line1\nLINE2\nline3\n"


def test_edit_file_missing_old_is_error(ws):
    result = call(ws, "edit_file", path="hello.txt", old_string="没有这段", new_string="x")

    assert result.is_error is True
    assert "未找到" in str(result.result)


def test_edit_file_ambiguous_old_is_error(ws):
    (ws.root / "dup.txt").write_text("a a a", encoding="utf-8")

    result = call(ws, "edit_file", path="dup.txt", old_string="a", new_string="b")

    assert result.is_error is True
    assert "不唯一" in str(result.result)
    assert (ws.root / "dup.txt").read_text(encoding="utf-8") == "a a a"  # 未被修改


# ---------------------------------------------------------------------------
# list_dir / grep
# ---------------------------------------------------------------------------

def test_list_dir_marks_types(ws):
    (ws.root / "sub").mkdir()
    result = call(ws, "list_dir", path=".")

    entries = {e["name"]: e for e in result.result["entries"]}
    assert entries["hello.txt"]["type"] == "file"
    assert entries["sub"]["type"] == "dir"


def test_grep_finds_hits_with_line_numbers(ws):
    (ws.root / "code.py").write_text("import os\n# TODO: fix\nprint(1)\n", encoding="utf-8")

    result = call(ws, "grep", pattern="TODO", glob="*.py")

    assert result.result["hits"] == [
        {"path": "code.py", "line": 2, "text": "# TODO: fix"}
    ]


def test_grep_no_hits(ws):
    result = call(ws, "grep", pattern="不存在的模式")

    assert result.result["hits"] == []
    assert result.result["truncated"] is False


def test_grep_invalid_regex_is_error(ws):
    result = call(ws, "grep", pattern="([")

    assert result.is_error is True
    assert "非法正则" in str(result.result)


# ---------------------------------------------------------------------------
# 路径沙箱
# ---------------------------------------------------------------------------

def test_sandbox_blocks_read_outside(ws):
    result = call(ws, "read_file", path="../escape.txt")

    assert result.is_error is True
    assert "access denied" in str(result.result)


def test_sandbox_blocks_write_outside(ws):
    result = call(ws, "write_file", path="../escape.txt", content="x")

    assert result.is_error is True
    assert "access denied" in str(result.result)
    assert not (ws.root.parent / "escape.txt").exists()


def test_sandbox_blocks_absolute_outside(ws):
    result = call(ws, "read_file", path="C:/Windows/win.ini")

    assert result.is_error is True
    assert "access denied" in str(result.result)

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 二进制防护（2026-11-29 GAIA：读 JPG 炸上下文）
# ---------------------------------------------------------------------------

def test_read_binary_by_suffix_rejected(ws):
    """图片后缀直接拒绝，且给出可执行的替代做法。"""
    (ws.root / "photo.jpg").write_bytes(bytes([0xFF, 0xD8, 0xFF, 0xE0]) + bytes([0x30]) * 100)
    result = call(ws, "read_file", path="photo.jpg")

    assert result.is_error is True
    assert "binary file" in str(result.result)
    assert "run_command" in str(result.result)


def test_read_binary_sniffed_by_nul_bytes(ws):
    """无已知后缀但文件头含 NUL → 判二进制（防伪装扩展名）。"""
    (ws.root / "blob.dat").write_bytes(bytes([0x50, 0x4B, 0x03, 0x04]) + bytes([0x00]) * 64)
    result = call(ws, "read_file", path="blob.dat")

    assert result.is_error is True
    assert "binary file" in str(result.result)


def test_read_pdf_and_xlsx_rejected(ws):
    for name in ("doc.pdf", "sheet.xlsx", "deck.pptx", "audio.mp3"):
        (ws.root / name).write_bytes(bytes([0x25, 0x50, 0x44, 0x46]) + bytes([0x00]) * 50)
        result = call(ws, "read_file", path=name)
        assert result.is_error is True, name


def test_read_text_with_chinese_still_ok(ws):
    """UTF-8/GBK 中文文本不受影响（不含 NUL 字节）。"""
    (ws.root / "note.txt").write_text("中文测试：巡检报告 12 条", encoding="utf-8")
    result = call(ws, "read_file", path="note.txt")
    assert result.is_error is False
    assert "巡检报告" in result.result["content"]
