"""切块器测试：标题感知切分 / 滑窗重叠 / 围栏保护 / 段落聚合 / 确定性。"""
import pytest

from agent_framework.plugins.rag_tools.chunking import (
    Chunk,
    chunk_file,
    chunk_markdown,
    chunk_text,
)


# ---------------------------------------------------------------------------
# 参数校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", [{"max_chars": 0}, {"max_chars": -5},
                                {"max_chars": 100, "overlap": 0},
                                {"max_chars": 100, "overlap": 100},
                                {"max_chars": 100, "overlap": 200}])
def test_bad_params_fail_loud(kw):
    with pytest.raises(ValueError):
        chunk_markdown("# t\ntext", **kw)


# ---------------------------------------------------------------------------
# chunk_markdown
# ---------------------------------------------------------------------------


def test_markdown_headings_and_path():
    doc = (
        "# 架构\n"
        "总体介绍。\n"
        "## 守卫管线\n"
        "三层防护说明。\n"
        "### 注入守卫\n"
        "细节内容。\n"
        "## 审计\n"
        "日志可回放。\n"
    )
    chunks = chunk_markdown(doc)
    # 文档首行就是标题：无文首空章节，直接 4 块
    assert [c.heading_path for c in chunks] == [
        "架构",
        "架构 / 守卫管线",
        "架构 / 守卫管线 / 注入守卫",
        "架构 / 审计",
    ]
    assert [c.seq for c in chunks] == [0, 1, 2, 3]
    # 标题行归入所属章节文本
    assert chunks[1].text.startswith("## 守卫管线")


def test_markdown_fence_protects_hash_lines():
    doc = (
        "# 标题\n"
        "正文。\n"
        "```python\n"
        "# 这行是注释，不是标题\n"
        "x = 1\n"
        "```\n"
        "## 第二节\n"
        "内容。\n"
    )
    chunks = chunk_markdown(doc)
    assert len(chunks) == 2  # 围栏内 # 没有开新章节
    assert chunks[0].heading_path == "标题"
    assert chunks[1].heading_path == "标题 / 第二节"


def test_markdown_long_section_slides_with_overlap():
    section = "# 长节\n" + "字" * 1500  # 章节总长 1505，max=600 overlap=100 → 步进 500
    chunks = chunk_markdown(section, max_chars=600, overlap=100)
    assert len(chunks) == 3  # 覆盖 [0,600) [500,1100) [1000,1505)
    assert all(len(c.text) <= 600 for c in chunks)
    # 相邻片有重叠：第 i+1 片开头是第 i 片尾部重叠段的后半
    for i in range(len(chunks) - 1):
        assert chunks[i + 1].text[:50] == chunks[i].text[-100:][:50]
    # 拼回验证：首块 + 后续块去掉重叠前缀 = 原文，无丢失
    rebuilt = chunks[0].text + chunks[1].text[100:] + chunks[2].text[100:]
    assert rebuilt == section


def test_markdown_empty_input():
    assert chunk_markdown("") == []
    assert chunk_markdown("\n\n\n") == []


# ---------------------------------------------------------------------------
# chunk_text
# ---------------------------------------------------------------------------


def test_text_paragraph_merge():
    doc = "\n\n".join(["段落" + str(i) * 20 for i in range(5)])
    chunks = chunk_text(doc, max_chars=200, overlap=50)
    assert len(chunks) >= 1
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.heading_path == "" for c in chunks)


def test_text_oversized_paragraph_slides():
    para = "词" * 1300  # max=500 overlap=100 → 步进 400，覆盖 [0,500) [400,900) [800,1300)
    chunks = chunk_text(para, max_chars=500, overlap=100)
    assert len(chunks) == 3
    assert all(len(c.text) <= 500 for c in chunks)
    rebuilt = chunks[0].text + chunks[1].text[100:] + chunks[2].text[100:]
    assert rebuilt == para  # 拼回原文，无丢失


def test_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n \n") == []


# ---------------------------------------------------------------------------
# chunk_file 与确定性
# ---------------------------------------------------------------------------


def test_chunk_file_dispatch():
    md = chunk_file("# 标题\n正文", "a.md")
    # 两个短段落默认 max_chars=600，会贪心合并成 1 块
    txt = chunk_file("段落一\n\n段落二", "b.txt")
    assert len(md) == 1 and md[0].heading_path == "标题"
    assert len(txt) == 1 and "段落一" in txt[0].text and "段落二" in txt[0].text


def test_determinism_same_input_same_output():
    doc = "# 架构\n" + ("内容行。\n" * 200)
    a = chunk_markdown(doc, max_chars=300, overlap=50)
    b = chunk_markdown(doc, max_chars=300, overlap=50)
    assert a == b  # Chunk 是 frozen dataclass，直接比较


def test_seq_contiguous_from_zero():
    doc = "# a\n" + "x" * 1000 + "\n# b\ny"
    chunks = chunk_markdown(doc, max_chars=300, overlap=50)
    assert [c.seq for c in chunks] == list(range(len(chunks)))
    assert isinstance(chunks[0], Chunk)
