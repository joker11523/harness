"""标题感知切块器：Markdown 按 #~###### 语义边界切分，纯文本按段落聚合。

## 设计要点

- **确定性**：纯函数，同输入永远同输出（seq 从 0 连续编号）；
- **heading_path**：每块携带所属标题链（如 ``"架构 / 守卫管线"``），供检索结果
  定位引用；
- **代码围栏保护**：``` 围栏内的 ``#`` 行不当作标题（防止代码注释切断章节）；
- **超长滑窗**：单节超过 max_chars 时按滑动窗口切，重叠 overlap 字符
  （保证跨块语义连续）；
- 纯文本（.txt）没有标题结构：按空行段落贪心聚合，单段超长再滑窗。

参数校验 fail loud：``0 < overlap < max_chars``，否则 ValueError。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    """一个检索块：seq 全局连续编号，heading_path 为空串表示文首无标题区。"""

    seq: int
    heading_path: str
    text: str


def _validate_params(max_chars: int, overlap: int) -> int:
    if max_chars <= 0:
        raise ValueError(f"max_chars 必须 > 0，实际: {max_chars}")
    if not 0 < overlap < max_chars:
        raise ValueError(
            f"overlap 必须满足 0 < overlap < max_chars，实际: overlap={overlap}, max_chars={max_chars}"
        )
    return max_chars - overlap


def _split_long(text: str, max_chars: int, step: int) -> list[str]:
    """超长文本滑窗切分：窗口 max_chars、步进 step（= max_chars - overlap）。"""
    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        pieces.append(text[start : start + max_chars])
        if start + max_chars >= n:
            break
        start += step
    return pieces


def _split_section(text: str, max_chars: int, step: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    return _split_long(text, max_chars, step)


def chunk_markdown(
    text: str, max_chars: int = 600, overlap: int = 100
) -> list[Chunk]:
    """Markdown 切块：标题行开新章节（携带标题链），围栏内 # 不受影响。"""
    step = _validate_params(max_chars, overlap)

    # 先按标题切成 (heading_path, section_text) 列表
    sections: list[tuple[str, list[str]]] = [("", [])]
    stack: list[tuple[int, str]] = []  # [(level, title)]，标题链
    in_fence = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            sections[-1][1].append(line)
            continue
        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                level = len(match.group(1))
                title = match.group(2).strip()
                # 弹出同级与更深标题，形成新的标题链
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                heading_path = " / ".join(t for _, t in stack)
                sections.append((heading_path, [line]))
                continue
        sections[-1][1].append(line)

    # 章节文本化 → 空节丢弃 → 超长滑窗 → 统一编号
    chunks: list[Chunk] = []
    seq = 0
    for heading_path, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        for piece in _split_section(body, max_chars, step):
            chunks.append(Chunk(seq=seq, heading_path=heading_path, text=piece))
            seq += 1
    return chunks


def chunk_text(text: str, max_chars: int = 600, overlap: int = 100) -> list[Chunk]:
    """纯文本切块：空行分段 → 贪心聚合到 max_chars → 单段超长滑窗。"""
    step = _validate_params(max_chars, overlap)

    # 空行（含纯空白行）分段，段内保留原始换行
    paragraphs: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.strip():
            current.append(line)
        elif current:
            paragraphs.append("\n".join(current).strip())
            current = []
    if current:
        paragraphs.append("\n".join(current).strip())
    paragraphs = [p for p in paragraphs if p]

    # 贪心聚合：能塞下就并进当前块，塞不下就开新块
    chunks: list[Chunk] = []
    seq = 0

    def flush(buffer: list[str]) -> None:
        nonlocal seq
        if buffer:
            chunks.append(Chunk(seq=seq, heading_path="", text="\n\n".join(buffer)))
            seq += 1

    buffer: list[str] = []
    buffer_len = 0
    for para in paragraphs:
        if len(para) > max_chars:
            flush(buffer)
            buffer, buffer_len = [], 0
            for piece in _split_long(para, max_chars, step):
                chunks.append(Chunk(seq=seq, heading_path="", text=piece))
                seq += 1
            continue
        extra = len(para) + (2 if buffer else 0)  # 并入时补 "\n\n" 的长度
        if buffer and buffer_len + extra > max_chars:
            flush(buffer)
            buffer, buffer_len = [], 0
            extra = len(para)
        buffer.append(para)
        buffer_len += extra
    flush(buffer)
    return chunks


def chunk_file(text: str, path: str, max_chars: int = 600, overlap: int = 100) -> list[Chunk]:
    """按文件后缀自动选切块器（.md → 标题感知，其余 → 段落聚合）。"""
    if path.lower().endswith((".md", ".markdown")):
        return chunk_markdown(text, max_chars, overlap)
    return chunk_text(text, max_chars, overlap)


__all__ = ["Chunk", "chunk_markdown", "chunk_text", "chunk_file"]
