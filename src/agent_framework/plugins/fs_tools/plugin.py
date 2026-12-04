"""文件系统工具组（插件形式）。

一个插件一次注册五个工具：
    read_file / write_file / edit_file / list_dir / grep

三条内建约束：
1. 路径沙箱：所有路径 resolve 后必须落在 workspace root 内，越界 → 业务失败。
2. 输出截断：读文件限行、单行限长、目录条目限数、grep 命中限数。
3. 失败分级：业务失败抛 ``FsError``（由 ToolRegistry.execute_tool 兜底转成
   ``is_error=True`` 的结果回灌给模型）；代码/框架错误照常上抛。

用法：
    plugin = FsTools(workspace_root)
    dispose = plugin.setup(ctx)      # 注册五个工具；dispose() 整组撤销
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable

from agent_framework.tools import ToolSpec

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".idea", ".pytest_cache"}
_MAX_GREP_FILE_BYTES = 1_000_000

# 明确不属于文本的文件类型：read_file 读它们只会把二进制当文本塞进上下文。
# 实测（agent_eval 2026-11-29 GAIA）：读 205KB 的 JPG 直接产出 26 万 tokens，
# 超出模型上下文上限，HTTP 400 把整个进程打崩（answer 为空）。
_BINARY_SUFFIXES = {
    # 图片
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".ico", ".tif", ".tiff", ".heic",
    # 音视频
    ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".mp4", ".avi", ".mkv", ".mov", ".webm",
    # 压缩包 / 二进制容器
    ".zip", ".gz", ".tar", ".7z", ".rar", ".bz2", ".xz",
    # 文档二进制格式
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    # 可执行 / 目标文件
    ".exe", ".dll", ".so", ".dylib", ".pyc", ".pyd", ".o", ".a", ".bin", ".pdb",
    # 字体
    ".ttf", ".otf", ".woff", ".woff2",
}

_SNIFF_BYTES = 8192


def _looks_binary(path: Path) -> bool:
    """判断是否二进制文件（后缀命中 或 文件头含 NUL 字节）。"""
    if path.suffix.lower() in _BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(_SNIFF_BYTES)
    except OSError:
        return False
    return b"\x00" in head


class FsError(Exception):
    """文件工具的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


class FsTools:
    """文件工具插件：持有 workspace root 与各项截断上限。"""

    name = "fs_tools"
    version = "0.1.0"

    def __init__(
        self,
        root: str | Path,
        *,
        max_read_lines: int = 2000,
        max_line_chars: int = 2000,
        max_list_entries: int = 500,
        max_grep_hits: int = 100,
    ) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_read_lines = max_read_lines
        self.max_line_chars = max_line_chars
        self.max_list_entries = max_list_entries
        self.max_grep_hits = max_grep_hits

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        """向 ctx 的 tools 服务注册五个工具，返回整组撤销函数。"""
        registry = ctx.get_service("tools")
        disposers = [
            registry.register(self._spec_read(), self.read_file),
            registry.register(self._spec_write(), self.write_file),
            registry.register(self._spec_edit(), self.edit_file),
            registry.register(self._spec_list(), self.list_dir),
            registry.register(self._spec_grep(), self.grep),
        ]

        def dispose() -> None:
            for disposer in reversed(disposers):  # LIFO
                disposer()

        return dispose

    # ------------------------------------------------------------------
    # 工具实现（签名统一为 async fn(args) -> 可 JSON 化结果）
    # ------------------------------------------------------------------

    async def read_file(self, args: dict) -> dict:
        path = self._resolve(self._require(args, "path"))
        if not path.exists():
            raise FsError(f"file not found: {self._rel(path)}")
        if not path.is_file():
            raise FsError(f"not a file: {self._rel(path)}")

        # 二进制防护：把二进制当文本读会把上下文炸到模型上限（实测 205KB
        # JPG → 26 万 tokens → HTTP 400 → 进程崩溃）。改为明确的业务失败，
        # 并给出可行的替代做法（模型仍可用命令行或对应解析库处理）。
        if _looks_binary(path):
            raise FsError(
                f"binary file, read_file 只读文本: {self._rel(path)}。"
                "图片/音频/PDF/表格等请改用相应方式处理，例如："
                "图片用 python(PIL/OCR)，PDF 用 PyPDF/pdfplumber，"
                "xlsx 用 python(openpyxl/pandas)，音频用转写工具；"
                "可先用 run_command 执行解析脚本，再读取其文本输出。"
            )

        offset = int(args.get("offset", 1))
        limit = int(args.get("limit", self.max_read_lines))
        if offset < 1:
            raise FsError("offset 必须 >= 1")
        if limit < 1:
            raise FsError("limit 必须 >= 1")

        picked: list[str] = []
        total_lines = 0
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for lineno, line in enumerate(f, start=1):
                total_lines = lineno
                if lineno < offset:
                    continue
                if len(picked) >= limit:
                    continue  # 继续数总行数，但不再收集
                text = line.rstrip("\r\n")
                if len(text) > self.max_line_chars:
                    text = text[: self.max_line_chars] + " …[行已截断]"
                picked.append(f"{lineno:>6} | {text}")

        end_line = offset + len(picked) - 1 if picked else offset - 1
        return {
            "path": self._rel(path),
            "content": "\n".join(picked),
            "start_line": offset,
            "end_line": end_line,
            "total_lines": total_lines,
            "truncated": end_line < total_lines,
        }

    async def write_file(self, args: dict) -> dict:
        raw = self._require(args, "path")
        content = args.get("content")
        if not isinstance(content, str):
            raise FsError("content 必须是字符串")

        path = self._resolve(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists()
        self._atomic_write(path, content)
        return {
            "path": self._rel(path),
            "bytes_written": len(content.encode("utf-8")),
            "created": not existed,
        }

    async def edit_file(self, args: dict) -> dict:
        old = args.get("old_string")
        new = args.get("new_string")
        if not isinstance(old, str) or not old:
            raise FsError("old_string 必须是非空字符串")
        if not isinstance(new, str):
            raise FsError("new_string 必须是字符串")

        path = self._resolve(self._require(args, "path"))
        if not path.is_file():
            raise FsError(f"file not found: {self._rel(path)}")

        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count == 0:
            raise FsError(f"old_string 未找到: {old[:80]!r}")
        if count > 1:
            raise FsError(f"old_string 出现 {count} 次，不唯一，请提供更长的唯一片段")

        self._atomic_write(path, text.replace(old, new, 1))
        return {"path": self._rel(path), "replacements": 1}

    async def list_dir(self, args: dict) -> dict:
        path = self._resolve(args.get("path") or ".")
        if not path.is_dir():
            raise FsError(f"not a directory: {self._rel(path)}")

        entries: list[dict] = []
        truncated = False
        children = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        for child in children:
            if len(entries) >= self.max_list_entries:
                truncated = True
                break
            try:
                if child.is_dir():
                    kind, size = "dir", None
                elif child.is_file():
                    kind, size = "file", child.stat().st_size
                else:
                    kind, size = "other", None
            except OSError:
                kind, size = "other", None
            entries.append({"name": child.name, "type": kind, "size": size})

        return {"path": self._rel(path), "entries": entries, "truncated": truncated}

    async def grep(self, args: dict) -> dict:
        pattern = self._require(args, "pattern")
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise FsError(f"非法正则表达式: {exc}") from exc

        target = self._resolve(args.get("path") or ".")
        glob_pat = args.get("glob") or "*"

        if target.is_file():
            files = [target]
        elif target.is_dir():
            skip_len = len(target.parts)
            files = [
                p
                for p in target.rglob(glob_pat)
                if p.is_file()
                and not any(part in _SKIP_DIRS for part in p.parts[skip_len:])
            ]
        else:
            raise FsError(f"path 不存在: {self._rel(target)}")

        hits: list[dict] = []
        truncated = False
        for file_path in files:
            try:
                if file_path.stat().st_size > _MAX_GREP_FILE_BYTES:
                    continue
                text = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue  # 读不了/二进制的文件跳过
            for lineno, line in enumerate(text.splitlines(), start=1):
                if not regex.search(line):
                    continue
                if len(hits) >= self.max_grep_hits:
                    truncated = True
                    break
                hits.append(
                    {
                        "path": self._rel(file_path),
                        "line": lineno,
                        "text": line[: self.max_line_chars],
                    }
                )
            if truncated:
                break

        return {
            "pattern": pattern,
            "hits": hits,
            "truncated": truncated,
            "files_scanned": len(files),
        }

    # ------------------------------------------------------------------
    # 沙箱 / 工具方法
    # ------------------------------------------------------------------

    def _resolve(self, raw: str) -> Path:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root):
            raise FsError(f"access denied: {raw} 越出 workspace ({self.root})")
        return resolved

    def _rel(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    @staticmethod
    def _require(args: dict, key: str) -> str:
        value = args.get(key)
        if not isinstance(value, str) or not value.strip():
            raise FsError(f"缺少参数 {key}")
        return value

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(content, encoding="utf-8", newline="")
        os.replace(tmp, path)

    # ------------------------------------------------------------------
    # 工具声明（给模型看的 schema）
    # ------------------------------------------------------------------

    @staticmethod
    def _spec_read() -> ToolSpec:
        return ToolSpec(
            name="read_file",
            description=(
                "读取**文本**文件内容（带行号）。路径相对 workspace 根。大文件用 offset/limit 分页。"
                "仅支持文本；图片/音频/PDF/xlsx/压缩包等二进制文件会被拒绝——"
                "请改用 run_command 调用相应解析工具（PIL、PyPDF、openpyxl 等）再读其文本输出。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（相对 workspace 根）"},
                    "offset": {"type": "integer", "description": "起始行号（1-based），默认 1"},
                    "limit": {"type": "integer", "description": "最多读取行数，默认 2000"},
                },
                "required": ["path"],
            },
        )

    @staticmethod
    def _spec_write() -> ToolSpec:
        return ToolSpec(
            name="write_file",
            description="写入文本文件（覆盖已有内容，自动创建父目录）。路径相对 workspace 根。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（相对 workspace 根）"},
                    "content": {"type": "string", "description": "要写入的完整文本"},
                },
                "required": ["path", "content"],
            },
        )

    @staticmethod
    def _spec_edit() -> ToolSpec:
        return ToolSpec(
            name="edit_file",
            description=(
                "对文本文件做精确字符串替换。old_string 必须在文件中恰好出现一次，"
                "否则拒绝修改（请提供更长的唯一片段）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（相对 workspace 根）"},
                    "old_string": {"type": "string", "description": "要被替换的原文本（必须唯一）"},
                    "new_string": {"type": "string", "description": "替换后的新文本"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        )

    @staticmethod
    def _spec_list() -> ToolSpec:
        return ToolSpec(
            name="list_dir",
            description="列出目录条目（名称/类型/大小）。路径相对 workspace 根。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "目录路径，默认 workspace 根"},
                },
            },
        )

    @staticmethod
    def _spec_grep() -> ToolSpec:
        return ToolSpec(
            name="grep",
            description="用正则搜索文件内容，返回 文件:行号:内容。可限定目录和文件 glob。",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python 正则表达式"},
                    "path": {"type": "string", "description": "搜索起点（文件或目录），默认 workspace 根"},
                    "glob": {"type": "string", "description": "限定文件通配符，如 *.py，默认全部文件"},
                },
                "required": ["pattern"],
            },
        )


def create_plugin(config: dict):
    """清单驱动工厂：config.root = 工作区根（默认 workspace）。"""
    return FsTools(config.get("root", "workspace"))