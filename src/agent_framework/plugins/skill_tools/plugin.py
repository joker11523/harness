"""Skill 插件：把 SKILL.md 技能包接入为"可发现的技能 + 按需加载"（可管理版）。

渐进式披露（progressive disclosure）：
- 装载时只向 system prompt 注入**技能清单**（名称 + 简述），保持上下文轻量；
- 模型需要某个技能时，调用 ``read_skill(name)`` 拿到完整工作流；
- 需要细节资料时调用 ``read_skill_reference(name, file)`` 读 references/ 下的文件。

可管理（多个来源目录 + 单技能开关 + 运行时刷新）：
- **多目录**：``SkillTools(["dir_a", "dir_b"])``，跨目录合并扫描；
- **失败隔离**：单个技能坏（SKILL.md 不可读/frontmatter 解析失败）、目录不存在、
  技能重名 → 记入 ``warnings``（先到先得），**不炸启动**——与外部插件
  "单坏不炸整批"惯例一致；
- **单技能开关**：frontmatter ``enabled: false`` 跳过该技能（零额外文件）；
- **运行时刷新**：``refresh()`` 重扫描全部来源目录并同步更新 system prompt
  清单段（REPL ``/skills refresh``），新增技能无需重启。

技能包目录约定（TeleAgent / dsh 风格）：
    <skill_dir>/SKILL.md        # YAML frontmatter + 正文工作流
    <skill_dir>/references/*    # 可选：补充资料

用法：
    plugin = SkillTools("C:/path/to/skills")   # 传技能根目录或单个技能目录
    plugin = SkillTools(["dir_a", "dir_b"])    # 多目录
    dispose = plugin.setup(ctx)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import yaml

from agent_framework.tools import ToolSpec

_FRONTMATTER = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)\Z", re.S)
_MAX_CONTENT_CHARS = 50_000


@dataclass
class SkillEntry:
    name: str
    description: str
    path: Path
    body: str
    references: list[str] = field(default_factory=list)


class SkillTools:
    """技能插件：扫描技能目录、注入清单、提供按需加载工具。"""

    name = "skill_tools"
    version = "0.2.0"

    def __init__(self, sources: str | Path | Iterable[str | Path], *, inject_prompt: bool = True) -> None:
        if isinstance(sources, (str, Path)):
            sources = [sources]
        self._sources = [Path(s) for s in sources]
        self._inject_prompt = inject_prompt
        self._skills: dict[str, SkillEntry] = {}
        self._disabled: dict[str, str] = {}  # name -> 来源路径（frontmatter enabled: false）
        self.warnings: list[str] = []        # 扫描期警告（坏技能/重名/坏目录），CLI 启动时展示
        self._registry = None
        self._prompt_provider = None
        self._prompt_undo: Callable[[], None] | None = None
        self._scan()

    # ------------------------------------------------------------------
    # 扫描与解析
    # ------------------------------------------------------------------

    def _scan(self) -> None:
        """扫描全部来源目录；单个失败记 warnings 跳过（不炸整批）。"""
        self.warnings = []
        self._disabled = {}
        skills: dict[str, SkillEntry] = {}
        for source in self._sources:
            for skill_dir in self._iter_skill_dirs(source):
                entry = self._load_skill(skill_dir)
                if entry is None:
                    continue  # 坏技能：已记 warnings
                if entry.name in skills:
                    self.warnings.append(
                        f"技能重名: {entry.name!r}（保留 {skills[entry.name].path}，"
                        f"跳过 {skill_dir}）"
                    )
                    continue
                skills[entry.name] = entry
        self._skills = skills

    def _iter_skill_dirs(self, source: Path) -> Iterable[Path]:
        """列出一个来源目录下的技能目录；目录缺失记警告跳过。"""
        if (source / "SKILL.md").is_file():
            yield source
            return
        if not source.is_dir():
            self.warnings.append(f"技能目录不存在: {source}")
            return
        for child in sorted(source.iterdir()):
            if child.is_dir() and (child / "SKILL.md").is_file():
                yield child

    def _load_skill(self, skill_dir: Path) -> SkillEntry | None:
        """解析一个技能目录；失败记警告返回 None（跳过该技能）。"""
        try:
            text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            self.warnings.append(f"技能无法读取: {skill_dir} ({exc})")
            return None

        meta: dict = {}
        body = text
        match = _FRONTMATTER.match(text)
        if match:
            try:
                parsed = yaml.safe_load(match.group(1)) or {}
                if isinstance(parsed, dict):
                    meta = parsed
            except yaml.YAMLError as exc:
                self.warnings.append(f"技能 frontmatter 解析失败: {skill_dir} ({exc})")
            body = match.group(2)

        name = str(meta.get("name") or skill_dir.name)
        if meta.get("enabled") is False:
            self._disabled[name] = skill_dir.as_posix()
            return None

        description = str(
            meta.get("description_cn") or meta.get("description") or ""
        ).strip()

        refs_dir = skill_dir / "references"
        references = (
            sorted(p.relative_to(refs_dir).as_posix() for p in refs_dir.rglob("*") if p.is_file())
            if refs_dir.is_dir()
            else []
        )
        return SkillEntry(
            name=name,
            description=description,
            path=skill_dir,
            body=body.strip(),
            references=references,
        )

    # ------------------------------------------------------------------
    # 自省（CLI /skills 命令用）
    # ------------------------------------------------------------------

    @property
    def skills(self) -> dict[str, SkillEntry]:
        """当前已装载的技能（name → entry）。"""
        return dict(self._skills)

    @property
    def sources(self) -> list[Path]:
        """扫描来源目录列表。"""
        return list(self._sources)

    @property
    def disabled(self) -> dict[str, str]:
        """被 frontmatter enabled: false 禁用的技能（name → 路径）。"""
        return dict(self._disabled)

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        self._registry = ctx.get_service("tools")
        disposers: list[Callable[[], None]] = [
            self._registry.register(self._spec_list(), self.list_skills),
            self._registry.register(self._spec_read(), self.read_skill),
            self._registry.register(self._spec_reference(), self.read_reference),
        ]

        if self._inject_prompt:
            try:
                self._prompt_provider = ctx.get_service("system_prompt")
            except Exception:  # 没注册 system_prompt 服务：跳过注入，仅保留工具
                self._prompt_provider = None
        self._inject_prompt_section()

        def dispose() -> None:
            self._remove_prompt_section()
            for disposer in reversed(disposers):  # LIFO
                disposer()

        return dispose

    def _inject_prompt_section(self) -> None:
        """把当前技能清单段注入 system prompt（可重复调用，先撤旧段）。"""
        self._remove_prompt_section()
        if self._prompt_provider is None or not self._skills:
            return
        undo = self._prompt_provider.add_section(self._prompt_section())
        if callable(undo):
            self._prompt_undo = undo

    def _remove_prompt_section(self) -> None:
        if self._prompt_undo is not None:
            self._prompt_undo()
            self._prompt_undo = None

    def refresh(self) -> list[str]:
        """运行时热刷新：重扫描全部来源目录，同步更新 system prompt 清单段。

        返回本次扫描产生的警告（供 REPL 直接展示）；刷新后工具调用
        （list_skills / read_skill）自动使用新清单。
        """
        self._scan()
        self._inject_prompt_section()
        return self.warnings

    def _prompt_section(self) -> str:
        lines = ["可用技能（需要时用 read_skill 加载完整工作流）："]
        for entry in self._skills.values():
            brief = entry.description.replace("\n", " ").strip()
            if len(brief) > 200:
                brief = brief[:200] + "…"
            lines.append(f"- {entry.name}: {brief}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    async def list_skills(self, _args: dict) -> dict:
        return {
            "skills": [
                {"name": e.name, "description": e.description} for e in self._skills.values()
            ]
        }

    async def read_skill(self, args: dict) -> dict:
        name = self._require(args, "name")
        entry = self._skills.get(name)
        if entry is None:
            raise KeyError(f"未知技能: {name!r}（可用: {', '.join(self._skills)}）")
        return {
            "name": entry.name,
            "path": entry.path.as_posix(),
            "content": entry.body[:_MAX_CONTENT_CHARS],
            "references": entry.references,
        }

    async def read_reference(self, args: dict) -> dict:
        name = self._require(args, "name")
        file_name = self._require(args, "file")
        entry = self._skills.get(name)
        if entry is None:
            raise KeyError(f"未知技能: {name!r}")

        target = (entry.path / "references" / file_name).resolve()
        refs_root = (entry.path / "references").resolve()
        if not target.is_relative_to(refs_root):
            raise PermissionError(f"access denied: {file_name} 越出技能 references 目录")
        if not target.is_file():
            raise FileNotFoundError(f"references 文件不存在: {file_name}")

        text = target.read_text(encoding="utf-8", errors="replace")
        return {"name": name, "file": file_name, "content": text[:_MAX_CONTENT_CHARS]}

    @staticmethod
    def _require(args: dict, key: str) -> str:
        value = args.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"缺少参数 {key}")
        return value

    # ------------------------------------------------------------------
    # 工具声明
    # ------------------------------------------------------------------

    @staticmethod
    def _spec_list() -> ToolSpec:
        return ToolSpec(
            name="list_skills",
            description="列出当前可用的技能（名称 + 简述）。",
            parameters={"type": "object", "properties": {}},
        )

    @staticmethod
    def _spec_read() -> ToolSpec:
        return ToolSpec(
            name="read_skill",
            description=(
                "加载指定技能的完整工作流（SKILL.md 正文），并列出其参考资料。"
                "决定使用某个技能后应先调用本工具再按其中步骤执行。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名称（来自技能清单）"},
                },
                "required": ["name"],
            },
        )

    @staticmethod
    def _spec_reference() -> ToolSpec:
        return ToolSpec(
            name="read_skill_reference",
            description="读取技能 references/ 目录下的参考资料文件。",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名称"},
                    "file": {"type": "string", "description": "references 下的相对路径"},
                },
                "required": ["name", "file"],
            },
        )


def create_plugin(config: dict):
    """清单驱动工厂：config.skills_dirs = 技能目录列表（不存在的目录跳过）。"""
    from pathlib import Path as _Path
    dirs = [_Path(d) for d in (config.get("skills_dirs") or []) if _Path(d).is_dir()]
    return SkillTools(dirs)
