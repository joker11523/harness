"""plugins/skill_tools.py 的行为测试（可管理版）。

覆盖：扫描/解析 frontmatter、清单、按需加载、references 读取与越界防护、
system prompt 注入与撤销、多目录合并、失败隔离（坏技能/重名/坏目录）、
单技能 enabled 开关、运行时热刷新（refresh）、真实技能包可加载。
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.plugins.skill_tools import SkillTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

REAL_SKILLS = Path(r"C:\Users\dell\.config\TeleAgent\skills")


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def skills_root(tmp_path):
    root = tmp_path / "skills"

    a = root / "alpha"
    (a / "references").mkdir(parents=True)
    (a / "SKILL.md").write_text(
        "---\n"
        "name: alpha-skill\n"
        "description: >\n"
        "  Alpha 技能说明，多行折叠。\n"
        "name_cn: Alpha 技能\n"
        "---\n\n"
        "# Alpha\n\n## Workflow\n\n1. 第一步\n2. 第二步\n",
        encoding="utf-8",
    )
    (a / "references" / "notes.md").write_text("# Notes\n\n参考资料内容\n", encoding="utf-8")

    b = root / "beta"
    b.mkdir(parents=True)
    (b / "SKILL.md").write_text(
        "---\nname: beta-skill\ndescription: Beta 技能\n---\n\n# Beta\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def env(skills_root):
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    provider = SystemPromptProvider("基础提示")
    ctx.set_service("system_prompt", provider)
    plugin = SkillTools(skills_root)
    dispose = plugin.setup(ctx)
    return SimpleNamespace(
        ctx=ctx, registry=registry, provider=provider, plugin=plugin, dispose=dispose
    )


def call(env, tool_name, **args):
    return run(env.registry.execute_tool(tool_name, "cid", args))


# ---------------------------------------------------------------------------
# 扫描与清单
# ---------------------------------------------------------------------------

def test_scans_skills_and_parses_frontmatter(skills_root):
    plugin = SkillTools(skills_root)

    assert set(plugin._skills) == {"alpha-skill", "beta-skill"}
    alpha = plugin._skills["alpha-skill"]
    assert "Alpha 技能说明" in alpha.description      # 折叠块被 yaml 正确拼接
    assert alpha.references == ["notes.md"]
    assert "# Alpha" in alpha.body                     # 正文不含 frontmatter


def test_accepts_single_skill_dir(skills_root):
    plugin = SkillTools(skills_root / "alpha")
    assert set(plugin._skills) == {"alpha-skill"}


def test_duplicate_skill_name_first_wins_with_warning(tmp_path):
    """重名：先到先得 + 警告（不炸构造，与失败隔离策略一致）。"""
    root = tmp_path / "dup"
    for sub in ("x", "y"):
        d = root / sub
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text("---\nname: same\n---\n\nbody\n", encoding="utf-8")

    plugin = SkillTools(root)
    assert set(plugin._skills) == {"same"}
    assert plugin._skills["same"].path == (root / "x")
    assert any("重名" in w for w in plugin.warnings)


# ---------------------------------------------------------------------------
# 可管理：多目录 / 失败隔离 / 开关 / 热刷新
# ---------------------------------------------------------------------------

def test_multiple_sources_merge(tmp_path):
    """多目录合并扫描，跨目录技能共居一个清单。"""
    a = tmp_path / "a"
    b = tmp_path / "b"
    for root, name in ((a, "skill-a"), (b, "skill-b")):
        root.mkdir(parents=True)
        (root / "s").mkdir()
        (root / "s" / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} 说明\n---\n\n# {name}\n",
            encoding="utf-8",
        )

    plugin = SkillTools([a, b])
    assert set(plugin._skills) == {"skill-a", "skill-b"}
    assert plugin.warnings == []


def test_bad_skill_isolated_with_warning(tmp_path):
    """坏技能（SKILL.md 非合法 utf-8 文本）跳过并记警告，其余技能照常。"""
    root = tmp_path / "skills"
    (root / "good").mkdir(parents=True)
    (root / "good" / "SKILL.md").write_text("---\nname: good\n---\n\n# 好\n", encoding="utf-8")
    (root / "bad").mkdir()
    # SKILL.md 是二进制内容 → read_text 抛 UnicodeDecodeError → 警告隔离
    (root / "bad" / "SKILL.md").write_bytes(b"\xff\xfe\x00\x01 not utf-8")

    plugin = SkillTools(root)
    assert set(plugin._skills) == {"good"}
    assert any("无法读取" in w for w in plugin.warnings)


def test_missing_source_dir_warns_not_raises(tmp_path):
    """来源目录不存在 → 警告跳过（不炸构造）。"""
    plugin = SkillTools(tmp_path / "nope")
    assert plugin._skills == {}
    assert any("不存在" in w for w in plugin.warnings)


def test_disabled_skill_skipped_and_tracked(tmp_path):
    """frontmatter enabled: false → 跳过并进 disabled 清单。"""
    root = tmp_path / "skills"
    (root / "off").mkdir(parents=True)
    (root / "off" / "SKILL.md").write_text(
        "---\nname: off-skill\nenabled: false\n---\n\n# 关\n", encoding="utf-8"
    )
    (root / "on").mkdir()
    (root / "on" / "SKILL.md").write_text(
        "---\nname: on-skill\n---\n\n# 开\n", encoding="utf-8"
    )

    plugin = SkillTools(root)
    assert set(plugin._skills) == {"on-skill"}
    assert set(plugin.disabled) == {"off-skill"}


def test_refresh_hot_reloads_skills_and_prompt(tmp_path):
    """refresh：新增/移除技能无需重启，system prompt 清单段同步更新。"""
    root = tmp_path / "skills"
    (root / "one").mkdir(parents=True)
    (root / "one" / "SKILL.md").write_text(
        "---\nname: one-skill\ndescription: 技能一\n---\n\n# One\n", encoding="utf-8"
    )

    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    provider = SystemPromptProvider("基础提示")
    ctx.set_service("system_prompt", provider)
    plugin = SkillTools(root)
    plugin.setup(ctx)

    assert "one-skill" in provider.build()

    # 运行时新增技能 two-skill
    (root / "two").mkdir()
    (root / "two" / "SKILL.md").write_text(
        "---\nname: two-skill\ndescription: 技能二\n---\n\n# Two\n", encoding="utf-8"
    )
    warnings = plugin.refresh()
    assert warnings == []
    assert set(plugin.skills) == {"one-skill", "two-skill"}
    assert "two-skill" in provider.build()

    # 移除技能 one
    import shutil as _shutil
    _shutil.rmtree(root / "one")
    plugin.refresh()
    assert set(plugin.skills) == {"two-skill"}
    assert "one-skill" not in provider.build()
    assert "two-skill" in provider.build()

    # 清单段不重复注入
    assert provider.build().count("可用技能") == 1


def test_public_accessors(skills_root):
    plugin = SkillTools(skills_root)
    assert set(plugin.skills) == {"alpha-skill", "beta-skill"}
    assert plugin.sources == [skills_root]
    assert plugin.disabled == {}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def test_list_skills_tool(env):
    result = call(env, "list_skills")

    assert result.is_error is False
    names = {s["name"] for s in result.result["skills"]}
    assert names == {"alpha-skill", "beta-skill"}


def test_read_skill_returns_body_and_references(env):
    result = call(env, "read_skill", name="alpha-skill")

    assert result.is_error is False
    assert "## Workflow" in result.result["content"]
    assert "第一步" in result.result["content"]
    assert "description" not in result.result["content"]   # frontmatter 已剥离
    assert result.result["references"] == ["notes.md"]


def test_read_unknown_skill_is_error(env):
    result = call(env, "read_skill", name="nope")

    assert result.is_error is True
    assert "未知技能" in str(result.result)


def test_read_skill_reference(env):
    result = call(env, "read_skill_reference", name="alpha-skill", file="notes.md")

    assert result.is_error is False
    assert "参考资料内容" in result.result["content"]


def test_reference_traversal_denied(env):
    result = call(env, "read_skill_reference", name="alpha-skill", file="../SKILL.md")

    assert result.is_error is True
    assert "access denied" in str(result.result)


# ---------------------------------------------------------------------------
# system prompt 注入 / 卸载
# ---------------------------------------------------------------------------

def test_prompt_section_injected_and_removed(env):
    prompt = env.provider.build()
    assert "可用技能" in prompt
    assert "alpha-skill" in prompt

    env.dispose()
    assert "可用技能" not in env.provider.build()
    assert {t["function"]["name"] for t in env.registry.schema()} == set()


# ---------------------------------------------------------------------------
# 真实技能包（用户提供的 cctv-news-digest）
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not (REAL_SKILLS / "cctv-news-digest" / "SKILL.md").is_file(), reason="真实技能包不存在")
def test_real_cctv_skill_loads():
    plugin = SkillTools(REAL_SKILLS / "cctv-news-digest")
    entry = plugin._skills["cctv-news-digest"]

    assert "新闻联播" in entry.description
    assert "Step 1" in entry.body
    assert "output-template.md" in entry.references
    assert "data-sources.md" in entry.references