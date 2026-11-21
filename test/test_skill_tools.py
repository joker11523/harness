"""plugins/skill_tools.py 的行为测试。

覆盖：扫描/解析 frontmatter、清单、按需加载、references 读取与越界防护、
system prompt 注入与撤销、真实技能包（cctv-news-digest）可加载。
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


def test_duplicate_skill_name_fails_loud(tmp_path):
    root = tmp_path / "dup"
    for sub in ("x", "y"):
        d = root / sub
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text("---\nname: same\n---\n\nbody\n", encoding="utf-8")

    with pytest.raises(ValueError, match="重名"):
        SkillTools(root)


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