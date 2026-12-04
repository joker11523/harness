"""提示词预算体检（/prompt）与工具描述截断的装配层测试。"""
from pathlib import Path

from agent_framework.cli import App
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolSpec


def _app(tmp_path: Path) -> App:
    return App(
        workspace=tmp_path / "workspace",
        sessions_dir=tmp_path / "sessions",
        skills_dirs=None,
        api_key="k",
        base_url="http://127.0.0.1:10000/v1",
        model="chat-lite",
        provider="openai",
        mcp_config_file=None,
        web_search=False,  # 测试不启动浏览器
    )


def test_cmd_prompt_reports_sections_and_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # 避免读到项目根的 AGENTS.md
    app = _app(tmp_path)
    provider = SystemPromptProvider("固定段一", "固定段二")
    provider.set_identity("身份文本")
    provider.set_context_section("记忆召回内容")
    app.ctx.set_service("system_prompt", provider)
    app.registry.register(
        ToolSpec(name="probe", description="探针", parameters={"type": "object"}),
        lambda args: None,
    )

    report = app.cmd_prompt()

    assert "system prompt 合计" in report
    assert "身份段" in report and "固定段 #1" in report and "固定段 #2" in report
    assert "运行时上下文" in report
    assert "tools schema" in report
    assert "占用最大的 5 个工具" in report
    assert "每轮固定开销合计" in report


def test_cmd_prompt_without_provider(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = _app(tmp_path)
    app.ctx.set_service("system_prompt", None)
    assert "未装载" in app.cmd_prompt()


def test_app_mounts_web_search_by_default(tmp_path, monkeypatch):
    """web_search 默认开启：web_fetch 工具随内置 WebTools 装载。"""
    monkeypatch.chdir(tmp_path)
    app = App(
        workspace=tmp_path / "workspace",
        sessions_dir=tmp_path / "sessions",
        skills_dirs=None,
        api_key="k",
        base_url="http://127.0.0.1:10000/v1",
        model="chat-lite",
        provider="openai",
        mcp_config_file=None,
    )
    tools = {t["function"]["name"] for t in app.registry.schema()}
    assert "web_fetch" in tools
    assert "web_search" not in tools           # search_tools 已移除，只剩 web_fetch


def test_app_can_disable_web_search(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = App(
        workspace=tmp_path / "workspace",
        sessions_dir=tmp_path / "sessions",
        skills_dirs=None,
        api_key="k",
        base_url="http://127.0.0.1:10000/v1",
        model="chat-lite",
        provider="openai",
        mcp_config_file=None,
        web_search=False,
    )
    tools = {t["function"]["name"] for t in app.registry.schema()}
    assert "web_fetch" not in tools
