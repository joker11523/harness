"""reporting_guidance 段的接线测试。

P2/P3 修复的回归：三段准则（汇报 / 敏感信息 / 工作区整洁）必须真的进
system prompt——此前 reporting_guidance.py 只有定义没接线，等于死代码。
"""
import pytest

from agent_framework.reporting_guidance import (
    REPORTING_GUIDANCE,
    SENSITIVE_DATA_GUIDANCE,
    WORKSPACE_HYGIENE_GUIDANCE,
    add_reporting_guidance,
)
from agent_framework.system_prompt import SystemPromptProvider


def test_all_sections_injected():
    provider = SystemPromptProvider("你是测试助手。")
    add_reporting_guidance(provider)

    prompt = provider.build()
    assert "## 结果汇报准则" in prompt
    assert "## 敏感信息处理准则" in prompt
    assert "## 工作区整洁准则" in prompt


def test_idempotent():
    provider = SystemPromptProvider("你是测试助手。")
    add_reporting_guidance(provider)
    add_reporting_guidance(provider)

    assert provider.build().count("## 结果汇报准则") == 1
    assert provider.build().count("## 敏感信息处理准则") == 1


def test_sensitive_guidance_requires_no_credential_echo():
    """准则文案必须包含"不在答复中复述凭据"与"不外发"两条硬要求。"""
    assert "原文复述" in SENSITIVE_DATA_GUIDANCE
    assert "不要把本地文件" in SENSITIVE_DATA_GUIDANCE


def test_cli_app_wires_guidance(tmp_path, monkeypatch):
    """App 构造后 system_prompt 服务里必须带三段准则。"""
    import asyncio

    monkeypatch.setattr("sys.stdin", None)
    from agent_framework.cli import App

    app = App(
        workspace=tmp_path / "ws",
        sessions_dir=tmp_path / "sessions",
        skills_dirs=None,
        api_key="",
        base_url="http://127.0.0.1:1/v1",
        model="test-model",
        provider="openai",
        models_file=tmp_path / "models.json",
        plugins_dir=None,
        db_sources_file=None,
        db_permissions_file=None,
        mcp_config_file=None,
        color=False,
    )
    prompt = app.ctx.get_service("system_prompt").build()
    assert REPORTING_GUIDANCE.strip().splitlines()[0] in prompt
    assert SENSITIVE_DATA_GUIDANCE.strip().splitlines()[0] in prompt
    assert WORKSPACE_HYGIENE_GUIDANCE.strip().splitlines()[0] in prompt
