"""headless 运行兜底 + 答复清洗的行为测试。

回归来源（agent_eval 2026-11-29 GAIA）：
- 2a649bb1 s1：LLM 流停顿 60s → StreamStallError 穿透进程，answer 为空；
- 5b2a14e8 s2：read_file 读 JPG → 26 万 tokens → HTTP 400 → 进程崩溃；
- 853c8244 s2：模型把工具调用语法当正文输出，最终答复是工具标记碎片。
"""
import asyncio

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.cli import _strip_tool_markup
from agent_framework.llm.base import Finish, LLMRequest, TextDelta, ToolCallChunk
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

PIPE = "｜"  # 全角竖线（DeepSeek 工具标记的边界符）
TAG = f"<{PIPE}DSML{PIPE}"


# ---------------------------------------------------------------------------
# 答复清洗
# ---------------------------------------------------------------------------

def test_strip_tool_markup_removes_dsml_block():
    """模型误输出的工具调用标记块应被剥掉（标记用拼接构造，避免源码里出现原始符号）。"""
    text = (
        "结论未能完成。\n\n"
        f"{TAG} calls>\n"
        f"{TAG} invoke name=\"web_fetch\">\n"
        f"{TAG} parameter name=\"url\" string=\"true\">https://x</{PIPE}DSML{PIPE} parameter>\n"
        f"</{PIPE}DSML{PIPE} invoke>\n"
        f"</{PIPE}DSML{PIPE} calls>\n"
    )
    cleaned = _strip_tool_markup(text)
    assert "DSML" not in cleaned
    assert "invoke" not in cleaned
    assert cleaned == "结论未能完成。"


def test_strip_tool_markup_keeps_normal_text():
    assert _strip_tool_markup("答案：536") == "答案：536"
    assert _strip_tool_markup("") == ""


# ---------------------------------------------------------------------------
# run_turn 异常 → recent_assistant_text 兜底
# ---------------------------------------------------------------------------

class _BoomLLM:
    """第 1 次返回文本 + 工具调用（保证循环继续），第 2 次抛流中断异常。"""

    model_name = "boom"

    def __init__(self):
        self.calls = 0

    async def stream(self, request: LLMRequest):
        self.calls += 1
        if self.calls == 1:
            yield TextDelta(text="已取得部分信息：站点虹桥站。")
            yield ToolCallChunk(id="c1", name="missing_tool", arguments="{}")
            yield Finish(reason="tool_calls")
            return
        raise RuntimeError("StreamStallError: 流中停顿超时：60.0 秒无新数据")


def _make_agent(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    ctx.set_service("tools", ToolRegistry(ctx))
    ctx.set_service("system_prompt", SystemPromptProvider("t"))
    ctx.set_service("llm", _BoomLLM())
    return Agent(ctx, log, max_steps=5)


def test_recent_assistant_text_after_exception(tmp_path):
    """异常前已产出的文本可从会话日志回放出来（不整轮丢失）。"""
    agent = _make_agent(tmp_path)

    with pytest.raises(RuntimeError, match="StreamStallError"):
        asyncio.run(agent.run_turn("任务"))

    recovered = agent.recent_assistant_text()
    assert "虹桥站" in recovered


def test_recent_assistant_text_empty_when_nothing_produced(tmp_path):
    agent = _make_agent(tmp_path)
    assert agent.recent_assistant_text() == ""
