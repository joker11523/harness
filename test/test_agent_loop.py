"""agent_loop.py 的行为测试。

不打真 API：FakeLLM 是测试文件内的剧本回放类（不进 src/），
与真实 OpenAICompatProvider 实现同一个 stream 协议。

跑法（项目根目录下）：
    F:/anaconda/envs/deepseek-harness-python/python.exe -m pytest -v
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.base import Finish, LLMRequest, TextDelta, ToolCallChunk
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry, ToolSpec


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    """剧本回放：每次 stream 消费下一页 chunk（只在测试里使用）。"""

    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests: list[LLMRequest] = []

    async def stream(self, request):
        self.requests.append(request)
        if not self._pages:
            raise RuntimeError("FakeLLM 剧本用完了")
        page = self._pages.pop(0)
        for chunk in page:
            yield chunk


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("你是测试助手。"))

    def build(pages, max_steps=20):
        llm = FakeLLM(pages)
        ctx.set_service("llm", llm)
        return Agent(ctx, log, max_steps=max_steps), llm

    return SimpleNamespace(
        ctx=ctx, log=log, registry=registry, build=build, tmp_path=tmp_path
    )


# ---------------------------------------------------------------------------
# 纯文本回合
# ---------------------------------------------------------------------------

def test_pure_text_turn(env):
    """一个 step 纯文本回复：事件序列完整、返回文本、投影含 system/ user。"""
    agent, llm = env.build([[TextDelta(text="你"), TextDelta(text="好"), Finish(reason="stop")]])

    out = run(agent.run_turn("hi"))

    assert out == "你好"
    types = [e.type for e in env.log.events()]
    assert types == [
        "turn/start", "user/message", "step/start",
        "assistant/message", "step/end", "turn/end",
    ]

    request = llm.requests[0]
    assert request.model == "fake-model"
    assert request.messages[0] == {"role": "system", "content": "你是测试助手。"}
    assert request.messages[1] == {"role": "user", "content": "hi"}
    assert request.tools is None  # 没注册工具就不带 tools


def test_one_assistant_message_per_step_not_per_chunk(env):
    """流式多片文本只落一条 assistant/message（不是每片一条）。"""
    agent, _ = env.build([[TextDelta(text="a"), TextDelta(text="b"), TextDelta(text="c"), Finish(reason="stop")]])

    run(agent.run_turn("hi"))

    assistant = [e for e in env.log.events() if e.type == "assistant/message"]
    assert len(assistant) == 1
    assert assistant[0].content == "abc"


# ---------------------------------------------------------------------------
# 工具调用回合
# ---------------------------------------------------------------------------

def test_tool_call_roundtrip(env):
    """模型要工具 → 执行 → 结果回灌 → 第二 step 文本收尾。"""

    async def echo(args):
        return args["text"]

    env.registry.register(
        ToolSpec(name="echo", description="回显", parameters={"type": "object"}),
        echo,
    )
    agent, llm = env.build([
        [ToolCallChunk(id="c1", name="echo", arguments='{"text": "hi"}'), Finish(reason="tool_calls")],
        [TextDelta(text="完成"), Finish(reason="stop")],
    ])

    out = run(agent.run_turn("调用工具"))

    assert out == "完成"
    types = [e.type for e in env.log.events()]
    assert types == [
        "turn/start", "user/message",
        "step/start", "tool/call", "tool/result", "step/end",
        "step/start", "assistant/message", "step/end",
        "turn/end",
    ]

    call = next(e for e in env.log.events() if e.type == "tool/call")
    assert call.call_id == "c1"
    assert call.tool_name == "echo"
    assert call.args == {"text": "hi"}

    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert result.result == "hi"
    assert result.is_error is False

    # 第二次请求的 messages 里应有工具调用和回灌结果
    second = llm.requests[1]
    assert second.tools is not None  # 注册了工具就带 schema
    assert second.messages[-2]["role"] == "assistant"
    assert second.messages[-2]["tool_calls"][0]["id"] == "c1"
    assert second.messages[-1] == {"role": "tool", "tool_call_id": "c1", "content": "hi"}


def test_unknown_tool_result_is_fed_back(env):
    """未知工具：错误结果回灌给模型，不炸 turn。"""
    agent, llm = env.build([
        [ToolCallChunk(id="c9", name="nope", arguments="{}"), Finish(reason="tool_calls")],
        [TextDelta(text="我换个方式"), Finish(reason="stop")],
    ])

    out = run(agent.run_turn("x"))

    assert out == "我换个方式"
    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert result.is_error is True
    assert "unknown tool" in result.result

    tool_msgs = [m for m in llm.requests[1].messages if m["role"] == "tool"]
    assert "unknown tool" in tool_msgs[0]["content"]


def test_invalid_arguments_json_becomes_error(env):
    """模型给了非法 JSON 参数：记原始值，返回 is_error 结果，不炸 turn。"""

    async def echo(args):
        return args.get("text")

    env.registry.register(ToolSpec(name="echo", description="回显"), echo)
    agent, llm = env.build([
        [ToolCallChunk(id="c2", name="echo", arguments="{not json"), Finish(reason="tool_calls")],
        [TextDelta(text="参数不对我再试"), Finish(reason="stop")],
    ])

    out = run(agent.run_turn("x"))

    assert out == "参数不对我再试"
    call = next(e for e in env.log.events() if e.type == "tool/call")
    assert call.args == {"_raw": "{not json"}       # 原始值不丢
    result = next(e for e in env.log.events() if e.type == "tool/result")
    assert result.is_error is True
    assert "invalid arguments json" in result.result


def test_max_steps_guard(env):
    """模型无限要工具：超过 max_steps 抛错，且 TurnEnd 仍然落盘。"""
    pages = [
        [ToolCallChunk(id=f"c{i}", name="nope", arguments="{}"), Finish(reason="tool_calls")]
        for i in range(5)
    ]
    agent, _ = env.build(pages, max_steps=3)

    with pytest.raises(RuntimeError, match="最大步数"):
        run(agent.run_turn("x"))

    assert env.log.events()[-1].type == "turn/end"   # finally 保证了收尾


def test_empty_final_text_triggers_one_nudge(env):
    """收尾回合为空文本：注入一次提醒拿回最终答复（否则 answer 为空直接判负）。"""
    pages = [
        [Finish(reason="stop")],                                  # 空文本收尾
        [TextDelta(text="最终答复：共 4 个文件。"), Finish(reason="stop")],
    ]
    agent, llm = env.build(pages)

    out = run(agent.run_turn("任务"))

    assert out == "最终答复：共 4 个文件。"
    assert len(llm.requests) == 2
    # 第二次请求里应带着提醒（user/message source=empty-answer-nudge）
    roles = [m["role"] for m in llm.requests[1].messages]
    assert roles.count("user") == 2
    assert "empty-answer-nudge" in {
        e.source for e in env.log.events() if e.type == "user/message"
    }


def test_empty_final_text_nudge_ladder(env):
    """连续空答复：两阶梯补救——①提醒（带 tools）→ ②提醒+禁工具（不带 tools）。"""
    # 注册一个工具，验证第 1 次 nudge 仍带 tools、第 2 次不带
    async def echo(args):
        return "ok"

    env.registry.register(ToolSpec(name="echo", description="回显"), echo)
    pages = [
        [Finish(reason="stop")],                                  # 空文本收尾
        [Finish(reason="stop")],                                  # 第 1 次补救后仍空
        [Finish(reason="stop")],                                  # 第 2 次补救后仍空
    ]
    agent, llm = env.build(pages, max_steps=10)

    out = run(agent.run_turn("任务"))

    assert len(llm.requests) == 3
    assert llm.requests[0].tools is not None       # 正常回合带工具
    assert llm.requests[1].tools is not None       # 第 1 次补救仍带工具
    assert llm.requests[2].tools is None           # 第 2 次补救禁用工具
    # 两次补救后仍空 → 占位文本（失败可见，不再是空串）
    assert out == "[本轮未产出最终答复：模型在收尾阶段连续返回空文本]"


def test_empty_final_text_recovers_on_second_nudge(env):
    """第 2 次补救（禁工具）时模型给出答复：拿到非空文本正常结束。"""
    async def echo(args):
        return "ok"

    env.registry.register(ToolSpec(name="echo", description="回显"), echo)
    pages = [
        [Finish(reason="stop")],
        [Finish(reason="stop")],
        [TextDelta(text="最终答复：修复完成，共 2 处。"), Finish(reason="stop")],
    ]
    agent, llm = env.build(pages, max_steps=10)

    out = run(agent.run_turn("任务"))

    assert out == "最终答复：修复完成，共 2 处。"
    assert llm.requests[2].tools is None
    nudges = [
        e for e in env.log.events()
        if e.type == "user/message" and e.source == "empty-answer-nudge"
    ]
    assert len(nudges) == 2
    assert "不要调用任何工具" in nudges[1].content


# ---------------------------------------------------------------------------
# 投影 / 重放一致性 / 系统提示
# ---------------------------------------------------------------------------

def test_step_ids_are_unique(env):
    """同一 turn 内每个 step 的 step_id 不同。"""

    async def echo(args):
        return "ok"

    env.registry.register(ToolSpec(name="echo", description="回显"), echo)
    agent, _ = env.build([
        [ToolCallChunk(id="c1", name="echo", arguments="{}"), Finish(reason="tool_calls")],
        [TextDelta(text="done"), Finish(reason="stop")],
    ])

    run(agent.run_turn("x"))

    step_ids = [e.step_id for e in env.log.events() if e.type == "step/start"]
    assert len(step_ids) == len(set(step_ids)) == 2


def test_projection_survives_replay(env):
    """replay 后重新投影，消息与内存投影逐条一致（唯一真相源可重建）。"""
    agent, _ = env.build([[TextDelta(text="你好"), Finish(reason="stop")]])
    run(agent.run_turn("hi"))
    expected = agent.project_messages()

    fresh = SessionLog(session_id="s1", logdir_path=str(env.tmp_path))
    fresh.replay()
    rebuilt = Agent(env.ctx, fresh).project_messages()

    assert rebuilt == expected


def test_system_prompt_comes_from_service(env):
    """方案 3：系统提示由 service 提供，投影时动态取用。"""
    provider = SystemPromptProvider("第一段", "第二段")
    provider.add_section("第三段")
    env.ctx.set_service("system_prompt", provider)

    agent, llm = env.build([[TextDelta(text="ok"), Finish(reason="stop")]])
    run(agent.run_turn("hi"))

    system = llm.requests[0].messages[0]
    assert system["role"] == "system"
    assert system["content"] == "第一段\n\n第二段\n\n第三段"

# ---------------------------------------------------------------------------
# E-可中断运行：turn 取消安全（/stop 与线程化输入的地基）
# ---------------------------------------------------------------------------

class TestTurnCancellation:
    def test_cancelled_turn_still_logs_turn_end(self, env):
        """中断的核心不变式：取消后 turn/end 仍落盘（日志完整性）。

        FakeLLM 流式挂起模拟"模型一直在跑"；task.cancel() 模拟 /stop。
        """
        async def slow_stream(request):
            await asyncio.sleep(5)          # 长时间流式挂起
            yield Finish(reason="stop")     # 不会到达

        env.ctx.set_service("llm", type("SlowLLM", (), {
            "model_name": "fake",
            "stream": staticmethod(lambda request: slow_stream(request)),
        })())

        agent = Agent(env.ctx, env.log)

        async def scenario():
            task = asyncio.create_task(agent.run_turn("打断我"))
            await asyncio.sleep(0.05)        # 让 turn 真正开跑（turn/start 已落）
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return env.log.events()

        events = asyncio.run(scenario())

        types = [e.type for e in events]
        assert "turn/start" in types
        assert "turn/end" in types           # ← 取消路径的 finally 仍落盘

    def test_cancelled_mid_tool_logs_no_orphan_call(self, env):
        """取消发生在工具调用等待中：不留下孤儿 tool/call（配对不变式）。"""

        async def blocking_tool(args):
            await asyncio.sleep(5)           # 工具卡住
            return "never"

        env.registry.register(
            ToolSpec(name="block", description="卡住的工具"), blocking_tool,
        )
        # 剧本：页1 要求调 block（进入卡住的工具），页2 挂起（不会到达）
        llm = FakeLLM([
            [ToolCallChunk(id="c1", name="block", arguments="{}"), Finish(reason="tool_calls")],
            [TextDelta(text="never"), Finish(reason="stop")],
        ])
        env.ctx.set_service("llm", llm)
        agent = Agent(env.ctx, env.log)

        async def scenario():
            task = asyncio.create_task(agent.run_turn("x"))
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return env.log.events()

        events = asyncio.run(scenario())
        types = [e.type for e in events]
        assert types.count("tool/call") == types.count("tool/result")  # 配对