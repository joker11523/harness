"""tools.py 的行为测试。

跑法（项目根目录下）：
    F:/anaconda/envs/deepseek-harness-python/python.exe -m pytest -v
"""
import asyncio

import pytest

from agent_framework import Context
from agent_framework.tools import ToolRegistry, ToolResult, ToolSpec


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def setup():
    ctx = Context()
    registry = ToolRegistry(ctx)
    return ctx, registry


def _echo_spec():
    return ToolSpec(
        name="echo",
        description="原样返回输入",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    )


def _make_fn(sink=None):
    async def fn(args: dict):
        if sink is not None:
            sink.append(args)
        return args.get("text")

    return fn


# ---------------------------------------------------------------------------
# register：登记 / 冲突 / 撤销 / effect
# ---------------------------------------------------------------------------

def test_register_then_execute(setup):
    """注册后可按名执行：args 透传给 fn，结果进 ToolResult。"""
    _, registry = setup
    registry.register(_echo_spec(), _make_fn())

    result = run(registry.execute_tool("echo", "c1", {"text": "hi"}))

    assert isinstance(result, ToolResult)
    assert result.name == "echo"
    assert result.result == "hi"
    assert result.call_id == "c1"
    assert result.is_error is False


def test_register_duplicate_name_fails_loud(setup):
    """同名重复注册：抛 ValueError，不静默覆盖。"""
    _, registry = setup
    registry.register(_echo_spec(), _make_fn())

    with pytest.raises(ValueError, match="echo"):
        registry.register(_echo_spec(), _make_fn())


def test_disposer_unregisters(setup):
    """disposer：撤销后工具不可执行。"""
    ctx, registry = setup
    d = registry.register(_echo_spec(), _make_fn())
    d()

    result = run(registry.execute_tool("echo", "c1", {}))
    assert result.is_error is True
    assert "unknown tool" in str(result.result)


def test_register_is_effect_unload_removes_tool(setup):
    """注册即 effect：ctx.unload_all() 后，工具应自动消失。"""
    ctx, registry = setup
    registry.register(_echo_spec(), _make_fn())
    ctx.unload_all()

    result = run(registry.execute_tool("echo", "c1", {}))
    assert result.is_error is True
    assert "unknown tool" in str(result.result)


def test_disposer_idempotent(setup):
    """disposer 幂等：调两次不报错。"""
    _, registry = setup
    d = registry.register(_echo_spec(), _make_fn())
    d()
    d()  # 不应抛错


# ---------------------------------------------------------------------------
# schema：给模型看的清单
# ---------------------------------------------------------------------------

def test_schema_is_openai_tools_format(setup):
    """schema() 输出 OpenAI tools 数组格式：可直接塞进 LLMRequest.tools。"""
    _, registry = setup
    registry.register(_echo_spec(), _make_fn())

    schema = registry.schema()

    assert schema == [{
        "type": "function",
        "function": {
            "name": "echo",
            "description": "原样返回输入",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
        },
    }]


def test_schema_empty_parameters_default(setup):
    """无参工具：parameters 默认空 dict（wire 上必须发 {}，不能是 null）。"""
    _, registry = setup
    registry.register(ToolSpec(name="ping", description="测试连通"), _make_fn())

    schema = registry.schema()

    assert schema[0]["function"]["parameters"] == {}
    assert schema[0]["function"]["parameters"] is not None


# ---------------------------------------------------------------------------
# execute_tool：两条失败路径
# ---------------------------------------------------------------------------

def test_unknown_tool_returns_error_result(setup):
    """业务失败（未知工具）：返回 is_error 结果，不抛异常。"""
    _, registry = setup

    result = run(registry.execute_tool("nope", "c1", {}))

    assert isinstance(result, ToolResult)     # 是正常返回，不是异常
    assert result.is_error is True
    assert "unknown tool" in str(result.result)
    assert result.call_id == "c1"


def test_tool_exception_becomes_error_result(setup):
    """业务失败（执行体抛异常）：catch 转 is_error 结果，不炸 loop。"""
    _, registry = setup

    async def bad_fn(args: dict):
        raise RuntimeError("命令执行失败")

    registry.register(_echo_spec(), bad_fn)

    result = run(registry.execute_tool("echo", "c2", {}))

    assert result.is_error is True
    assert "RuntimeError" in str(result.result)
    assert "命令执行失败" in str(result.result)


def test_result_carries_call_id_for_pairing(setup):
    """call_id 原样带回结果：loop 靠它和 tool/call 事件配对。"""
    _, registry = setup
    registry.register(_echo_spec(), _make_fn())

    result = run(registry.execute_tool("echo", " SPECIAL-ID ", {"text": "x"}))

    assert result.call_id == " SPECIAL-ID "


def test_two_tools_isolated(setup):
    """注册两个工具互不干扰，各自可按名执行。"""
    _, registry = setup

    async def add_fn(args):
        return args["a"] + args["b"]

    registry.register(_echo_spec(), _make_fn())
    registry.register(
        ToolSpec(name="add", description="加法", parameters={"type": "object"}),
        add_fn,
    )

    r1 = run(registry.execute_tool("echo", "c1", {"text": "q"}))
    r2 = run(registry.execute_tool("add", "c2", {"a": 1, "b": 2}))

    assert r1.result == "q"
    assert r2.result == 3

# ---------------------------------------------------------------------------
# 工具描述截断（上下文预算）
# ---------------------------------------------------------------------------

def test_clip_description_truncates_long_text():
    from agent_framework.tools import MAX_DESCRIPTION_CHARS, _clip_description

    long_text = "干这件事。" + "示例：" + "x" * 2000
    clipped = _clip_description(long_text)
    assert len(clipped) == MAX_DESCRIPTION_CHARS + 1  # 前 500 + 省略号
    assert clipped.endswith("…")
    assert clipped.startswith("干这件事。")


def test_clip_description_keeps_short_text():
    from agent_framework.tools import _clip_description

    assert _clip_description("短描述") == "短描述"
    assert _clip_description("") == ""


def test_schema_applies_description_clip():
    ctx = Context()
    registry = ToolRegistry(ctx)
    registry.register(
        ToolSpec(name="long", description="y" * 5000, parameters={}), lambda a: a
    )
    schema = registry.schema()
    assert schema[0]["function"]["description"].endswith("…")
    assert len(schema[0]["function"]["description"]) <= 501
