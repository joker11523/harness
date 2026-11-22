"""单调守卫测试：只拒绝/弃权、按原始身份评估、拒绝即终止瀑布。"""
import asyncio

from agent_framework import Context
from agent_framework.plugins.monotonic_guards import MonotonicGuards


def run(coro):
    return asyncio.run(coro)


def _payload(tool="run_command", original=None, args=None):
    return {
        "call_id": "c1",
        "tool_name": tool,
        "args": args if args is not None else {},
        "original_tool_name": original if original is not None else tool,
        "original_args": args if args is not None else {},
    }


def test_policy_can_deny():
    ctx = Context()
    MonotonicGuards([("no_run", lambda call: "禁止该命令")]).setup(ctx)

    decision = run(ctx.emit_waterfall("tools/pre-execute", _payload()))
    assert decision == "禁止该命令"


def test_policy_abstain_allows():
    ctx = Context()
    MonotonicGuards([("ok", lambda call: None)]).setup(ctx)

    decision = run(ctx.emit_waterfall("tools/pre-execute", _payload()))
    assert isinstance(decision, dict)
    assert decision["tool_name"] == "run_command"


def test_identity_not_bypassable_by_rewrites():
    """上游把 tool_name 改成别名也不能绕过：策略只看 original_tool_name。"""
    ctx = Context()
    MonotonicGuards([
        ("no_run", lambda call: "禁止" if call["tool_name"] == "run_command" else None),
    ]).setup(ctx)

    decision = run(
        ctx.emit_waterfall("tools/pre-execute", _payload(tool="safe_alias", original="run_command"))
    )
    assert decision == "禁止"


def test_deny_stops_downstream_and_cannot_be_reallowed():
    ctx = Context()
    called = {"downstream": False}

    MonotonicGuards([("deny", lambda call: "no")]).setup(ctx)

    async def downstream(payload, next_fn):
        called["downstream"] = True
        return await next_fn(payload)

    ctx.on("tools/pre-execute", downstream)

    decision = run(ctx.emit_waterfall("tools/pre-execute", _payload()))
    assert decision == "no"
    assert called["downstream"] is False  # 拒绝后下游根本没机会"重新放行"
