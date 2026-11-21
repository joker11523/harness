"""context.py 六件套的行为测试。

跑法（项目根目录下）：
    F:/anaconda/envs/deepseek-harness-python/python.exe -m pytest -v

说明：
- emit / emit_waterfall 是 async 方法。为了不依赖 pytest-asyncio 插件，
  所有 async 场景都由 run() 在独立事件循环里驱动，测试函数本身保持同步。
- 每个用例对应一条"设计契约"，挂了就说明对应设计点被破坏了。
"""
import asyncio

import pytest

from agent_framework import Context


def run(coro):
    """在独立事件循环里执行一个协程。"""
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# on / emit：订阅与广播
# ---------------------------------------------------------------------------

def test_emit_delivers_payload_to_subscriber():
    """订阅者能按注册顺序收到 emit 的 payload。"""
    ctx = Context()
    received = []

    async def handler(payload):
        received.append(payload)

    ctx.on("turn/start", handler)
    run(ctx.emit("turn/start", {"seq": 1}))

    assert received == [{"seq": 1}]


def test_emit_without_listeners_is_silent():
    """没有任何订阅者的事件，emit 静默通过，不抛错。"""
    ctx = Context()
    run(ctx.emit("no/such-event", {"a": 1}))  # 不应抛错


def test_emit_isolates_handler_exceptions():
    """一个 handler 抛异常不拖垮其他 handler（广播隔离）。"""
    ctx = Context()
    received = []

    async def bad(_payload):
        raise RuntimeError("handler A 崩了")

    async def good(payload):
        received.append(payload)

    ctx.on("x", bad)
    ctx.on("x", good)
    run(ctx.emit("x", {"ok": True}))

    assert received == [{"ok": True}]  # good 仍然收到了


def test_disposer_unsubscribes_and_is_idempotent():
    """disposer 撤销订阅；重复调用不报错、不重复生效（幂等）。"""
    ctx = Context()
    received = []

    async def handler(payload):
        received.append(payload)

    disposer = ctx.on("x", handler)
    run(ctx.emit("x", 1))
    disposer()
    run(ctx.emit("x", 2))
    disposer()  # 第二次调用：应是无操作，不抛错

    assert received == [1]  # 只收到撤销前的那次


def test_duplicate_subscription_dispatches_twice():
    """同一 handler 订阅两次 → 派发两次（当前框架的既定行为，文档化）。"""
    ctx = Context()
    count = []

    async def handler(_payload):
        count.append(1)

    ctx.on("x", handler)
    ctx.on("x", handler)
    run(ctx.emit("x", None))

    assert len(count) == 2


def test_empty_event_list_cleaned_after_dispose():
    """撤销后事件 key 被清理，不残留空列表（防泄漏）。"""
    ctx = Context()

    async def handler(_payload):
        pass

    d = ctx.on("x", handler)
    d()
    assert "x" not in ctx._listeners


# ---------------------------------------------------------------------------
# emit_waterfall：瀑布派发（放行 / 改写 / 短路）
# ---------------------------------------------------------------------------

def test_waterfall_passes_through_all_stages():
    """两站都调 next：货物走完全程，终点 payload 就是返回值。"""
    ctx = Context()

    async def station1(payload, next_fn):
        return await next_fn(payload)

    async def station2(payload, next_fn):
        return await next_fn(payload)

    ctx.on("guard", station1)
    ctx.on("guard", station2)

    result = run(ctx.emit_waterfall("guard", {"n": 1}))
    assert result == {"n": 1}


def test_waterfall_rewrites_payload():
    """中间站改写 payload：下一站收到改写后的版本，终点返回改写值。"""
    ctx = Context()
    seen = []

    async def rewriter(payload, next_fn):
        return await next_fn({"n": payload["n"] + 1})

    async def observer(payload, next_fn):
        seen.append(payload)
        return await next_fn(payload)

    ctx.on("guard", rewriter)
    ctx.on("guard", observer)

    result = run(ctx.emit_waterfall("guard", {"n": 1}))
    assert seen == [{"n": 2}]      # 第二站收到的是改写后的
    assert result == {"n": 2}      # 终点返回的也是改写后的


def test_waterfall_short_circuit_skips_rest():
    """第一站不调 next：短路。第二站根本不该被执行，返回短路值。"""
    ctx = Context()
    executed = []

    async def gatekeeper(_payload, _next_fn):
        executed.append("station1")
        return "rejected"          # 短路：不调 next，返回拒绝结果

    async def should_not_run(_payload, _next_fn):
        executed.append("station2")  # 如果这行被执行了，设计就被破坏了
        return await _next_fn(_payload)

    ctx.on("guard", gatekeeper)
    ctx.on("guard", should_not_run)

    result = run(ctx.emit_waterfall("guard", {"n": 1}))
    assert result == "rejected"
    assert executed == ["station1"]  # 第二站确实没跑


def test_waterfall_without_handlers_returns_payload():
    """没有站点：直通，原样返回 payload。"""
    ctx = Context()
    result = run(ctx.emit_waterfall("no/handlers", {"a": 1}))
    assert result == {"a": 1}


def test_waterfall_propagates_handler_exception():
    """站点抛异常：异常直接上抛（与 emit 的隔离策略故意相反）。"""
    ctx = Context()

    async def broken(_payload, _next_fn):
        raise RuntimeError("站点炸了")

    ctx.on("guard", broken)

    with pytest.raises(RuntimeError, match="站点炸了"):
        run(ctx.emit_waterfall("guard", {}))


# ---------------------------------------------------------------------------
# effect / unload_all：副作用登记与 LIFO 回滚
# ---------------------------------------------------------------------------

def test_unload_all_runs_effects_lifo():
    """卸载按 LIFO 执行：后注册的清理先跑（依赖顺序正确）。"""
    ctx = Context()
    order = []

    ctx.effect(lambda: order.append(1))
    ctx.effect(lambda: order.append(2))
    ctx.effect(lambda: order.append(3))

    ctx.unload_all()

    assert order == [3, 2, 1]


def test_unload_all_isolates_cleanup_failures():
    """一个清理函数抛错：其他清理仍然执行完（互不拖垮）。"""
    ctx = Context()
    done = []

    ctx.effect(lambda: done.append("first"))
    ctx.effect(lambda: (_ for _ in ()).throw(RuntimeError("清理炸了")))
    ctx.effect(lambda: done.append("last"))

    ctx.unload_all()

    assert done == ["last", "first"]  # LIFO 顺序执行，中间那个失败被跳过


def test_unload_all_blocks_new_registrations():
    """unload_all 之后 Context 进入销毁态：on/effect/set_service 全部拒绝。"""
    ctx = Context()

    async def handler(_payload):
        pass

    ctx.unload_all()

    with pytest.raises(Exception, match="disposed"):
        ctx.on("x", handler)
    with pytest.raises(Exception, match="disposed"):
        ctx.effect(lambda: None)
    with pytest.raises(Exception, match="disposed"):
        ctx.set_service("llm", object())


def test_unload_all_clears_listeners():
    """卸载后订阅表一并清空（不留内存泄漏）。"""
    ctx = Context()

    async def handler(_payload):
        pass

    ctx.on("x", handler)
    ctx.unload_all()

    assert ctx._listeners == {}


def test_effect_disposer_runs_cleanup_once():
    """effect 返回的 disposer：执行清理且幂等，且已执行的清理不再进入 unload_all。"""
    ctx = Context()
    calls = []

    def cleanup():
        calls.append(1)

    d = ctx.effect(cleanup)
    d()
    d()  # 第二次：幂等，不再执行
    ctx.unload_all()  # 已被手动撤销的清理不应重复执行

    assert calls == [1]


# ---------------------------------------------------------------------------
# set_service / get_service：能力容器
# ---------------------------------------------------------------------------

def test_get_service_missing_raises():
    """取不存在的服务：fail loud 抛错，绝不静默返回 None。"""
    ctx = Context()
    with pytest.raises(Exception, match="llm"):
        ctx.get_service("llm")


def test_service_roundtrip():
    """登记后按名取回同一个对象。"""
    ctx = Context()
    svc = object()
    ctx.set_service("llm", svc)
    assert ctx.get_service("llm") is svc


def test_service_dispose_removes_and_is_idempotent():
    """初次登记的 disposer：撤销后 key 消失；重复调用不报错。"""
    ctx = Context()
    svc = object()
    dispose = ctx.set_service("llm", svc)

    dispose()
    with pytest.raises(Exception, match="llm"):
        ctx.get_service("llm")

    dispose()  # 第二次：幂等无操作，不抛错


def test_service_replace_restores_previous():
    """替换链的撤销语义：B 替换 A 后撤销 B → 必须还原成 A。"""
    ctx = Context()
    svc_a = object()
    svc_b = object()

    dispose_a = ctx.set_service("llm", svc_a)
    dispose_b = ctx.set_service("llm", svc_b)   # B 覆盖 A
    assert ctx.get_service("llm") is svc_b

    dispose_b()                                 # 撤销 B：应还原为 A
    assert ctx.get_service("llm") is svc_a      # ← 当前实现会在这里挂

    dispose_a()                                 # 撤销 A：key 应彻底消失
    with pytest.raises(Exception, match="llm"):
        ctx.get_service("llm")


def test_service_dispose_idempotent_after_replace():
    """替换场景下 disposer 幂等：撤销两次不报错。"""
    ctx = Context()
    svc_a = object()
    svc_b = object()

    dispose_a = ctx.set_service("llm", svc_a)
    dispose_b = ctx.set_service("llm", svc_b)

    dispose_b()
    dispose_b()  # 第二次：无操作
    assert ctx.get_service("llm") is svc_a
