"""plugins/search_tools.py 的行为测试。

不起真浏览器：用 FakeBrowser 模拟 playwright server 的 call_tool 协议
（navigate + evaluate），零网络验证解析、反爬、参数校验、共享/自建语义。
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.plugins.search_tools import BrowserSearchTools, SearchError
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


def _eval_payload(payload: dict) -> str:
    """构造 playwright evaluate 的真实返回格式（双重转义）。"""
    return (
        '### Result\n'
        + json.dumps(json.dumps(payload, ensure_ascii=False))
        + '\n### Ran Playwright code\n```js\nawait page.evaluate(...);\n```'
    )


class FakeBrowser:
    def __init__(self, payload=None, nav_error=False):
        self.payload = payload or {"engine_sel": "li.b_algo", "blocked": False, "items": []}
        self.nav_error = nav_error
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        if name == "browser_navigate":
            if self.nav_error:
                return ("导航炸了", True)
            return ("### Page - ok", False)
        if name == "browser_evaluate":
            return (_eval_payload(self.payload), False)
        return ("", True)


def _payload(items, blocked=False):
    return {"engine_sel": "li.b_algo", "blocked": blocked, "items": items}


RESULTS = _payload([
    {"title": "新闻联播官网", "url": "https://tv.cctv.com/lm/xwlb/", "snippet": "央视网新闻联播"},
    {"title": "20261120期主要内容", "url": "https://tv.cctv.com/2026/11/20/VIDExyz.shtml", "snippet": "11月20日新闻联播"},
    {"title": "", "url": "", "snippet": ""},  # 空结果应被过滤
])


@pytest.fixture
def env():
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    return SimpleNamespace(ctx=ctx, registry=registry)


def mount(env, browser):
    plugin = BrowserSearchTools(server=browser)

    async def setup():
        return await plugin.setup(env.ctx)

    return run(setup())


# ---------------------------------------------------------------------------
# 正常路径
# ---------------------------------------------------------------------------

def test_search_returns_results(env):
    browser = FakeBrowser(RESULTS)
    mount(env, browser)

    result = run(env.registry.execute_tool("web_search", "cid", {"query": "新闻联播"}))

    assert result.is_error is False
    body = result.result
    assert body["query"] == "新闻联播"
    assert body["engine"] == "bing"
    assert body["count"] == 2                      # 空结果被过滤
    assert body["results"][0]["title"] == "新闻联播官网"
    assert body["results"][0]["url"] == "https://tv.cctv.com/lm/xwlb/"


def test_search_navigates_to_bing_with_quoted_query(env):
    browser = FakeBrowser(RESULTS)
    mount(env, browser)

    run(env.registry.execute_tool("web_search", "cid", {"query": "新闻 联播"}))

    nav_args = next(a for n, a in browser.calls if n == "browser_navigate")
    assert nav_args["url"] == "https://cn.bing.com/search?q=%E6%96%B0%E9%97%BB+%E8%81%94%E6%92%AD"


def test_search_max_results_limits_output(env):
    many = _payload([
        {"title": f"t{i}", "url": f"https://x.com/{i}", "snippet": ""} for i in range(12)
    ])
    browser = FakeBrowser(many)
    plugin = BrowserSearchTools(server=browser, max_results=3)

    async def setup():
        return await plugin.setup(env.ctx)

    run(setup())

    result = run(env.registry.execute_tool("web_search", "cid", {"query": "x"}))
    assert result.result["count"] == 3


# ---------------------------------------------------------------------------
# 业务失败
# ---------------------------------------------------------------------------

def test_search_blocked_page_is_error(env):
    browser = FakeBrowser(_payload([], blocked=True))
    mount(env, browser)

    result = run(env.registry.execute_tool("web_search", "cid", {"query": "x"}))

    assert result.is_error is True
    assert "安全验证" in str(result.result)


def test_search_nav_failure_is_error(env):
    browser = FakeBrowser(RESULTS, nav_error=True)
    mount(env, browser)

    result = run(env.registry.execute_tool("web_search", "cid", {"query": "x"}))

    assert result.is_error is True
    assert "导航失败" in str(result.result)


def test_search_missing_query_is_error(env):
    browser = FakeBrowser(RESULTS)
    mount(env, browser)

    result = run(env.registry.execute_tool("web_search", "cid", {}))

    assert result.is_error is True


def test_search_bad_engine_rejected(env):
    browser = FakeBrowser(RESULTS)
    mount(env, browser)

    result = run(env.registry.execute_tool("web_search", "cid", {"query": "x", "engine": "google"}))

    assert result.is_error is True
    assert "不支持" in str(result.result)


def test_search_garbage_evaluate_is_error(env):
    class GarbageBrowser(FakeBrowser):
        async def call_tool(self, name, args):
            if name == "browser_evaluate":
                return ("### Result\n不是 JSON\n### Ran", False)
            return await super().call_tool(name, args)

    mount(env, GarbageBrowser(RESULTS))

    result = run(env.registry.execute_tool("web_search", "cid", {"query": "x"}))

    assert result.is_error is True
    assert "无法解析" in str(result.result)


# ---------------------------------------------------------------------------
# 卸载（共享模式不动别人的浏览器）
# ---------------------------------------------------------------------------

def test_dispose_keeps_shared_browser_alive(env):
    browser = FakeBrowser(RESULTS)
    dispose = mount(env, browser)

    async def teardown():
        await dispose()

    run(teardown())

    assert {t["function"]["name"] for t in env.registry.schema()} == set()
    # 共享模式下 disposer 不 await server.close —— FakeBrowser 没有关闭计数，
    # 这里通过"calls 仍可继续"验证它未被关闭/失效
    assert run(browser.call_tool("browser_navigate", {"url": "x"}))[1] is False


def test_plugin_protocol_satisfied_by_search_tools():
    from agent_framework.plugins.protocol import Plugin
    assert isinstance(BrowserSearchTools(server=object()), Plugin)