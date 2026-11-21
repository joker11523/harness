"""plugins/web_tools.py 的行为测试。

用 httpx.MockTransport 伪造响应（零网络）覆盖：解析/截断/链接、
参数校验、非 HTML、>=400 语义、传输异常、卸载。
"""
import asyncio
from types import SimpleNamespace

import httpx
import pytest

from agent_framework import Context
from agent_framework.plugins.web_tools import WebTools
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


SAMPLE_HTML = """
<html>
<head><title>新闻联播 - 央视网</title><script>var x = 1;</script></head>
<body>
<nav><a href="/index">首页</a></nav>
<a href="/2026/11/20/VIDEabc.shtml">20261120 新闻联播完整版</a>
<a href="/2026/11/20/VIDEabc.shtml">重复链接</a>
<a href="https://tv.cctv.com/lm/xwlb/day/20261121.shtml">11月21日当期</a>
<p>这里是正文内容，包含一段有意义的文本。</p>
<style>.hidden { display: none; }</style>
</body>
</html>
"""


@pytest.fixture
def env():
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    def build(handler, **kwargs):
        transport = httpx.MockTransport(handler)
        plugin = WebTools(transport=transport, **kwargs)
        dispose = plugin.setup(ctx)
        return SimpleNamespace(
            ctx=ctx, registry=registry, plugin=plugin, dispose=dispose
        )

    return build


def call(env, **args):
    return run(env.registry.execute_tool("web_fetch", "cid", args))


def make_handler(html=SAMPLE_HTML, status=200, content_type="text/html; charset=utf-8"):
    def handler(request):
        return httpx.Response(status, content=html.encode("utf-8"),
                              headers={"content-type": content_type})
    return handler


# ---------------------------------------------------------------------------
# 正常抓取
# ---------------------------------------------------------------------------

def test_fetch_parses_title_text_links(env):
    ws = env(make_handler())
    result = call(ws, url="https://tv.cctv.com/lm/xwlb/")

    assert result.is_error is False
    body = result.result
    assert body["status"] == 200
    assert body["title"] == "新闻联播 - 央视网"
    assert "正文内容" in body["text"]
    assert "var x = 1" not in body["text"]          # script 剥离
    assert ".hidden" not in body["text"]            # style 剥离
    # 链接去重 + 相对转绝对
    assert "https://tv.cctv.com/2026/11/20/VIDEabc.shtml" in body["links"]
    assert body["links"].count("https://tv.cctv.com/2026/11/20/VIDEabc.shtml") == 1
    assert "https://tv.cctv.com/index" in body["links"]
    assert body["truncated"] is False


def test_fetch_truncates_long_text(env):
    big = "<html><body>" + "字" * 5000 + "</body></html>"
    ws = env(make_handler(big), max_chars=2000)
    result = call(ws, url="https://example.com/big")

    assert result.is_error is False
    assert result.result["truncated"] is True
    assert "已截断" in result.result["text"]
    assert len(result.result["text"]) < 5000


def test_fetch_non_html_returns_raw_text(env):
    ws = env(make_handler("hello plain", content_type="text/plain"))
    result = call(ws, url="https://example.com/robots.txt")

    assert result.is_error is False
    assert result.result["text"] == "hello plain"
    assert result.result["links"] == []


def test_fetch_follows_redirect(env):
    def handler(request):
        if "old" in str(request.url):
            return httpx.Response(302, headers={"location": "https://example.com/new"})
        return httpx.Response(200, content=b"<html><body>ok</body></html>",
                              headers={"content-type": "text/html"})

    ws = env(handler)
    result = call(ws, url="https://example.com/old")

    assert result.result["url"] == "https://example.com/new"


# ---------------------------------------------------------------------------
# 语义：>=400 是结果不是错误
# ---------------------------------------------------------------------------

def test_fetch_404_is_normal_result_with_status(env):
    ws = env(make_handler("<html><body>Not Found</body></html>", status=404))
    result = call(ws, url="https://example.com/missing")

    assert result.is_error is False          # 状态码是事实
    assert result.result["status"] == 404


# ---------------------------------------------------------------------------
# 业务失败
# ---------------------------------------------------------------------------

def test_fetch_bad_url_rejected(env):
    ws = env(make_handler())
    result = call(ws, url="ftp://example.com/x")

    assert result.is_error is True
    assert "http" in str(result.result)


def test_fetch_missing_url_rejected(env):
    ws = env(make_handler())
    result = call(ws)

    assert result.is_error is True


def test_fetch_network_error_is_error(env):
    def handler(request):
        raise httpx.ConnectError("boom")

    ws = env(handler)
    result = call(ws, url="https://example.com/down")

    assert result.is_error is True
    assert "抓取失败" in str(result.result)


def test_dispose_removes_tool(env):
    ws = env(make_handler())
    ws.dispose()
    result = call(ws, url="https://example.com/x")
    assert result.is_error is True
    assert "unknown tool" in str(result.result)