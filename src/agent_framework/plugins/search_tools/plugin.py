"""web_search 插件：基于 playwright 浏览器的搜索引擎（方案 A）。

不自己发明爬虫：``web_search`` = 驱动无头浏览器导航到搜索引擎
+ ``browser_evaluate`` 在页面上下文里取结构化结果 + Python 侧解析。
默认引擎 cn.bing.com（无验证码、结构稳定；百度无头模式常拿不到结果）。

浏览器来源两种模式：
1. 共享注入：``BrowserSearchTools(server=mcp_server)`` —— 复用外部 playwright
   MCP server（如同时装载了 playwright MCP 工具时），不重复起浏览器；
   卸载时只撤自己的工具注册，不关别人的浏览器。
2. 自建：``BrowserSearchTools()`` 或传 mcp config —— setup 时自己启动一个
   headless playwright server，卸载时关闭。

server 依赖协议（鸭子类型）：``async call_tool(name, args) -> (text, is_error)``
（``McpServer`` 满足该协议）。
"""
from __future__ import annotations

import json
from typing import Any, Callable
from urllib.parse import quote_plus

from agent_framework.log import logger
from agent_framework.plugins.mcp import McpServer, McpServerConfig
from agent_framework.tools import ToolSpec

_DEFAULT_PLAYWRIGHT_ARGS = [
    "--yes", "@playwright/mcp@0.0.75", "--headless",
    "--output-mode", "file",
]

# 在页面上下文执行：按引擎选择器取结果，输出 JSON 字符串
_EXTRACT_JS = """(() => {
  const pick = el => el ? (el.textContent || '').trim() : '';
  const sels = ['li.b_algo', '#content_left .result', '#results .result'];
  for (const sel of sels) {
    const nodes = [...document.querySelectorAll(sel)];
    if (!nodes.length) continue;
    const items = nodes.slice(0, 12).map(li => {
      const a = li.querySelector('h2 a, h3 a, .t a, [class*=title] a');
      const p = li.querySelector('.b_caption p, p, [class*=snippet], [class*=abstract]');
      return {title: a ? pick(a) : '', url: a ? a.href : '', snippet: (p ? pick(p) : '').slice(0, 150)};
    });
    const body = document.body ? (document.body.textContent || '') : '';
    const blocked = body.includes('安全验证') || body.toLowerCase().includes('captcha') || body.toLowerCase().includes('unusual traffic');
    return JSON.stringify({engine_sel: sel, blocked, items});
  }
  return JSON.stringify({engine_sel: 'none', blocked: false, items: []});
})()"""

_SEARCH_URLS = {
    "bing": "https://cn.bing.com/search?q={q}",
    "baidu": "https://www.baidu.com/s?wd={q}",
}


class SearchError(Exception):
    """web_search 的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


class BrowserSearchTools:
    """浏览器搜索引擎插件（web_search）。"""

    name = "search_tools"
    version = "0.1.0"

    def __init__(
        self,
        server: Any | None = None,
        *,
        output_dir: str | None = None,
        engine: str = "bing",
        max_results: int = 8,
        request_timeout: float = 120.0,
    ) -> None:
        if engine not in _SEARCH_URLS:
            raise ValueError(f"不支持的引擎: {engine!r}（可选: {', '.join(_SEARCH_URLS)}）")
        self._shared_server = server
        self._own_server: McpServer | None = None
        self._output_dir = output_dir
        self._engine = engine
        self._max_results = max_results
        self._request_timeout = request_timeout

    # ------------------------------------------------------------------
    # 插件入口（异步：可能要启动浏览器）
    # ------------------------------------------------------------------

    async def setup(self, ctx) -> Callable[[], Any]:
        registry = ctx.get_service("tools")
        disposers: list[Callable[[], None]] = []

        owns = False
        server = self._shared_server
        if server is None:
            args = list(_DEFAULT_PLAYWRIGHT_ARGS)
            if self._output_dir:
                args += ["--output-dir", self._output_dir]
            server = McpServer(
                McpServerConfig(
                    name="playwright-search", command="npx", args=args
                ),
                request_timeout=self._request_timeout,
            )
            await server.start()   # 失败直接抛（fail loud：没浏览器就没有搜索）
            owns = True
        self._own_server = server if owns else None

        disposers.append(registry.register(self._spec(), self.search))

        closed = False

        async def _cleanup_once() -> None:
            for disposer in reversed(disposers):
                disposer()
            if owns and server is not None:   # 只关自己起的浏览器
                await server.close()

        def dispose() -> Any:
            """幂等 disposer：首次调用返回清理协程（宿主 await）；后续调用返回 None。

            与 McpTools 同款：Context.unload_all 会同步重放 effect，若 disposer
            本身是 async 函数，二次调用会产出 never-awaited 的孤儿协程。
            """
            nonlocal closed
            if closed:
                return None
            closed = True
            return _cleanup_once()

        return dispose

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    async def search(self, args: dict) -> dict:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise SearchError("缺少参数 query")
        engine = args.get("engine") or self._engine
        if engine not in _SEARCH_URLS:
            raise SearchError(f"不支持的引擎: {engine}")

        server = self._shared_server or self._own_server
        if server is None:
            raise SearchError("浏览器未启动（插件未被正确装载）")

        url = _SEARCH_URLS[engine].format(q=quote_plus(query))
        nav_text, nav_err = await server.call_tool("browser_navigate", {"url": url})
        if nav_err:
            raise SearchError(f"导航失败: {nav_text[:200]}")

        eval_text, eval_err = await server.call_tool(
            "browser_evaluate", {"function": _EXTRACT_JS}
        )
        if eval_err:
            raise SearchError(f"页面取数失败: {eval_text[:200]}")

        payload = self._parse_evaluate(eval_text)
        if payload.get("blocked"):
            logger.warning("[search] 引擎 {} 触发反爬验证", engine)
            raise SearchError(
                f"搜索引擎 {engine} 返回了安全验证页，请稍后重试或换引擎"
            )
        items = payload.get("items") or []
        results = [it for it in items if it.get("url")][: self._max_results]
        return {
            "query": query,
            "engine": engine,
            "count": len(results),
            "results": results,
        }

    # ------------------------------------------------------------------
    # 解析
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_evaluate(text: str) -> dict:
        """解析 playwright evaluate 的返回：### Result\\n\\"<escaped json>\\"\\n### ..."""
        try:
            after = text.split("### Result", 1)[1]
            first_line = after.strip().splitlines()[0]
            inner = json.loads(first_line)     # 解掉外层转义 -> '{"engine_sel":...}'
            return json.loads(inner) if isinstance(inner, str) else inner
        except (IndexError, json.JSONDecodeError, TypeError) as exc:
            raise SearchError(f"无法解析浏览器返回: {text[:200]!r}") from exc

    # ------------------------------------------------------------------
    # 工具声明
    # ------------------------------------------------------------------

    def _spec(self) -> ToolSpec:
        return ToolSpec(
            name="web_search",
            description=(
                "联网搜索（驱动真实浏览器，默认必应）。返回标题/链接/摘要列表。"
                "拿到链接后如需正文，用 web_fetch（静态页）或 browser_navigate（动态页）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "engine": {
                        "type": "string",
                        "enum": ["bing", "baidu"],
                        "description": "搜索引擎，默认 bing",
                    },
                },
                "required": ["query"],
            },
        )