"""Web 抓取工具（插件形式，轻量 httpx 版）。

与 playwright MCP 的分工：
- 本插件 ``web_fetch``：纯 HTTP 抓取 + HTML 转文本，快、零依赖浏览器，
  覆盖静态/SSR 页面（多数场景）。
- 动态页面（JS 渲染、重反爬）由 playwright MCP 的 ``browser_navigate`` 兜底。

行为约定（对齐 dsh web 缝语义）：
- 参数校验失败 / 非 http(s) URL / 网络错误 → 业务失败（抛 ``WebError``，转 is_error 结果）。
- HTTP >=400：响应本身是"结果"——仍返回 normal 结果（含状态码与错误页文本），
  由模型结合状态码自行判断。
- 输出截断：``max_chars`` 上限，超出打标。
"""
from __future__ import annotations

import re
from typing import Callable

import httpx

from agent_framework.tools import ToolSpec

_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
_URL_RE = re.compile(r"\Ahttps?://", re.I)


class WebError(Exception):
    """web_fetch 的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


class WebTools:
    """轻量网页抓取插件。"""

    name = "web_tools"
    version = "0.1.0"

    def __init__(
        self,
        *,
        max_chars: int = 30_000,
        max_links: int = 50,
        timeout: float = 20.0,
        trust_env: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.max_chars = max_chars
        self.max_links = max_links
        self.timeout = timeout
        self.trust_env = trust_env
        self._transport = transport  # 仅供测试注入

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        registry = ctx.get_service("tools")
        return registry.register(self._spec(), self.fetch_page)

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------

    async def fetch_page(self, args: dict) -> dict:
        url = args.get("url")
        if not isinstance(url, str) or not _URL_RE.match(url.strip()):
            raise WebError("url 必须以 http:// 或 https:// 开头")

        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                trust_env=self.trust_env,
                timeout=self.timeout,
                follow_redirects=True,
            ) as client:
                response = await client.get(url.strip(), headers={"User-Agent": _USER_AGENT})
        except httpx.HTTPError as exc:
            raise WebError(f"抓取失败: {type(exc).__name__}: {exc}") from exc

        final_url = str(response.url)
        content_type = response.headers.get("content-type", "")
        if "html" not in content_type.lower():
            body = response.text
            title, links = "", []
        else:
            title, body, links = self._html_to_text(response.text, str(response.url))

        truncated = len(body) > self.max_chars
        if truncated:
            body = body[: self.max_chars] + f"\n…[文本已截断，完整长度 {len(body)} 字符]"

        return {
            "url": final_url,
            "status": response.status_code,
            "content_type": content_type,
            "title": title,
            "text": body,
            "links": links[: self.max_links],
            "truncated": truncated,
        }

    # ------------------------------------------------------------------
    # HTML 解析
    # ------------------------------------------------------------------

    def _html_to_text(self, html: str, base_url: str) -> tuple[str, str, list[str]]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""

        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()

        body_node = soup.body or soup
        text = body_node.get_text("\n", strip=True)

        links: list[str] = []
        seen: set[str] = set()
        for anchor in body_node.find_all("a", href=True):
            try:
                absolute = str(httpx.URL(base_url).join(anchor["href"]))
            except Exception:
                continue
            if absolute not in seen:
                seen.add(absolute)
                links.append(absolute)

        return title, text, links

    # ------------------------------------------------------------------
    # 工具声明
    # ------------------------------------------------------------------

    @staticmethod
    def _spec() -> ToolSpec:
        return ToolSpec(
            name="web_fetch",
            description=(
                "抓取网页并返回标题、正文文本和页面链接（纯 HTTP，适合静态页面）。"
                "JS 动态渲染的页面请改用浏览器的 browser_navigate。"
                "返回含 HTTP 状态码：>=400 时请结合状态码判断。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的 http(s) URL"},
                },
                "required": ["url"],
            },
        )