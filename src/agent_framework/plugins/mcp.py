"""MCP（Model Context Protocol）stdio 客户端插件。

协议要点（stdio 传输）：
- 每条 JSON-RPC 消息一行 JSON（\\n 分隔），stdout 收、stdin 发，stderr 是日志。
- 握手：initialize → 服务端回 protocolVersion/capabilities → notifications/initialized。
- 工具：tools/list 拿工具清单（name/description/inputSchema）；
        tools/call 调用，结果在 result.content（text 项拼接），isError 标记失败。

插件形态：
- ``McpTools({"mcpServers": {...}})`` 或 ``McpTools([McpServerConfig(...)])``
- ``await host.amount(plugin)`` 装载（需要启动子进程，是异步插件）
- 远端工具在本地的名字：``<server>__<tool>``，避免多服务重名。
- MCP 工具返回 isError 时抛 ``McpToolError``，由 ToolRegistry 转成
  is_error 结果回灌给模型（与本地工具失败语义一致）。
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from agent_framework.log import logger
from agent_framework.tools import ToolSpec

_INITIALIZE_VERSION = "2024-11-05"


class McpError(Exception):
    """MCP 协议层失败（连接、超时、协议错误）。"""


class McpToolError(Exception):
    """MCP 工具业务失败（isError=true），会转成 is_error 结果。"""


@dataclass
class McpServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None

    @classmethod
    def from_dict(cls, name: str, raw: dict) -> "McpServerConfig":
        return cls(
            name=name,
            command=raw["command"],
            args=list(raw.get("args") or []),
            env=dict(raw.get("env") or {}) or None,
            cwd=raw.get("cwd"),
        )


class McpServer:
    """一个 MCP server 子进程 + JSON-RPC 会话。"""

    def __init__(self, config: McpServerConfig, *, request_timeout: float = 60.0) -> None:
        self.config = config
        self.request_timeout = request_timeout
        self.tools: list[dict] = []
        self.protocol_version: str | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._stderr_tail: deque[str] = deque(maxlen=20)

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def start(self) -> list[dict]:
        """启动子进程、完成握手、拉取工具清单。"""
        # 命令解析规则（两条经验教训）：
        # 1. .exe 直接用配置里的命令名（bun 1.4.x 的 bunx shim 按全路径启动会报
        #    "Script not found"，按 PATH 名启动正常）。
        # 2. Windows 的 .cmd/.bat/.ps1 无法被 create_subprocess_exec 直接执行：
        #    解析到实际文件后改用 cmd /c 或 powershell -File 包装。
        argv = self._build_argv()
        env = dict(os.environ)
        if self.config.env:
            env.update(self.config.env)

        self._proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=self.config.cwd,
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        self._stderr_task = asyncio.create_task(self._drain_stderr())

        init_result = await self._request(
            "initialize",
            {
                "protocolVersion": _INITIALIZE_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "agent-framework", "version": "0.1.0"},
            },
        )
        self.protocol_version = init_result.get("protocolVersion")
        await self._notify("notifications/initialized", {})

        listing = await self._request("tools/list", {})
        self.tools = list(listing.get("tools") or [])
        logger.info(
            "[mcp] {} 就绪 protocol={} tools={}",
            self.config.name,
            self.protocol_version,
            len(self.tools),
        )
        return self.tools

    async def close(self) -> None:
        proc = self._proc
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=5)
            except (ProcessLookupError, asyncio.TimeoutError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

        # 先停读任务（等它们真正结束），再关管道，避免 Windows Proactor 的
        # "unclosed transport" 警告
        tasks = [t for t in (self._reader_task, self._stderr_task) if t is not None and not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if proc is not None and proc.stdin is not None and not proc.stdin.is_closing():
            proc.stdin.close()
            try:
                await proc.stdin.wait_closed()
            except (AttributeError, ConnectionError):
                pass

        # Windows Proactor：显式关闭子进程传输层，避免事件循环结束后
        # 管道回调触发 "Event loop is closed" / "I/O operation on closed pipe"
        transport = getattr(proc, "_transport", None) if proc is not None else None
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass

        self._proc = None

    # ------------------------------------------------------------------
    # 调用
    # ------------------------------------------------------------------

    def _build_argv(self) -> list[str]:
        """按命令形态构造可被 exec 的 argv（处理 Windows .cmd/.bat/.ps1 shim）。"""
        command = self.config.command
        if command.lower().endswith((".cmd", ".bat", ".ps1")):
            resolved = command  # 显式给了脚本路径
        else:
            resolved = shutil.which(command) or command  # .exe 走 PATH 名，见 start 注释
        lowered = resolved.lower()
        if lowered.endswith(".cmd") or lowered.endswith(".bat"):
            return ["cmd", "/c", resolved, *self.config.args]
        if lowered.endswith(".ps1"):
            return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", resolved, *self.config.args]
        return [command, *self.config.args]

    async def call_tool(self, name: str, arguments: dict) -> tuple[str, bool]:
        """调用远端工具，返回 (文本内容, 是否业务失败)。"""
        result = await self._request("tools/call", {"name": name, "arguments": arguments or {}})
        is_error = bool(result.get("isError"))
        parts: list[str] = []
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts), is_error

    # ------------------------------------------------------------------
    # JSON-RPC
    # ------------------------------------------------------------------

    async def _request(self, method: str, params: dict) -> dict:
        request_id = self._next_id
        self._next_id += 1
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        try:
            response = await asyncio.wait_for(future, timeout=self.request_timeout)
        except asyncio.TimeoutError:
            self._pending.pop(request_id, None)
            raise McpError(f"MCP 请求超时: {method}（{self.request_timeout}s）") from None
        if "error" in response:
            error = response["error"] or {}
            raise McpError(
                f"MCP 错误 {error.get('code')}: {error.get('message')}（method={method}）"
            )
        return response.get("result") or {}

    async def _notify(self, method: str, params: dict) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _send(self, message: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise McpError("MCP 进程未启动")
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        proc.stdin.write(data)
        await proc.stdin.drain()

    async def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            text = line.strip()
            if not text:
                continue
            try:
                message = json.loads(text.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                logger.warning("[mcp] 无法解析服务端输出: {!r}", text[:200])
                continue
            if "id" in message and message["id"] in self._pending:
                future = self._pending.pop(message["id"])
                if not future.done():
                    future.set_result(message)
            elif "method" in message:
                logger.debug("[mcp] notification {}: {}", message.get("method"), message.get("params"))

        error = McpError(
            f"MCP 服务端 {self.config.name!r} 已退出"
            + (f"（最近输出: {' | '.join(self._stderr_tail)}）" if self._stderr_tail else "")
        )
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    async def _drain_stderr(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stderr is not None
        while True:
            line = await proc.stderr.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip()
            self._stderr_tail.append(text)
            logger.debug("[mcp:{}] {}", self.config.name, text)


class McpTools:
    """MCP 插件：把所有已配置 server 的工具映射进本地 registry。"""

    name = "mcp"
    version = "0.1.0"

    def __init__(
        self,
        servers: dict | list[McpServerConfig],
        *,
        request_timeout: float = 60.0,
    ) -> None:
        if isinstance(servers, dict):
            raw_servers = servers.get("mcpServers", servers)
            configs = [
                McpServerConfig.from_dict(name, raw) for name, raw in raw_servers.items()
            ]
        else:
            configs = list(servers)
        if not configs:
            raise ValueError("McpTools 至少需要一个 server 配置")
        self._configs = configs
        self._request_timeout = request_timeout

    async def setup(self, ctx) -> Callable[[], Any]:
        """异步装载：启动所有 server、注册工具，返回异步 disposer。"""
        registry = ctx.get_service("tools")
        servers: list[McpServer] = []
        disposers: list[Callable[[], None]] = []

        try:
            for config in self._configs:
                server = McpServer(config, request_timeout=self._request_timeout)
                tools = await server.start()
                servers.append(server)
                for tool in tools:
                    local_name = f"{config.name}__{tool['name']}"
                    spec = ToolSpec(
                        name=local_name,
                        description=tool.get("description") or f"MCP tool {tool['name']}",
                        parameters=tool.get("inputSchema") or {"type": "object"},
                    )
                    disposers.append(
                        registry.register(spec, self._make_caller(server, tool["name"]))
                    )
        except Exception:
            for server in servers:  # 启动中途失败：清掉已启动的
                await server.close()
            raise

        closed = False

        async def dispose() -> None:
            nonlocal closed
            if closed:
                return
            closed = True
            for disposer in reversed(disposers):  # 先撤工具注册
                disposer()
            for server in servers:  # 再关进程
                await server.close()

        return dispose

    @staticmethod
    def _make_caller(server: McpServer, remote_name: str) -> Callable[[dict], Any]:
        async def call(args: dict) -> str:
            text, is_error = await server.call_tool(remote_name, args)
            if is_error:
                raise McpToolError(text or f"MCP tool {remote_name} failed")
            return text

        return call