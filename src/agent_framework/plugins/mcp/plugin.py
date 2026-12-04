"""MCP（Model Context Protocol）stdio 客户端插件（多 server 可管理版）。

协议要点（stdio 传输）：
- 每条 JSON-RPC 消息一行 JSON（\\n 分隔），stdout 收、stdin 发，stderr 是日志。
- 握手：initialize → 服务端回 protocolVersion/capabilities → notifications/initialized。
- 工具：tools/list 拿工具清单（name/description/inputSchema）；
        tools/call 调用，结果在 result.content（text 项拼接），isError 标记失败。

    可管理（一个插件管 N 个 server）：
- 声明走**配置文件**（``--mcp-config mcp_servers.json``，契约见 load_mcp_config），
  每个 server 一个条目，``enabled`` 开关单独控制；
- **失败隔离**：单个 server 启动失败只记入 status（其余 server 照常），
  不炸整个插件/App——坏 server 可 ``/mcp on <name>`` 重试；
- **运行时启停**：``await plugin.start(name)`` / ``await plugin.stop(name)``，
  启动即注册工具、停止即撤销（disposer 语义，拔卡即回滚）；
- ``status()`` 供 REPL（``/mcp``）与排障自省：运行中/失败/禁用 + 工具数。

插件形态：
- ``McpTools("mcp_servers.json")``（推荐：配置文件）
- ``McpTools({"servers": {...}})`` / ``McpTools({"mcpServers": {...}})``（内联 dict）
- ``McpTools([McpServerConfig(...)])``
- ``await host.amount(plugin)`` 装载（需要启动子进程，是异步插件）
- 远端工具在本地的名字：``mcp__<server>__<tool>``（D2，对齐 Claude Code）。
  ``mcp__`` 前缀保证与本地工具名不可能冲突；**server 可自命名任何工具**，
  守卫规则应使用精确名（如 ``mcp__fs__read_file``），慎用通配——
  ``mcp__x__get_*`` 类规则可能意外放行同名前缀的任意工具。
- MCP 工具返回 isError 时抛 ``McpToolError``，由 ToolRegistry 转成
  is_error 结果回灌给模型（与本地工具失败语义一致）。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent_framework.log import logger
from agent_framework.tools import ToolSpec

_INITIALIZE_VERSION = "2024-11-05"

# stdio 管道单行上限：asyncio 默认 64KB，大工具目录（tools/list 一条 JSON 一行）
# 会直接超限炸掉读循环，这里放宽到 16MB（仍能防护恶意/异常输出）。
_STREAM_LIMIT = 16 * 1024 * 1024


class McpError(Exception):
    """MCP 协议层失败（连接、超时、协议错误）。"""


class McpToolError(Exception):
    """MCP 工具业务失败（isError=true），会转成 is_error 结果。"""


class McpConfigError(Exception):
    """MCP 配置文件的业务失败：缺文件/坏格式/坏条目（fail loud 层）。"""


@dataclass
class McpServerConfig:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    enabled: bool = True
    timeout: float | None = None  # 单请求超时秒数（缺省用插件默认 60s）

    @classmethod
    def from_dict(cls, name: str, raw: dict) -> "McpServerConfig":
        command = raw.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError(f"MCP server {name!r} 缺少必填字段 command")
        timeout: float | None = None
        if raw.get("timeout") is not None:
            try:
                timeout = float(raw["timeout"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"MCP server {name!r} 的 timeout 必须是数字（秒）") from exc
            if timeout <= 0:
                raise ValueError(f"MCP server {name!r} 的 timeout 必须大于 0")
        return cls(
            name=name,
            command=command,
            args=list(raw.get("args") or []),
            env=dict(raw.get("env") or {}) or None,
            cwd=raw.get("cwd"),
            enabled=bool(raw.get("enabled", True)),
            timeout=timeout,
        )


# ---------------------------------------------------------------------------
# 配置文件（mcp_servers.json）——对齐 db_sources.json 惯例
# ---------------------------------------------------------------------------

def load_mcp_config(path: str | Path) -> list[McpServerConfig]:
    """读 MCP 配置文件；不存在/坏格式/坏条目 fail loud（fail closed：不静默空配置）。

    契约::

        {
          "servers": {
            "memory":   { "enabled": true,  "command": "npx",
                          "args": ["-y", "@modelcontextprotocol/server-memory"] },
            "puppeteer": { "enabled": false, "command": "npx", "args": ["..."] }
          }
        }

    - 顶层必须含非空 ``servers`` 对象，每项一个 server；
    - 条目字段：``command``（必填）、``args``/``env``/``cwd``（可选）、
      ``enabled``（可选，默认 true）；
    - 凭证建议放环境变量、启动前注入（``env`` 值会在子进程环境里展开时
      由调用方保证；本文件可提交版本库）。
    """
    file = Path(path)
    if not file.is_file():
        raise McpConfigError(f"MCP 配置文件不存在: {file}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise McpConfigError(f"MCP 配置文件无法解析: {file} ({exc})") from exc
    raw = data.get("servers") if isinstance(data, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise McpConfigError(
            f"MCP 配置文件必须含非空 servers 对象（每项一个 server）: {file}"
        )
    configs: list[McpServerConfig] = []
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise McpConfigError(f"MCP server {name!r} 的配置必须是 JSON 对象")
        try:
            configs.append(McpServerConfig.from_dict(name, entry))
        except ValueError as exc:
            raise McpConfigError(f"{file}: {exc}") from exc
    return configs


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

    @property
    def is_alive(self) -> bool:
        """子进程是否仍在运行（排障自省用）。"""
        return self._proc is not None and self._proc.returncode is None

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
            limit=_STREAM_LIMIT,  # 见 _STREAM_LIMIT 注释：大工具目录单行可超默认 64KB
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
            try:
                line = await proc.stdout.readline()
            except ValueError as exc:
                # 单行超限：立刻 fail 所有 pending（不让请求静默挂到超时）
                self._fail_pending(
                    McpError(f"MCP 服务端 {self.config.name!r} 输出单行超过上限: {exc}")
                )
                return
            except Exception as exc:  # 读管道异常：同样立刻失败，可排障
                self._fail_pending(
                    McpError(f"MCP 服务端 {self.config.name!r} stdout 读失败: {exc}")
                )
                return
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
        self._fail_pending(error)

    def _fail_pending(self, error: Exception) -> None:
        """让所有未完成请求立即失败（读循环退出/异常时调用，避免静默挂到超时）。"""
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    async def _drain_stderr(self) -> None:
        """块式排空 stderr（不用 readline）。

        两条教训（rea-agents 排障实证）：
        - 进度条/下载器用 \r 刷新且可能长时间无 \n，readline 会卡住不消费，
          Windows 管道缓冲塞满后子进程写 stderr 阻塞 → 整个进程死锁；
        - 改按块读取并按 \r\n / \n / \r 任一切分，永不因缺换行而卡住。
        """
        proc = self._proc
        assert proc is not None and proc.stderr is not None
        pending = ""
        while True:
            chunk = await proc.stderr.read(4096)
            if not chunk:
                break
            pending += chunk.decode("utf-8", "replace")
            lines = re.split(r"\r\n|\n|\r", pending)
            pending = lines.pop()  # 末尾可能是半行，留到下一块
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                self._stderr_tail.append(line)
                logger.debug("[mcp:{}] {}", self.config.name, line)
        if pending.strip():
            self._stderr_tail.append(pending.strip())


class McpTools:
    """MCP 插件：管理 N 个 server 的生命周期，把工具映射进本地 registry。

    职责分层：
    - **配置解析** fail loud（坏文件/坏条目在构造时抛 McpConfigError）；
    - **进程启动** 失败隔离（单个 server 起不来只记 status，不影响其他）；
    - **运行时启停**（start/stop）：启动即注册工具、停止即撤销，可反复热切换；
    - **卸载**（setup 返回的 disposer）：撤销所有注册并关闭所有运行中进程。
    """

    name = "mcp"
    version = "0.2.0"

    def __init__(
        self,
        servers: str | Path | dict | list[McpServerConfig],
        *,
        request_timeout: float = 60.0,
    ) -> None:
        """servers 三种形态：配置文件路径 / 内联 dict / McpServerConfig 列表。"""
        self.config_path: Path | None = None
        if isinstance(servers, (str, Path)):
            configs = load_mcp_config(servers)  # 坏配置 fail loud
            self.config_path = Path(servers)
        elif isinstance(servers, dict):
            raw_servers = servers.get("servers") or servers.get("mcpServers") or servers
            if not raw_servers:
                raise ValueError("McpTools 至少需要一个 server 配置")
            configs = [
                McpServerConfig.from_dict(name, raw) for name, raw in raw_servers.items()
            ]
            self.config_path = None
        else:
            configs = list(servers)
            self.config_path = None
        if not configs:
            raise ValueError("McpTools 至少需要一个 server 配置")

        self._configs: dict[str, McpServerConfig] = {c.name: c for c in configs}
        if len(self._configs) != len(configs):
            raise ValueError("MCP server 配置重名（配置文件里 servers 键必须唯一）")
        self._request_timeout = request_timeout
        self._registry = None
        self._running: dict[str, McpServer] = {}
        self._disposers: dict[str, list[Callable[[], None]]] = {}
        self._failures: dict[str, str] = {}

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    async def setup(self, ctx) -> Callable[[], object]:
        """异步装载：启动所有 enabled server（失败隔离），返回异步 disposer。"""
        self._registry = ctx.get_service("tools")

        for config in self._configs.values():
            if not config.enabled:
                continue
            message = await self.start(config.name)
            if config.name not in self._running:
                logger.warning("[mcp] 装载警告: {}", message)

        closed = False

        async def _cleanup_once() -> None:
            for name in list(self._running):
                for disposer in reversed(self._disposers.pop(name, [])):
                    disposer()  # 先撤工具注册
                await self._running.pop(name).close()  # 再关进程
            self._registry = None

        def dispose() -> object:
            """幂等 disposer：首次调用返回清理协程（宿主 await）；后续同步重放调用返回 None。

            为什么不是 async def：Context.unload_all 会对已注册 effect 同步重放调用，
            若 disposer 本身是协程函数，二次调用会产生"never awaited"的孤儿协程。
            """
            nonlocal closed
            if closed:
                return None
            closed = True
            return _cleanup_once()

        return dispose

    # ------------------------------------------------------------------
    # 运行时管理（REPL /mcp 调用面）
    # ------------------------------------------------------------------

    async def start(self, name: str) -> str:
        """启动单个 server 并注册其工具；失败返回错误信息（不抛，便于 /mcp on 重试）。"""
        config = self._configs.get(name)
        if config is None:
            return f"未知 MCP server: {name!r}（可用: {', '.join(self._configs)}）"
        if name in self._running and self._running[name].is_alive:
            return f"[{name}] 已在运行（工具 {len(self._running[name].tools)} 个）"
        if self._registry is None:
            return f"[{name}] 插件尚未 setup，无法启动"

        if name in self._running:  # 进程已死但残留：先清场
            await self._teardown(name)

        server = McpServer(
            config, request_timeout=config.timeout or self._request_timeout
        )
        try:
            await server.start()
        except Exception as exc:
            await server.close()
            self._failures[name] = f"{type(exc).__name__}: {exc}"
            return f"[{name}] 启动失败: {self._failures[name]}"

        disposers: list[Callable[[], None]] = []
        try:
            for tool in server.tools:
                # D2：mcp__<server>__<tool>，前缀保证与本地工具名不冲突
                local_name = f"mcp__{config.name}__{tool['name']}"
                spec = ToolSpec(
                    name=local_name,
                    description=tool.get("description") or f"MCP tool {tool['name']}",
                    parameters=tool.get("inputSchema") or {"type": "object"},
                )
                disposers.append(
                    self._registry.register(spec, self._make_caller(server, tool["name"]))
                )
        except Exception as exc:  # 注册中途失败：回滚本 server
            for disposer in reversed(disposers):
                disposer()
            await server.close()
            self._failures[name] = f"工具注册失败: {type(exc).__name__}: {exc}"
            return f"[{name}] {self._failures[name]}"

        self._running[name] = server
        self._disposers[name] = disposers
        self._failures.pop(name, None)
        return f"[{name}] 已启动，注册工具 {len(disposers)} 个（前缀 mcp__{name}__）"

    async def stop(self, name: str) -> str:
        """停止单个 server 并撤销其工具注册。"""
        if name not in self._running:
            return f"[{name}] 未在运行"
        tool_count = len(self._disposers.get(name, []))
        await self._teardown(name)
        return f"[{name}] 已停止，撤销工具 {tool_count} 个"

    async def _teardown(self, name: str) -> None:
        """撤销注册 + 关闭进程（幂等）。"""
        for disposer in reversed(self._disposers.pop(name, [])):
            disposer()
        server = self._running.pop(name, None)
        if server is not None:
            await server.close()

    def status(self) -> list[dict]:
        """所有 server 的运行状态（供 /mcp 展示与排障）。"""
        rows: list[dict] = []
        for name, config in self._configs.items():
            server = self._running.get(name)
            error = self._failures.get(name)
            if server is not None and not server.is_alive and error is None:
                error = "进程已退出（可用 /mcp on 重启）"
            rows.append(
                {
                    "name": name,
                    "enabled": config.enabled,
                    "running": server is not None and server.is_alive,
                    "tools": len(server.tools) if server else 0,
                    "error": error,
                    "command": " ".join([config.command, *config.args]),
                }
            )
        return rows

    @property
    def failures(self) -> dict[str, str]:
        """启动失败的 server 及原因（CLI 启动警告用）。"""
        return dict(self._failures)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    @staticmethod
    def _make_caller(server: McpServer, remote_name: str) -> Callable[[dict], object]:
        async def call(args: dict) -> str:
            text, is_error = await server.call_tool(remote_name, args)
            if is_error:
                raise McpToolError(text or f"MCP tool {remote_name} failed")
            return text

        return call


def create_plugin(config: dict):
    """清单驱动工厂：config.servers_path = mcp_servers.json 路径。"""
    servers_path = config.get("servers_path")
    if not servers_path:
        raise ValueError("mcp 插件需要 config.servers_path（指向 mcp_servers.json）")
    return McpTools(servers_path)
