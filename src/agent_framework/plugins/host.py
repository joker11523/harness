"""插件宿主：装载/卸载插件，保证"注册即 effect"。

职责：
- mount / amount：调用 setup，校验返回的 disposer，并登记进 ctx.effect
  —— 因此 ``ctx.unload_all()`` 时所有插件会被 LIFO 自动卸载。
- unmount / aunmount：按需卸载单个插件（后装载的先卸载）。
- unmount_all / aunmount_all：全部卸载（LIFO）。
- mounted：当前已装载插件名列表（排障/自省用）。

同步/异步：
- setup 是同步的插件用 ``mount()`` / ``unmount_all()``；
- setup 或 disposer 是异步的插件（如需要启动子进程的 MCP）用
  ``amount()`` / ``aunmount_all()``，宿主会自动 await。
- 用错方法会 fail loud（同步方法遇到 awaitable 直接抛 TypeError）。
"""
from __future__ import annotations

import inspect
from typing import Awaitable, Callable

from agent_framework.context import Context
from agent_framework.plugins.protocol import Plugin

_Disposer = Callable[[], object]  # 返回值可能是 None 或 Awaitable


class PluginHost:
    """插件生命周期管理器。"""

    def __init__(self, ctx: Context) -> None:
        self._ctx = ctx
        self._mounted: list[tuple[str, _Disposer]] = []

    # ------------------------------------------------------------------
    # 装载
    # ------------------------------------------------------------------

    def mount(self, plugin: Plugin) -> _Disposer:
        """装载同步插件，返回其 disposer。"""
        disposer = plugin.setup(self._ctx)
        if inspect.isawaitable(disposer):
            close = getattr(disposer, "close", None)
            if callable(close):
                close()  # 丢弃未使用的 coroutine，避免 "never awaited" 警告
            raise TypeError(
                f"插件 {plugin.name!r} 的 setup 是异步的，请使用 await host.amount(plugin)"
            )
        return self._register(plugin.name, disposer)

    async def amount(self, plugin: Plugin) -> _Disposer:
        """装载（可能异步的）插件，返回其 disposer。"""
        disposer = plugin.setup(self._ctx)
        if inspect.isawaitable(disposer):
            disposer = await disposer
        return self._register(plugin.name, disposer)

    def _register(self, name: str, disposer) -> _Disposer:
        if not callable(disposer):
            raise TypeError(
                f"插件 {name!r} 的 setup 必须返回可调用的 disposer，"
                f"实际返回: {type(disposer).__name__}"
            )
        self._mounted.append((name, disposer))
        self._ctx.effect(disposer)  # ctx.unload_all() 时自动卸载（LIFO）
        return disposer

    # ------------------------------------------------------------------
    # 卸载
    # ------------------------------------------------------------------

    def unmount(self, name: str) -> bool:
        """按名卸载同步插件（同名取最后装载的那个）。返回是否找到。"""
        for index in range(len(self._mounted) - 1, -1, -1):
            mounted_name, disposer = self._mounted[index]
            if mounted_name == name:
                self._run_disposer(name, disposer)
                self._mounted.pop(index)
                return True
        return False

    async def aunmount(self, name: str) -> bool:
        """按名卸载（可能异步的）插件。"""
        for index in range(len(self._mounted) - 1, -1, -1):
            mounted_name, disposer = self._mounted[index]
            if mounted_name == name:
                await self._arun_disposer(disposer)
                self._mounted.pop(index)
                return True
        return False

    def unmount_all(self) -> None:
        """全部卸载（后装载的先卸载）。仅适用于同步插件。"""
        while self._mounted:
            name, disposer = self._mounted.pop()
            self._run_disposer(name, disposer)

    async def aunmount_all(self) -> None:
        """全部卸载（异步安全：await 每个 disposer）。"""
        while self._mounted:
            _, disposer = self._mounted.pop()
            await self._arun_disposer(disposer)

    # ------------------------------------------------------------------
    # 内部：disposer 调用（含 awaitable 防护）
    # ------------------------------------------------------------------

    @staticmethod
    def _run_disposer(name: str, disposer: _Disposer) -> None:
        result = disposer()
        if inspect.isawaitable(result):
            close = getattr(result, "close", None)
            if callable(close):
                close()
            raise TypeError(
                f"插件 {name!r} 的 disposer 是异步的，请使用 await host.aunmount(...)"
            )

    @staticmethod
    async def _arun_disposer(disposer: _Disposer) -> None:
        result = disposer()
        if inspect.isawaitable(result):
            await result

    # ------------------------------------------------------------------
    # 自省
    # ------------------------------------------------------------------

    @property
    def mounted(self) -> list[str]:
        return [name for name, _ in self._mounted]

    def __contains__(self, name: str) -> bool:
        return name in self.mounted