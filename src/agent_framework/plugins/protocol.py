"""统一插件协议（"一切皆插件"的最小可执行形态）。

一个插件只需要：
- ``name`` / ``version`` 类属性
- ``setup(ctx) -> disposer``：把能力注册到 context，返回整组撤销函数

结构性类型（Protocol）：不要求继承，**长得像就算数**。
这样测试替身、第三方插件、内置插件走的是同一套检查。

现有插件（FsTools / ShellTools / ToolGuards）都已满足本协议。
"""
from typing import Awaitable, Callable, Protocol, runtime_checkable

from agent_framework.context import Context


@runtime_checkable
class Plugin(Protocol):
    """插件协议：可被 PluginHost 装载的对象。

    同步/异步与 disposer 幂等约定：
    - setup 是同步的 → ``mount()``；setup 需要 await（如 MCP 起停子进程）
      → ``async def setup`` + ``await host.amount(...)``；
    - **异步 disposer 用"同步壳 + 首调返回协程"**（见 mcp 插件 setup）：
      ``Context.unload_all()`` 会对已注册 effect **同步重放**调用，若
      disposer 本身是协程函数，二次调用会产生 "never awaited" 孤儿协程。
      壳函数首次调用返回清理协程（由宿主 await），重放调用直接返回 None。
    """

    name: str
    version: str

    def setup(self, ctx: Context) -> Callable[[], None] | Awaitable[Callable[[], None]]:
        """注册插件能力，返回幂等 disposer（异步插件可返回 awaitable）。"""
        ...