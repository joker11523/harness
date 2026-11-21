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
    """插件协议：可被 PluginHost 装载的对象。"""

    name: str
    version: str

    def setup(self, ctx: Context) -> Callable[[], None] | Awaitable[Callable[[], None]]:
        """注册插件能力，返回幂等 disposer（异步插件可返回 awaitable）。"""
        ...