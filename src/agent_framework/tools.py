import asyncio

from pydantic import BaseModel, Field
from typing import Callable, Any
from agent_framework.context import Context

class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict = Field(default_factory=dict)


class ToolResult(BaseModel):
    name: str
    result: Any
    call_id: str | None = None
    is_error: bool = False


# 工具描述进模型请求时的长度上限。远端 MCP 工具（如浏览器类 server）常带
# 数千字的说明，200 个工具的 description 本身就是一大块上下文；截断到
# 此长度，保留前段（通常是"干什么"），裁掉使用示例/大段注意事项。
MAX_DESCRIPTION_CHARS = 500


def _clip_description(text: str, limit: int = MAX_DESCRIPTION_CHARS) -> str:
    """截断工具描述（保留前 limit 字符，加省略标记）。

    上下文预算纪律：description 进每次模型请求的 tools schema，长描述会被
    每一轮重复计价。宁缺勿滥——保留开头"干什么"，牺牲尾部示例/说明。
    """
    if not text or len(text) <= limit:
        return text or ""
    return text[:limit].rstrip() + "…"


class ToolRegistry:
    def __init__(self, ctx, *, default_timeout: float | None = None) -> None:
        self._ctx: Context = ctx
        self._tools: dict[str, tuple[ToolSpec, Callable]] = {}
        self._timeouts: dict[str, float | None] = {}
        self._default_timeout = default_timeout

    def register(self, spec, fn, *, timeout: float | None = None) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool with name '{spec.name}' already registered")

        self._tools[spec.name] = (spec, fn)
        self._timeouts[spec.name] = timeout


        remove = False
        def disposer():
            nonlocal remove
            if not remove:
                self._tools.pop(spec.name, None)
                self._timeouts.pop(spec.name, None)
                remove = True
        self._ctx.effect(disposer)
        return disposer

    def schema(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": _clip_description(s.description),
                    "parameters": s.parameters,
                },
            }
            for s, _ in self._tools.values()
        ]

    def entries(self) -> list[tuple[ToolSpec, Callable]]:
        """返回 (spec, fn) 列表（供子代理复制工具集等场景使用，只读语义）。"""
        return list(self._tools.values())

    def scoped(self, ctx=None, *, exclude: tuple[str, ...] = ()) -> "ToolRegistry":
        """派生一个作用域化的子注册表：复制当前工具（含超时），但状态彼此隔离。

        子表内注册/卸载不反写父表；``exclude`` 可剔除指定工具（如子代理剔掉
        ``subagent`` 防递归）。这是"按 agent 定制工具集"的原语。
        """
        child = ToolRegistry(ctx if ctx is not None else self._ctx, default_timeout=self._default_timeout)
        for name, (spec, fn) in self._tools.items():
            if name in exclude:
                continue
            child.register(spec, fn, timeout=self._timeouts.get(name))
        return child

    async def execute_tool(self, name: str,call_id, args) -> ToolResult:
        entry = self._tools.get(name)
        if entry is None:
            return ToolResult(call_id=call_id, name=name, result=f"unknown tool: {name}", is_error=True)
        _, fn = entry
        timeout = self._timeouts.get(name)
        if timeout is None:
            timeout = self._default_timeout
        try:
            if timeout is not None:
                value = await asyncio.wait_for(fn(args), timeout=timeout)
            else:
                value = await fn(args)
        except asyncio.TimeoutError:
            return ToolResult(
                call_id=call_id,
                name=name,
                result=f"tool '{name}' timed out after {timeout}s",
                is_error=True,
            )
        except Exception as e:
            return ToolResult(call_id=call_id, name=name, result=f"{type(e).__name__}: {e}", is_error=True)
        return ToolResult(call_id=call_id, name=name, result=value)



