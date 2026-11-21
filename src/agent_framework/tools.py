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
class ToolRegistry:
    def __init__(self, ctx) -> None:
        self._ctx: Context = ctx
        self._tools: dict[str, tuple[ToolSpec, Callable]] = {}

    def register(self, spec,fn) -> None:
        if spec.name in self._tools:
            raise ValueError(f"tool with name '{spec.name}' already registered")

        self._tools[spec.name] = (spec, fn)


        remove = False
        def disposer():
            nonlocal remove
            if not remove:
                self._tools.pop(spec.name, None)
                remove = True
        self._ctx.effect(disposer)
        return disposer

    def schema(self) -> list[dict]:
        return [
            {"type": "function", "function": {"name": s.name, "description": s.description, "parameters": s.parameters}}
            for s, _ in self._tools.values()]

    def entries(self) -> list[tuple[ToolSpec, Callable]]:
        """返回 (spec, fn) 列表（供子代理复制工具集等场景使用，只读语义）。"""
        return list(self._tools.values())

    async def execute_tool(self, name: str,call_id, args) -> ToolResult:
        entry = self._tools.get(name)
        if entry is None:
            return ToolResult(call_id=call_id, name=name, result=f"unknown tool: {name}", is_error=True)
        _, fn = entry
        try:
            value = await fn(args)
        except Exception as e:
            return ToolResult(call_id=call_id, name=name, result=f"{type(e).__name__}: {e}", is_error=True)
        return ToolResult(call_id=call_id, name=name, result=value)



