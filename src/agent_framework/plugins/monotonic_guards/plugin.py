"""单调守卫插件（只增不减的策略层）。

对齐 dsh 工具流水线里的 *monotonic guards* 语义：

- 策略判决只有两种：**弃权/放行**（返回 ``None`` 或 ``True``）或**拒绝**
  （返回非空字符串原因，或 ``False``）；
- 策略**不能改写调用**，也不能被下游重新放行——一旦某个策略拒绝，直接返回
  原因字符串终止整条 ``tools/pre-execute`` 瀑布；
- 策略按**原始调用身份**（``original_tool_name`` / ``original_args``）评估，
  防止更早的 handler 改写 ``tool_name``/``args`` 来绕过策略。

用法：
    guards = MonotonicGuards([
        ("no_rm", lambda call: None if "rm " not in str(call["args"]) else "禁止删除命令"),
        ("no_secret", lambda call: None if "token" not in str(call["args"]).lower() else "疑似密钥外泄"),
    ])
    host.mount(guards)
"""
from __future__ import annotations

import inspect
from typing import Callable, Sequence

Policy = Callable[[dict], object]


class MonotonicGuards:
    """单调（只拒绝/弃权）守卫插件。"""

    name = "monotonic_guards"
    version = "0.1.0"

    def __init__(self, policies: Sequence[tuple[str, Policy]]) -> None:
        self._policies = list(policies)

    def setup(self, ctx) -> Callable[[], None]:
        return ctx.on("tools/pre-execute", self._pre_execute)

    async def _pre_execute(self, payload: dict, next_fn):
        # 身份保护：只信原始调用，不信可被上游改写的 tool_name/args。
        tool_name = payload.get("original_tool_name", payload.get("tool_name"))
        args = payload.get("original_args", payload.get("args") or {})
        view = {"tool_name": tool_name, "args": args, "call_id": payload.get("call_id")}

        for policy_name, policy in self._policies:
            verdict = policy(view)
            if inspect.isawaitable(verdict):
                verdict = await verdict

            if verdict is True or verdict is None:
                continue  # 放行 / 弃权

            reason = (
                verdict
                if isinstance(verdict, str) and verdict
                else f"monotonic guard '{policy_name}' 拒绝工具 '{tool_name}'"
            )
            return reason  # 拒绝即终止瀑布，下游无法再放行

        return await next_fn(payload)


def create_plugin(config: dict):
    """清单驱动工厂：config.policies = [[工具名, 动作], ...]（动作: allow/deny/ask）。"""
    from agent_framework.guards import PRE_EXECUTE, POST_EXECUTE  # noqa: F401

    pairs = []
    for item in config.get("policies") or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            pairs.append((str(item[0]), str(item[1])))
    return MonotonicGuards(tuple(pairs))
