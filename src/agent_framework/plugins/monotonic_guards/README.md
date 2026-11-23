# monotonic_guards 单调守卫插件

## 功能

对齐 dsh 工具流水线里的 *monotonic guards* 语义：

- 策略判定只有两种：**弃权/放行**（返回 `None` 或 `True`）或**拒绝**（返回非空字符串原因，或 `False`）。
- 策略**不能改写调用**，也不能被下游重新放行——一旦某个策略拒绝，直接返回原因字符串终止整条 `tools/pre-execute` 瀑布。
- 策略按**原始调用身份**（`original_tool_name` / `original_args`）评估，防止更早的 handler 改写 `tool_name`/`args` 绕过策略。

## 用法

```python
from agent_framework.plugins.monotonic_guards import MonotonicGuards

guards = MonotonicGuards([
    ("no_rm", lambda call: None if "rm " not in str(call["args"]) else "禁止删除命令"),
    ("no_secret", lambda call: None if "token" not in str(call["args"]).lower() else "疑似密钥外泄"),
])
host.mount(guards)
```

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
