# repeat_tool_reminder 重复调用提醒插件

## 功能

防死循环守卫（对齐 dsh `guard/repeat-tool-reminder` 思路，按本项目注入通道实现）：

- 按 `(工具名, 规范化参数)` 统计"连续相同调用"次数；
- 命中阈值（默认 3 / 5 / 8）时，向下一次请求注入"系统提醒"；
- 注入走 `tools/post-execute` 的 `additionalContexts`，由 agent_loop 在工具结果**之后**落成 `user/message(source=...)`，不打断 `assistant(tool_calls) → tool(result)` 的相邻配对；
- 用户插话（`turn/started`）重置链条——跨用户发言的重复不算死循环；
- `include` / `exclude` 支持 `*` 通配符。

这是一个"观察并提醒、绝不否决"的守卫：计数在委托下游之前推进，即使调用被别的守卫拒绝，提醒仍会送达。

## 用法

```python
from agent_framework.plugins.repeat_tool_reminder import RepeatToolReminder

host.mount(RepeatToolReminder(thresholds=(3, 5, 8)))
```

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
