# mcp MCP 客户端插件

## 功能

连接 stdio 传输的 MCP server，把远端工具映射为本地 `<server>__<tool>` 注册进工具表（避免多服务重名）。

## 协议要点（stdio 传输）

- 每条 JSON-RPC 消息一行 JSON（`\n` 分隔），stdout 收、stdin 发、stderr 是日志。
- 握手：`initialize` → 服务端回 protocolVersion/capabilities → `notifications/initialized`。
- 工具：`tools/list` 拿清单；`tools/call` 调用，结果在 `result.content`（text 项拼接），`isError` 标记失败。

## 用法

```python
from agent_framework.plugins.mcp import McpTools, McpServerConfig

plugin = McpTools([McpServerConfig(name="fs", command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])])
dispose = await host.amount(plugin)   # 需要启动子进程，是异步插件
```

MCP 工具返回 `isError` 时抛 `McpToolError`，由 ToolRegistry 转成 `is_error` 结果回灌模型（与本地工具失败语义一致）。

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单（`tools` 为空：工具动态来自远端 server）
- `assets/`：可选前端/静态资源

> AI生成
