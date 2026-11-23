# search_tools 搜索插件

## 功能

注册 `web_search`：驱动无头浏览器到搜索引擎取结构化结果 + Python 侧解析。
默认引擎 `cn.bing.com`（无验证码、结构稳定）。

## 浏览器来源两种模式

1. **共享注入**：`BrowserSearchTools(server=mcp_server)` —— 复用外部 playwright MCP server
   （同时装载 playwright MCP 工具时，不重复起浏览器）；卸载时只撤自己的工具注册，不关别人的浏览器。
2. **自建**：`BrowserSearchTools()` 或传 mcp config —— setup 时自己启动一个 headless
   playwright server，卸载时关闭。

server 依赖协议（鸭子类型）：`async call_tool(name, args) -> (text, is_error)`（`McpServer` 满足该协议）。

## 用法

```python
from agent_framework.plugins.search_tools import BrowserSearchTools

plugin = BrowserSearchTools()          # 自建模式
dispose = await host.amount(plugin)   # 异步插件（起子进程）
```

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源（如自定义结果渲染模板）

> AI生成
