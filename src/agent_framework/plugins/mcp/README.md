# mcp MCP 客户端插件（多 server 可管理）

## 功能

连接 stdio 传输的 MCP server，把远端工具映射为本地 `mcp__<server>__<tool>` 注册进工具表（避免多服务重名、与本地工具冲突不可发生）。**守卫规则用精确名**——server 可自命名任何工具，`mcp__x__get_*` 类通配可能意外放行。

一个插件实例管理 N 个 server：

- **配置声明**：`mcp_servers.json`（`--mcp-config` 指定），每项一个 server，`enabled` 开关单独控制；
- **失败隔离**：单个 server 启动失败只记入 `status()`/`failures`（其余照常），`/mcp on <name>` 可重试——不再"全有或全无"；
- **运行时启停**：`start(name)` / `stop(name)` 热启停单个 server，启动即注册工具、停止即撤销（disposer 语义）；
- **失败分层**：配置文件坏（缺文件/坏 JSON/缺 command）在构造时 fail loud；进程起不来在运行时隔离。

## 配置文件契约（mcp_servers.json）

```json
{
  "servers": {
    "memory":    { "enabled": true,  "command": "npx",
                   "args": ["-y", "@modelcontextprotocol/server-memory"] },
    "everything": { "enabled": false, "command": "bunx",
                    "args": ["@danielsimonjr/everything-mcp"],
                    "env": { "ES_PATH": "C:/Everything/es.exe" } }
  }
}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `command` | ✓ | 可执行命令（`.cmd/.bat/.ps1` 自动包装，见 plugin.py 经验注释） |
| `args` / `env` / `cwd` | | 同 McpServerConfig |
| `enabled` | | 默认 `true`；`false` 不随启动装载，但 `/mcp on` 可手动开 |
| `timeout` | | 单请求超时秒数，默认 60；冷启动慢的 server（如 npx 首跑下载）可单独放宽 |

凭证建议放环境变量、启动前注入 `env` 的值由调用方保证，本文件可提交版本库。

## 用法

```python
from agent_framework.plugins.mcp import McpTools

plugin = McpTools("../../../../mcp_servers.json")  # 推荐：配置文件
dispose = await host.amount(plugin)  # 需要启动子进程，是异步插件

plugin.status()  # 各 server 状态（运行中/失败/禁用 + 工具数）
msg = await plugin.start("everything")  # 运行时启动一个（含 disabled 的）
msg = await plugin.stop("memory")  # 运行时停止一个
```

也兼容内联形态：`McpTools({"servers": {...}})`、`McpTools({"mcpServers": {...}})`、
`McpTools([McpServerConfig(...)])`。

## CLI / REPL

```powershell
python -m agent_framework.cli --mcp-config mcp_servers.json
```

REPL 内：

| 命令 | 说明 |
|---|---|
| `/mcp` | server 状态表（运行中/失败/禁用 + 工具数 + 命令） |
| `/mcp on <server>` | 运行时启动（坏掉的 server 修好后直接开） |
| `/mcp off <server>` | 运行时停止并撤销其工具 |

## 协议要点（stdio 传输）

- 每条 JSON-RPC 消息一行 JSON（`\n` 分隔），stdout 收、stdin 发、stderr 是日志。
- 握手：`initialize` → 服务端回 protocolVersion/capabilities → `notifications/initialized`。
- 工具：`tools/list` 拿清单；`tools/call` 调用，结果在 `result.content`（text 项拼接），`isError` 标记失败。

MCP 工具返回 `isError` 时抛 `McpToolError`，由 ToolRegistry 转成 `is_error` 结果回灌模型（与本地工具失败语义一致）。

## 排障

- server 进程中途退出：`status()` 标记"进程已退出"，`/mcp on <name>` 重启；
- 启动失败原因与最近 stderr 尾部在 `failures` / 日志（`[mcp]` 前缀）里。

三条实车验证过的健壮性设计（rea-agents 排障沉淀）：
- **stderr 块式排空**：进度条/下载器用 `\r` 刷新且长时间无 `\n`，按行读会卡住不消费，
  Windows 管道缓冲塞满后子进程写 stderr 阻塞 → 整个进程死锁（表现为 initialize 超时）。
  本插件按块读取并按 `\r\n`/`\n`/`\r` 任一切分，永不卡住；
- **单行上限 16MB**（`_STREAM_LIMIT`）：asyncio 默认 64KB，大工具目录的
  `tools/list` 一条 JSON 一行会超限炸掉读循环。实测 rea 207 个工具可正常装载；
- **npx 冷启动**：`npx -y <pkg>` 首跑要现下载安装，超过 60s 握手超时会失败，且
  超时杀进程导致缓存不完整、下次仍是冷启动。慢包建议 `npm install --global` 后
  `command` 直接用命令名，或给该 server 配 `"timeout": 180`。

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单（`tools` 为空：工具动态来自远端 server）
- `assets/`：可选前端/静态资源

> AI生成
