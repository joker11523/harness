# web_tools 网页抓取插件

## 功能

注册 `web_fetch`：纯 httpx 抓取 + HTML 转文本，零浏览器依赖，覆盖静态/SSR 页面（多数场景）。

与 playwright MCP 的分工：动态页面（JS 渲染、重登录）由 `browser_navigate` 兜底。

## 行为约定（对齐 dsh web 缓语义）

- 参数校验失败 / 非 http(s) URL / 网络错误 → 业务失败（抛 `WebError`，转 `is_error` 结果）。
- HTTP >=400：响应本身是"结果"——仍返回 normal 结果（含状态码与错误页文本），由模型结合状态码自行判断。
- 输出截断：`max_chars` 上限，超出打标。

## 用法

```python
from agent_framework.plugins.web_tools import WebTools

plugin = WebTools(max_chars=20000)
dispose = plugin.setup(ctx)
```

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
