# 项目须知（AGENTS.md）

- 本工作区属于 harness项目。
- 所有回答一律使用中文。
- `workspace/` 是 agent 的实验区，可自由创建、修改、删除文件，无需向用户确认。
- `sessions/` 存放会话日志（append-only，唯一真相源），**绝对不要修改或删除**。
- `src/` 是框架源码，除非用户明确要求，不要改动。
- 执行命令前确认工作目录在 workspace 内；跑 Python 用 `python`。
- 联网搜索用 `web_search`，静态页面抓取用 `web_fetch`，动态页面才用浏览器工具。
- 汇报任务结果时给出"做了什么 + 关键产出位置"，不要贴大段原文。

> AI生成
