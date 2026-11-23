# memory_core 记忆后端插件

## 功能

`MemoryCoreBackend`：TencentDB Agent Memory（MemoryCore）v2 网关的 `MemoryBackend` 协议实现。

- `remember()` → `add_conversation`（L0 对话沉溺）
- `recall()` → `search_conversation`（L0 检索）
- 隔离：构造时传 team/agent/user 三元组（方法级传参，v2 SDK 语义）；默认落在 default 桶。

## 依赖

仓库 `sdk/memory-core/python`（v2 MemoryClient）需在 `sys.path` 上。
连接参数：`endpoint` / `api_key` / `service_id` / `session_id`。

## 已知边界（诚实声明）

- v2 镜像里 `search_atomic` 的检索索引引到刚写入数据有延迟（异步审计）；数 recall 走 L0 conversation 检索（实测即时可查）。
- v3（三元组必填 + /v3 路径）是镜像版 v2，未来升 v3 时改本文件的 client 构造与调用即可，插件层零改动。

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
