# fs_tools 文件工具插件

## 功能

注册 5 个文件系统工具（路径相对 workspace 根）：

| 工具 | 说明 |
|---|---|
| `read_file` | 读文本文件（带行号），`offset`/`limit` 分页 |
| `write_file` | 原子写文件（覆盖式，自动建父目录） |
| `edit_file` | 精确字符串替换（`old_string` 必须唯一） |
| `list_dir` | 列目录条目（名称/类型/大小） |
| `grep` | 正则搜内容，返回 文件:行号:内容 |

## 约束

1. **路径沙箱**：所有路径 resolve 后必须落在 workspace root 内，越界直接业务失败。
2. **输出截断**：读限行（默认 2000）、单行限长（默认 2000）、目录限 500 条、grep 限 100 命中。
3. **失败分级**：业务失败抛 `FsError` → 由 ToolRegistry 兜底转 `is_error=True` 结果；代码错误照常上抛。

## 用法

```python
from agent_framework.plugins.fs_tools import FsTools

plugin = FsTools(workspace_root, max_read_lines=2000)
dispose = plugin.setup(ctx)   # 注册 5 个工具；dispose() 整组撤销
```

## 目录约定

- `plugin.py`：插件实现（`Plugin` 协议入口）
- `plugin.json`：清单（名称/版本/工具/开关）
- `assets/`：可选的前端/静态资源，登记进清单的 `assets` 字段

> AI生成
