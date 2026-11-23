# shell_tools 命令执行插件

## 功能

注册 `run_command`：在 workspace 目录执行命令，返回 `stdout` / `stderr` / `exit_code` / 耗时（输出截断、超时杀进程）。

## 安全边界（诚实声明）

- shell 命令内部可以访问任意路径，**没有路径级沙箱**。
- 防线：默认 cwd 锁定 workspace、超时上限（默认 30s，最大 120s）、输出截断（20000 字符）、执行记审计日志。
- 危险操作的人工审批依赖 `tools/pre-execute` 守卫管线（挂 `MonotonicGuards` / `ToolGuards`）。

## 失败分级

- 命令执行了、退出码非零 → **正常结果**（退出码是事实，模型自己判断）。
- 超时 / 无法启动 → 业务失败（抛 `ShellError`，转 `is_error` 结果）。

## 用法

```python
from agent_framework.plugins.shell_tools import ShellTools

plugin = ShellTools(workspace_root, default_timeout=30)
dispose = plugin.setup(ctx)
```

## 目录约定

- `plugin.py`：插件实现（`Plugin` 协议入口）
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
