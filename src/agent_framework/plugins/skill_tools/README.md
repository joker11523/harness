# skill_tools 技能装载插件（可管理）

## 功能

把 SKILL.md 技能包接入为"可发现的技能 + 按需加载"。

渐进式披露（progressive disclosure）：

- 装载时只向 system prompt 注入**技能清单**（名称 + 简述），保持上下文轻量；
- 模型需要某个技能时，调用 `read_skill(name)` 拿到完整工作流；
- 需要细节资料时调用 `read_skill_reference(name, file)` 读 `references/` 下的文件。

可管理（v0.2.0）：

- **多目录**：`SkillTools(["dir_a", "dir_b"])` 跨目录合并扫描；
- **失败隔离**：坏技能（SKILL.md 无法读取/frontmatter 解析失败）、来源目录不存在、
  技能重名（先到先得）→ 全部记入 `warnings`，**不炸启动**——与外部插件"单坏不炸整批"惯例一致；
- **单技能开关**：frontmatter `enabled: false` 跳过该技能，记入 `disabled` 清单（零额外文件）；
- **运行时热刷新**：`refresh()` 重扫描全部来源目录并同步更新 system prompt 清单段，新增技能无需重启。

## 技能包目录约定（TeleAgent / dsh 风格）

```
<skill_dir>/SKILL.md        # YAML frontmatter + 正文工作流
<skill_dir>/references/*    # 可选：补充资料
```

frontmatter 可用字段：

| 字段 | 说明 |
|---|---|
| `name` | 技能名（缺省用目录名） |
| `description` / `description_cn` | 简述（注入技能清单段） |
| `enabled` | `false` 则跳过该技能（默认 `true`） |

## 工具

| 工具 | 说明 |
|---|---|
| `list_skills` | 列出已发现技能 |
| `read_skill` | 读技能完整工作流 |
| `read_skill_reference` | 读技能参考文件 |

## 用法

```python
from agent_framework.plugins.skill_tools import SkillTools

plugin = SkillTools("C:/path/to/skills")        # 技能根目录或单个技能目录
plugin = SkillTools(["C:/a", "C:/b"])           # 多目录合并
dispose = plugin.setup(ctx)

plugin.refresh()                                 # 运行时热刷新（返回本次警告）
plugin.skills / plugin.disabled / plugin.warnings  # 自省
```

## CLI / REPL

```powershell
python -m agent_framework.cli --skills "C:/skills-a;C:/skills-b"   # 分号分隔多目录
```

REPL 内：

| 命令 | 说明 |
|---|---|
| `/skills` | 技能清单（名称/简述/来源路径 + 禁用项） |
| `/skills refresh` | 热刷新：重扫描目录并更新 system prompt 清单段 |

启动时扫描警告（坏技能/重名/目录缺失）以 `[插件] ⚠ skill_tools: ...` 展示，可审计可排查。

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
