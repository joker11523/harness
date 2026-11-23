# skill_tools 技能装载插件

## 功能

把 SKILL.md 技能包接入为"可发现的技能 + 按需加载"。

渐进式披露（progressive disclosure）：

- 装载时只向 system prompt 注入**技能清单**（名称 + 简述），保持上下文轻量；
- 模型需要某个技能时，调用 `read_skill(name)` 拿到完整工作流；
- 需要细节资料时调用 `read_skill_reference(name, file)` 读 `references/` 下的文件。

## 技能包目录约定（TeleAgent / dsh 风格）

```
<skill_dir>/SKILL.md        # YAML frontmatter + 正文工作流
<skill_dir>/references/*    # 可选：补充资料
```

## 工具

| 工具 | 说明 |
|---|---|
| `list_skills` | 列出已发现技能 |
| `read_skill` | 读技能完整工作流 |
| `read_skill_reference` | 读技能参考文件 |

## 用法

```python
from agent_framework.plugins.skill_tools import SkillTools

plugin = SkillTools("C:/path/to/skills")   # 技能根目录或单个技能目录，也可传列表
dispose = plugin.setup(ctx)
```

## 目录约定

- `plugin.py`：插件实现
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
