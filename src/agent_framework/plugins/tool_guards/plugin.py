"""tool_guards 插件入口：把 ToolGuards 包装成清单可管理的插件。"""
from agent_framework.guards import ToolGuards


def create_plugin(config: dict):
    """清单驱动工厂。

    config.rules 的值只支持 "allow" / "deny" / "ask"（JSON 无法表达回调）；
    需要审批回调时由宿主（CLI）构造 ToolGuards 并传入，不走本工厂。
    """
    rules = {
        k: v
        for k, v in (config.get("rules") or {}).items()
        if v in ("allow", "deny", "ask")
    }
    return ToolGuards(rules, audit=bool(config.get("audit", True)))
