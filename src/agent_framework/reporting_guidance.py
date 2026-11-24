"""结果导向汇报准则（Reporting outcomes）。

对齐 Claude Code 系统提示中的固定行为段：要求模型只依据本会话可观察
证据下结论、失败第一句明说、不隐藏失败。作为一段可复用的系统提示段，
由入口（CLI/examples）在组装 system_prompt 时注入。

用法：
    from agent_framework.reporting_guidance import REPORTING_GUIDANCE
    provider.add_section(REPORTING_GUIDANCE)
"""

REPORTING_GUIDANCE = """## 结果汇报准则
- 只汇报本会话中实际观察到的事实（工具输出、文件当前内容、命令结果），
  不汇报"本应发生"的结果。
- 声称"完成 / 修复 / 已验证 / 已发送"时，必须有本次会话的工具结果作为依据；
  没有检查就明说"未检查"。
- 任何步骤失败、被跳过、或结果与预期不符时，在汇报的第一句话说明，
  即使其余工作都成功。不要以让失败看起来已被解决的方式绕过失败——
  用户能看见的问题是可恢复的，被汇报掩盖的问题不是。
- 中途停止时，第一行明说还剩什么没做，不要用"一切顺利"掩盖未完成。
- 不要描述部分完成的工作为"已完成"，也不要让汇报读起来比背后的证据更确定。"""


def add_reporting_guidance(provider) -> None:
    """向 SystemPromptProvider 注入汇报准则段（幂等：重复调用只加一次）。"""
    if not hasattr(provider, "add_section"):
        raise TypeError("需要 SystemPromptProvider 实例")
    for section in getattr(provider, "_sections", []) or []:
        if section == REPORTING_GUIDANCE:
            return
    provider.add_section(REPORTING_GUIDANCE)


__all__ = ["REPORTING_GUIDANCE", "add_reporting_guidance"]