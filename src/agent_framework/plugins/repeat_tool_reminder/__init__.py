"""repeat_tool_reminder 插件（文件夹形态）。

兼容层：保持旧路径
``from agent_framework.plugins.repeat_tool_reminder import RepeatToolReminder`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.repeat_tool_reminder.plugin import RepeatToolReminder

__all__ = ["RepeatToolReminder"]
