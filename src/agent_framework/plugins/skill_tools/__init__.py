"""skill_tools 插件（文件夹形态）。

兼容层：保持旧路径
``from agent_framework.plugins.skill_tools import SkillTools`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.skill_tools.plugin import SkillEntry, SkillTools

__all__ = ["SkillEntry", "SkillTools"]
