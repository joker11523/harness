"""shell_tools 插件（文件夹形态）。

兼容层：保持旧路径 ``from agent_framework.plugins.shell_tools import ShellTools`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.shell_tools.plugin import ShellError, ShellTools

__all__ = ["ShellError", "ShellTools"]
