"""web_tools 插件（文件夹形态）。

兼容层：保持旧路径 ``from agent_framework.plugins.web_tools import WebTools`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.web_tools.plugin import WebError, WebTools

__all__ = ["WebError", "WebTools"]
