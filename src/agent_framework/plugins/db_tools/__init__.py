"""db_tools 插件（文件夹形态）。

兼容层：保持 ``from agent_framework.plugins.db_tools import DbTools`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.db_tools.plugin import DbError, DbTools, create_plugin

__all__ = ["DbError", "DbTools", "create_plugin"]
