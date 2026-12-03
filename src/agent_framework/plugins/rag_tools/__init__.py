"""rag_tools 插件（文件夹形态）。

兼容层：保持 ``from agent_framework.plugins.rag_tools import RagTools`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.rag_tools.plugin import RagError, RagTools, create_plugin

__all__ = ["RagError", "RagTools", "create_plugin"]
