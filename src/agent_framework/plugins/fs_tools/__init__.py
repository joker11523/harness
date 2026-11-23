"""fs_tools 插件（文件夹形态）。

兼容层：保持旧路径 ``from agent_framework.plugins.fs_tools import FsTools`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.fs_tools.plugin import FsError, FsTools

__all__ = ["FsError", "FsTools"]
