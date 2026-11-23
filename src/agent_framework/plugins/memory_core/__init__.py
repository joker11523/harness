"""memory_core 插件（文件夹形态）。

兼容层：保持旧路径
``from agent_framework.plugins.memory_core import MemoryCoreBackend`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.memory_core.plugin import MemoryCoreBackend

__all__ = ["MemoryCoreBackend"]
