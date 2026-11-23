"""monotonic_guards 插件（文件夹形态）。

兼容层：保持旧路径
``from agent_framework.plugins.monotonic_guards import MonotonicGuards`` 可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.monotonic_guards.plugin import MonotonicGuards, Policy

__all__ = ["MonotonicGuards", "Policy"]
