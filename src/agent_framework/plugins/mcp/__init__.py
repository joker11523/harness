"""mcp 插件（文件夹形态）。

兼容层：保持旧路径 ``from agent_framework.plugins.mcp import McpTools`` 等可用。
实现与清单见本目录 plugin.py / plugin.json。
"""
from agent_framework.plugins.mcp.plugin import (
    McpError,
    McpServer,
    McpServerConfig,
    McpToolError,
    McpTools,
)

__all__ = [
    "McpError",
    "McpServer",
    "McpServerConfig",
    "McpToolError",
    "McpTools",
]
