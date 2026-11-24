"""测试用的"大目录"MCP stdio server：tools/list 单行应答超 64KB。

回归用：asyncio 管道默认单行上限 64KB，大工具目录（如 rea-agents）的
tools/list 一条 JSON 一行会超限——mcp 插件用 _STREAM_LIMIT 放宽后应能装载。
只用于测试，不进入 src/。
"""
import json
import sys


def send(message: dict) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# 单条工具描述 ~80KB：tools/list 应答一行远超 asyncio 默认 64KB 上限
BIG = "x" * 80_000

TOOLS = [
    {"name": "big", "description": BIG, "inputSchema": {"type": "object"}},
    {"name": "small", "description": "小工具", "inputSchema": {"type": "object"}},
]


def main() -> None:
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        message = json.loads(raw)
        method = message.get("method")
        message_id = message.get("id")

        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": message_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fake-big", "version": "0.1.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": message_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            send({
                "jsonrpc": "2.0",
                "id": message_id,
                "result": {"content": [{"type": "text", "text": "ok"}], "isError": False},
            })
        elif message_id is not None:
            send({
                "jsonrpc": "2.0",
                "id": message_id,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            })


if __name__ == "__main__":
    main()
