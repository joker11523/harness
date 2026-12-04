"""memory 插件入口：jsonl 基线后端的长期记忆。"""
from agent_framework.memory import JsonlMemory, MemoryPlugin


def create_plugin(config: dict):
    """清单驱动工厂。

    config:
        backend: 记忆后端，当前仅 "jsonl"（cognee/memory_core 是独立插件）
        store: jsonl 存储路径（相对项目根）
        auto_remember / auto_recall / recall_top_k / max_context_chars: 可选
    """
    backend_kind = config.get("backend", "jsonl")
    if backend_kind != "jsonl":
        raise ValueError(f"memory 插件暂只支持 jsonl 后端，收到 {backend_kind!r}")

    allowed = ("auto_remember", "auto_recall", "recall_top_k", "max_context_chars")
    kwargs = {k: v for k, v in config.items() if k in allowed}
    return MemoryPlugin(JsonlMemory(config.get("store", "memory/mem.jsonl")), **kwargs)
