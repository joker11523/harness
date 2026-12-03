"""rag_tools 全链路演示：仓库自身文档 → 索引入本地 pgvector → 带引用回答。

首次运行会自动做三件事（都幂等，可反复执行）：
1. 把 ARCHITECTURE.md + 各插件 README 拷进 workspace/corpus/self_docs 作语料；
2. 生成 workspace/rag_sources.json / rag_permissions.json（已存在则不覆盖）；
3. 装载 rag_tools 插件：先让 agent 索引语料，再提问验证带引用回答。

环境配置（双层 env 文件，不进系统环境变量）::

    核心层  <项目根>/.env            → LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
              （模板：.env.example，复制后填写）
    插件层  plugins/rag_tools/.env（随插件目录走）
              → RAG_PG_PASSWORD / EMBED_API_KEY
              （模板：plugins/rag_tools/env.example，复制为同目录 .env 后填写；
               插件 setup 时自动注入、dispose 时自动回收）

运行::

    F:\anaconda\envs\deepseek-harness-python\python.exe examples\run_rag_agent.py
"""
import asyncio
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_framework.envfile import apply_env_vars, parse_env_file  # noqa: E402
from agent_framework.plugins.rag_tools import plugin as _rag_plugin  # noqa: E402

# 插件专属 env 文件 = 插件目录内 .env（随插件目录走，解挂即带走）
PLUGIN_ENV_FILE = Path(_rag_plugin.__file__).resolve().parent / ".env"

WORKSPACE = ROOT / "workspace"
CORPUS = WORKSPACE / "corpus" / "self_docs"
KBS_FILE = WORKSPACE / "rag_sources.json"
PERMS_FILE = WORKSPACE / "rag_permissions.json"


def seed_corpus() -> int:
    """把仓库文档拷进语料区（幂等覆盖）。返回文件数。"""
    CORPUS.mkdir(parents=True, exist_ok=True)
    sources: list[Path] = [ROOT / "ARCHITECTURE.md"]
    plugins_dir = ROOT / "src" / "agent_framework" / "plugins"
    if plugins_dir.is_dir():
        sources.extend(sorted(plugins_dir.glob("*/README.md")))
    count = 0
    for src in sources:
        if src.is_file():
            shutil.copyfile(src, CORPUS / src.name)
            count += 1
    return count


def seed_config() -> None:
    """生成知识库定义与权限文件（已存在则跳过，不覆盖用户改动）。

    embedding 配置从插件层 env（plugins/rag_tools/.env）读取
    可选覆盖项（EMBED_BASE_URL / EMBED_MODEL / EMBED_DIM / EMBED_API_KEY），
    缺省用本地网关默认值；生成后冻结进 rag_sources.json——后续要改
    直接改 JSON（一份真相源），env 只管密钥。
    """
    plug_env: dict[str, str] = {}
    if PLUGIN_ENV_FILE.is_file():
        plug_env = parse_env_file(PLUGIN_ENV_FILE)

    if not KBS_FILE.is_file():
        embedding = {
            "backend": "openai",
            "base_url": plug_env.get("EMBED_BASE_URL", "http://127.0.0.1:10001/v1"),
            "model": plug_env.get("EMBED_MODEL", "bge-m3"),
            "dim": int(plug_env.get("EMBED_DIM", "1024")),
        }
        if plug_env.get("EMBED_API_KEY"):
            embedding["api_key_env"] = "EMBED_API_KEY"
        KBS_FILE.write_text(json.dumps({
            "kbs": {
                "self_docs": {
                    "corpus_path": "corpus/self_docs",
                    "store": {"type": "pgvector", "host": "127.0.0.1", "port": 5432,
                              "database": "postgres", "user": "postgres",
                              "password_env": "RAG_PG_PASSWORD"},
                    "embedding": embedding,
                }
            }
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成 {KBS_FILE}（embedding: {embedding['model']} @ {embedding['base_url']}, dim={embedding['dim']}）")
    if not PERMS_FILE.is_file():
        PERMS_FILE.write_text(json.dumps({
            "version": 1,
            "default": ["search"],
            "kbs": {"self_docs": ["search", "index"]},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成 {PERMS_FILE}")


async def main() -> None:
    # 核心层 env：项目根 .env 只补缺（已存在的环境变量优先）
    apply_env_vars(parse_env_file(ROOT / ".env"))

    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        print("缺少 LLM_API_KEY：请复制 .env.example 为 .env 并填写（核心层）")
        return
    # RAG_PG_PASSWORD 由插件层 env（plugins/rag_tools/.env，随插件目录走）在
    # 插件装载时自动注入，这里不再预检——密码错误会在调用时以 RagError 明确报出

    from agent_framework import Context
    from agent_framework.agent_loop import Agent
    from agent_framework.llm.openai_compat import OpenAICompatProvider
    from agent_framework.plugins.host import PluginHost
    from agent_framework.plugins.rag_tools import RagTools
    from agent_framework.session_log import SessionLog
    from agent_framework.system_prompt import SystemPromptProvider
    from agent_framework.tools import ToolRegistry

    print(f"语料文件数: {seed_corpus()}（ARCHITECTURE.md + 各插件 README）")
    seed_config()

    ctx = Context()
    ctx.set_service(
        "llm",
        OpenAICompatProvider(
            model_name=os.environ.get("LLM_MODEL", "chat-lite"),
            base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:10001/v1"),
            api_key=api_key,
        ),
    )
    ctx.set_service(
        "system_prompt",
        SystemPromptProvider(
            "你是一个本地知识库问答助手。回答前先用 rag_search 检索 self_docs 知识库，"
            "回答时标注来源文件（source_path 与标题链），检索不到就直说，不得编造。"
        ),
    )
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    host = PluginHost(ctx)
    host.mount(RagTools(kbs_file=KBS_FILE, permissions_file=PERMS_FILE, workspace=WORKSPACE))
    print(f"装载插件: {host.mounted}，工具数: {len(registry.schema())}")

    log = SessionLog(session_id=f"S{int(time.time())}", logdir_path=str(ROOT / "sessions"))
    agent = Agent(ctx, log)

    print("\n用户: 把 self_docs 知识库完整索引一遍（幂等，重复跑会跳过未变文件）")
    print(f"assistant: {await agent.run_turn('用 rag_index 把 self_docs 知识库的整个语料目录（path 传 .）索引一遍，然后汇报各文件索引结果。')}")

    print("\n用户: harness 的守卫体系是怎么设计的？")
    print(f"assistant: {await agent.run_turn('根据 self_docs 知识库，harness 的守卫体系分几层、各管什么？标注来源文件与标题。')}")

    print("\n--- 事件序列 ---")
    for event in log.events():
        detail = getattr(event, "tool_name", "")
        print(f"  {event.seq:>2} {event.type} {detail}".rstrip())

    host.unmount_all()
    print(f"\n卸载后插件: {host.mounted}，工具数: {len(registry.schema())}")


if __name__ == "__main__":
    asyncio.run(main())
