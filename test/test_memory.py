"""memory 子系统的行为测试：后端 + 插件接入点全链路。

不依赖任何模型（FakeLLM 剧本回放），验证：
- JsonlMemory 的存/取/持久化/断点续写
- MemoryPlugin 的事件接线：turn/started 召回注入、turn/finished 沉淀
- memory_search 工具
- system prompt 运行时上下文段
- 插件换后端（协议缝可替换性）
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.base import Finish, TextDelta
from agent_framework.memory import JsonlMemory, MemoryBackend, MemoryPlugin
from agent_framework.session_log import SessionLog
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    model_name = "fake"

    def __init__(self):
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        yield TextDelta(text="ok")
        yield Finish(reason="stop")


@pytest.fixture
def env(tmp_path):
    ctx = Context()
    log = SessionLog(session_id="s1", logdir_path=str(tmp_path / "sessions"))
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    prompt = SystemPromptProvider("测试助手")
    ctx.set_service("system_prompt", prompt)
    llm = FakeLLM()
    ctx.set_service("llm", llm)

    memory_file = tmp_path / "memory" / "mem.jsonl"
    plugin = MemoryPlugin(JsonlMemory(memory_file))
    dispose = plugin.setup(ctx)

    agent = Agent(ctx, log)
    return SimpleNamespace(
        ctx=ctx, log=log, registry=registry, prompt=prompt, llm=llm,
        agent=agent, plugin=plugin, dispose=dispose, memory_file=memory_file,
        tmp_path=tmp_path,
    )


# ---------------------------------------------------------------------------
# JsonlMemory 后端
# ---------------------------------------------------------------------------

def test_jsonl_satisfies_protocol(tmp_path):
    assert isinstance(JsonlMemory(tmp_path / "m.jsonl"), MemoryBackend)


def test_remember_recall_roundtrip(tmp_path):
    mem = JsonlMemory(tmp_path / "m.jsonl")
    run(mem.remember("用户偏好：文档用 Markdown，中文为主"))
    run(mem.remember("项目部署在 8.137 测试环境，systemd 托管"))

    hits = run(mem.recall("用户的文档偏好是什么", top_k=2))

    assert len(hits) >= 1
    assert hits[0]["score"] > 0
    assert "Markdown" in hits[0]["text"]


def test_recall_miss_returns_empty(tmp_path):
    mem = JsonlMemory(tmp_path / "m.jsonl")
    assert run(mem.recall("完全无关的问题")) == []


def test_remember_persists_across_instances(tmp_path):
    store = tmp_path / "m.jsonl"
    run(JsonlMemory(store).remember("环境变量管理密钥，不落盘"))
    hits = run(JsonlMemory(store).recall("密钥怎么存"))
    assert any("密钥" in h["text"] for h in hits)


def test_id_continues_after_reopen(tmp_path):
    store = tmp_path / "m.jsonl"
    m1 = JsonlMemory(store)
    run(m1.remember("first"))
    run(m1.remember("second"))
    m2 = JsonlMemory(store)          # 重开：id 必须接续，不得复位
    run(m2.remember("third"))

    import json
    lines = store.read_text(encoding="utf-8").strip().splitlines()
    ids = [json.loads(line)["id"] for line in lines]
    assert ids == [0, 1, 2]


# ---------------------------------------------------------------------------
# 插件：闭轮沉淀 + 开轮召回注入
# ---------------------------------------------------------------------------

def test_turn_finished_persists_qa_pair(env):
    run(env.agent.run_turn("我偏好用 uv 管理项目"))

    content = env.memory_file.read_text(encoding="utf-8")
    assert "uv 管理项目" in content
    assert '"kind": "turn"' in content


def test_recall_injected_into_system_prompt_on_next_turn(env):
    run(env.agent.run_turn("记住：8.137 服务由 systemd 用户单元托管"))

    # 第二轮：用户输入与第一条记忆相关 → 应召回注入 system prompt
    run(env.agent.run_turn("8.137 是怎么部署的"))

    sys_content = env.llm.requests[-1].messages[0]["content"]
    assert "systemd" in sys_content                  # 记忆真的进了提示词
    assert "相关记忆" in sys_content


def test_unrelated_turn_not_polluted_by_memory(env):
    """无关问题不应注入记忆段（召回空 → 不写上下文段）。"""
    run(env.agent.run_turn("记住：网关端口是 10000"))

    run(env.agent.run_turn("今天天气如何"))

    sys_content = env.llm.requests[-1].messages[0]["content"]
    assert "相关记忆" not in sys_content


def test_memory_recall_failure_does_not_break_turn(env):
    """后端召回抛异常：turn 必须照常完成（隔离）。"""

    class BoomBackend:
        async def remember(self, text, metadata=None):
            pass

        async def recall(self, query, top_k=5):
            raise RuntimeError("backend down")

        async def dispose(self):
            pass

    env.dispose()  # 换后端：先卸载旧插件
    MemoryPlugin(BoomBackend()).setup(env.ctx)

    answer = run(env.agent.run_turn("你好"))
    assert answer == "ok"


def test_memory_search_tool_registered(env):
    names = {t["function"]["name"] for t in env.registry.schema()}
    assert "memory_search" in names


def test_memory_search_tool_returns_hits(env):
    run(env.agent.run_turn("记住：网关本地准入 key 是 your_api_key_here"))

    result = run(env.registry.execute_tool("memory_search", "cid", {"query": "准入"}))

    assert result.is_error is False
    assert result.result["count"] >= 1
    assert "网关" in result.result["hits"][0]["text"]


def test_dispose_removes_tool_and_listeners(env):
    env.dispose()
    names = {t["function"]["name"] for t in env.registry.schema()}
    assert "memory_search" not in names

    # 卸载后 run_turn 不再沉淀新记忆（先确保文件存在，方便计数）
    if not env.memory_file.exists():
        env.memory_file.parent.mkdir(parents=True, exist_ok=True)
        env.memory_file.touch()
    size_before = env.memory_file.read_text(encoding="utf-8").count("\n")
    run(env.agent.run_turn("卸载后再说的话不该入库"))
    size_after = env.memory_file.read_text(encoding="utf-8").count("\n")
    assert size_after == size_before


# ---------------------------------------------------------------------------
# 换后端（插件化的核心卖点）
# ---------------------------------------------------------------------------

class InMemoryBackend:
    """测试用第二后端：证明换后端插件代码零改动。"""

    def __init__(self):
        self.entries: list[str] = []
        self.queries: list[str] = []

    async def remember(self, text, metadata=None):
        self.entries.append(text)

    async def recall(self, query, top_k=5):
        self.queries.append(query)
        return [{"text": e, "score": 1.0, "metadata": {}} for e in self.entries[:top_k]]

    async def dispose(self):
        pass


def test_backend_swappable(env):
    """卸载旧插件、换 InMemoryBackend 重挂：同一个 MemoryPlugin 代码无需改动。"""
    env.dispose()
    backend = InMemoryBackend()
    MemoryPlugin(backend).setup(env.ctx)

    run(env.agent.run_turn("换个后端试试"))

    assert len(backend.entries) == 1        # 沉淀进了新后端
    assert backend.queries                  # 召回也走了新后端