"""E2 worktree 隔离的行为测试。

覆盖 plan 验收：
- 两个并行子代理写同一文件互不干扰（各自 worktree + 分支）
- worktree 产物保留（不自动删除）
- 缺 git_root / rebuilder 时 fail loud
"""
import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.llm.base import Finish, TextDelta, ToolCallChunk
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.session_log import SessionLog
from agent_framework.subagent import SubagentTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    model_name = "fake-model"

    def __init__(self, pages):
        self._pages = list(pages)
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        for chunk in self._pages.pop(0):
            yield chunk


def write_call(content):
    return [
        ToolCallChunk(
            id="w1", name="write_file",
            arguments=json.dumps({"path": "same.txt", "content": content}),
        ),
        Finish(reason="tool_calls"),
    ], [
        TextDelta(text="已写"), Finish(reason="stop"),
    ]


def init_repo(tmp_path) -> Path:
    """建一个最小 git 仓库并打初始提交。"""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "README.md").write_text("init\n", encoding="utf-8")
    for args in (
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init"],
    ):
        subprocess.run(args, cwd=root, capture_output=True, check=True)
    return root


def make_env(tmp_path, **kwargs):
    repo = init_repo(tmp_path)
    sessions = tmp_path / "sessions"
    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    ctx.set_service("system_prompt", SystemPromptProvider("主提示"))
    parent_log = SessionLog(session_id="main", logdir_path=str(sessions))
    ctx.set_service("session_log", parent_log)

    def rebuilder(directory: Path):
        return [FsTools(directory)]

    plugin = SubagentTools(
        sessions_dir=str(sessions),
        parent_session_id="main",
        git_root=str(repo),
        workspace_rebuilder=rebuilder,
        **kwargs,
    )
    dispose = plugin.setup(ctx)
    return ctx, registry, plugin, dispose, repo, sessions


# ---------------------------------------------------------------------------
# 验收：并行写同一文件互不干扰
# ---------------------------------------------------------------------------

class TestWorktreeIsolation:
    def test_parallel_agents_write_same_file_independently(self, tmp_path):
        """两个 async+worktree 子代理写 same.txt：各自 worktree、互不覆盖。"""
        ctx, registry, plugin, dispose, repo, sessions = make_env(tmp_path)
        w1a, w1b = write_call("来自子代理1")
        w2a, w2b = write_call("来自子代理2")
        llm = FakeLLM([w1a, w1b, w2a, w2b])
        ctx.set_service("llm", llm)

        async def scenario():
            r1 = await registry.execute_tool("subagent", "c1", {
                "task": "写文件", "mode": "async", "isolation": "worktree",
            })
            r2 = await registry.execute_tool("subagent", "c2", {
                "task": "写文件", "mode": "async", "isolation": "worktree",
            })
            await asyncio.sleep(0.3)          # 等两个子代理跑完
            return r1, r2

        r1, r2 = run(scenario())
        assert r1.result["agent_id"] == "main-sub1"
        assert r2.result["agent_id"] == "main-sub2"

        wt1 = tmp_path / "worktrees" / "main-sub1"
        wt2 = tmp_path / "worktrees" / "main-sub2"
        assert (wt1 / "same.txt").read_text(encoding="utf-8") == "来自子代理1"
        assert (wt2 / "same.txt").read_text(encoding="utf-8") == "来自子代理2"
        assert not (repo / "same.txt").exists()     # 母仓库未被写脏
        dispose()

    def test_worktree_branch_and_artifacts_kept(self, tmp_path):
        """产物保留：worktree 目录与分支不自动删除（破坏性操作留给调用方）。"""
        ctx, registry, plugin, dispose, repo, sessions = make_env(tmp_path)
        call, summary = write_call("产物内容")
        llm = FakeLLM([call, summary])
        ctx.set_service("llm", llm)

        async def scenario():
            return await registry.execute_tool("subagent", "c1", {
                "task": "写文件", "isolation": "worktree",
            })

        result = run(scenario())
        assert result.result["ok"] is True

        wt = tmp_path / "worktrees" / "main-sub1"
        assert wt.exists() and (wt / "same.txt").read_text(encoding="utf-8") == "产物内容"

        branch = subprocess.run(
            ["git", "-C", str(repo), "branch", "--list", "wt/main-sub1"],
            capture_output=True, text=True, encoding="utf-8",
        )
        assert "wt/main-sub1" in branch.stdout
        dispose()

    def test_sync_worktree_also_isolated(self, tmp_path):
        """sync + worktree：同样隔离（工具 root 指向 worktree）。"""
        ctx, registry, plugin, dispose, repo, sessions = make_env(tmp_path)
        call, summary = write_call("同步写入")
        llm = FakeLLM([call, summary])
        ctx.set_service("llm", llm)

        result = run(registry.execute_tool("subagent", "c1", {
            "task": "写文件", "isolation": "worktree",
        }))

        assert result.result["ok"] is True
        wt = tmp_path / "worktrees" / "main-sub1"
        assert (wt / "same.txt").read_text(encoding="utf-8") == "同步写入"
        dispose()


# ---------------------------------------------------------------------------
# fail loud 配置检查
# ---------------------------------------------------------------------------

class TestWorktreeConfig:
    def test_missing_git_root_fails_loud(self, tmp_path):
        """没配 git_root 就用 worktree：is_error 且说明原因。"""
        sessions = tmp_path / "sessions"
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        ctx.set_service("llm", FakeLLM([]))

        SubagentTools(sessions_dir=str(sessions), parent_session_id="main").setup(ctx)

        result = run(registry.execute_tool("subagent", "c1", {
            "task": "x", "isolation": "worktree",
        }))
        assert result.is_error is True
        assert "git_root" in str(result.result)

    def test_missing_rebuilder_fails_loud(self, tmp_path):
        repo = init_repo(tmp_path)
        sessions = tmp_path / "sessions"
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        ctx.set_service("llm", FakeLLM([]))

        SubagentTools(
            sessions_dir=str(sessions), parent_session_id="main", git_root=str(repo),
        ).setup(ctx)

        result = run(registry.execute_tool("subagent", "c1", {
            "task": "x", "isolation": "worktree",
        }))
        assert result.is_error is True
        assert "workspace_rebuilder" in str(result.result)

    def test_none_isolation_unchanged_without_config(self, tmp_path):
        """默认 isolation=none：不配 git_root 也完全照旧。"""
        sessions = tmp_path / "sessions"
        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)
        ctx.set_service("llm", FakeLLM([[TextDelta(text="ok"), Finish(reason="stop")]]))

        SubagentTools(sessions_dir=str(sessions), parent_session_id="main").setup(ctx)

        result = run(registry.execute_tool("subagent", "c1", {"task": "x"}))
        assert result.result["ok"] is True
        assert result.result["answer"] == "ok"