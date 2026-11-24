"""readonly_guards 只读命令校验单元测试。"""
import asyncio

import pytest

from agent_framework.plugins.readonly_guards import ReadOnlyGuards, classify


class TestClassify:
    def test_readonly_noargs(self):
        assert classify("pwd")[0] is True
        assert classify("whoami")[0] is True

    def test_readonly_exact(self):
        assert classify("git status")[0] is True
        assert classify("docker ps")[0] is True

    def test_readonly_with_safe_flags(self):
        assert classify("git log --oneline -5")[0] is True
        assert classify("ls -la")[0] is True
        assert classify("cat -n a.txt")[0] is True
        assert classify("git status -s")[0] is True
        assert classify("grep -rn foo .")[0] is True
        assert classify("git diff --stat")[0] is True

    def test_danger_flag_rejected(self):
        ok, reason = classify("git log --exec=evil")
        assert ok is False
        assert "danger" in reason or "危险" in reason
        assert classify("find . -delete")[0] is False

    def test_write_commands_rejected(self):
        for cmd in ("git fetch", "git pull", "git push", "rm -rf /",
                    "sudo rm", "git clean", "git checkout main", "git commit -m x"):
            assert classify(cmd)[0] is False, f"{cmd} 应判非只读"

    def test_command_chain_rejected(self):
        assert classify("cd x && pytest")[0] is False
        assert classify("ls; rm x")[0] is False
        assert classify("echo $(id)")[0] is False
        assert classify("cat a | grep x")[0] is False

    def test_plain_command_not_readonly(self):
        assert classify("echo hi")[0] is False
        assert classify("python script.py")[0] is False

    def test_empty(self):
        assert classify("")[0] is False
        assert classify("   ")[0] is False


class TestReadOnlyGuardsSetup:
    def test_disabled_returns_noop(self):
        g = ReadOnlyGuards(enabled=False)
        assert g.setup(None) is not None  # 返回 noop 可调用

    def test_plugin_identity(self):
        g = ReadOnlyGuards()
        assert g.name == "readonly_guards"
        assert g.version == "0.1.0"


class TestReadonlyBypassApproval:
    """端到端：readonly 标记 → ToolGuards 的 ask/审批通道免打扰。"""

    def _ctx(self):
        from agent_framework import Context

        return Context()

    def test_readonly_bypasses_ask(self):
        """ask 规则 + 只读命令：不询问审批通道，直接放行。"""
        from agent_framework.guards import ToolGuards

        ctx = self._ctx()
        asked = []

        def approver(payload):
            asked.append(payload)
            return True

        ctx.set_service("approval", approver)
        ReadOnlyGuards().setup(ctx)
        ToolGuards({"run_command": "ask"}).setup(ctx)

        decision = asyncio.run(ctx.emit_waterfall("tools/pre-execute", {
            "tool_name": "run_command",
            "args": {"command": "git log --oneline -5"},
        }))

        assert isinstance(decision, dict)          # 放行
        assert decision.get("readonly") is True
        assert asked == []                          # 审批通道根本没被调用

    def test_non_readonly_still_asks(self):
        """ask 规则 + 非只读命令：仍走审批通道（现状不变）。"""
        from agent_framework.guards import ToolGuards

        ctx = self._ctx()
        asked = []

        async def approver(payload):
            asked.append(payload)
            return True

        ctx.set_service("approval", approver)
        ReadOnlyGuards().setup(ctx)
        ToolGuards({"run_command": "ask"}).setup(ctx)

        decision = asyncio.run(ctx.emit_waterfall("tools/pre-execute", {
            "tool_name": "run_command",
            "args": {"command": "rm -rf /"},
        }))

        assert isinstance(decision, dict)           # 审批通过放行
        assert len(asked) == 1                      # 审批被询问了

    def test_readonly_cannot_bypass_deny(self):
        """deny 规则 + 只读命令：显式拒绝优先，readonly 不越权。"""
        from agent_framework.guards import ToolGuards

        ctx = self._ctx()
        ReadOnlyGuards().setup(ctx)
        ToolGuards({"run_command": "deny"}).setup(ctx)

        decision = asyncio.run(ctx.emit_waterfall("tools/pre-execute", {
            "tool_name": "run_command",
            "args": {"command": "git log --oneline"},
        }))

        assert isinstance(decision, str)            # 被拒绝
        assert "被策略禁止" in decision

    def test_ask_without_channel_fails_closed(self):
        """无 readonly 标记 + ask 无审批通道：默认拒绝（现状回归）。"""
        from agent_framework.guards import ToolGuards

        ctx = self._ctx()
        ToolGuards({"run_command": "ask"}).setup(ctx)

        decision = asyncio.run(ctx.emit_waterfall("tools/pre-execute", {
            "tool_name": "run_command",
            "args": {"command": "git log --oneline"},
        }))

        assert isinstance(decision, str)
        assert "默认拒绝" in decision

    def test_disabled_switch_keeps_behavior(self):
        """readonly 开关关闭（不挂插件）：ask 行为与现状完全一致。"""
        from agent_framework.guards import ToolGuards

        ctx = self._ctx()
        asked = []

        def approver(payload):
            asked.append(payload)
            return True

        ctx.set_service("approval", approver)
        ToolGuards({"run_command": "ask"}).setup(ctx)

        decision = asyncio.run(ctx.emit_waterfall("tools/pre-execute", {
            "tool_name": "run_command",
            "args": {"command": "git log --oneline -5"},
        }))

        assert isinstance(decision, dict)
        assert len(asked) == 1                      # 没有只读免审，审批照常