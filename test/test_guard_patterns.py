"""B1 参数级 Tool(pattern) 守卫规则测试。

对齐 plan 验收：
- ``run_command(git log *)`` 放行 ``git log -5``、拒绝 ``git logx``（词边界）
- deny 规则优先于 allow 规则
- 旧格式规则（纯工具名）行为不变
"""
import asyncio

from agent_framework import Context
from agent_framework.guards import ToolGuards


def fire(ctx, tool_name="run_command", args=None):
    return asyncio.run(ctx.emit_waterfall("tools/pre-execute", {
        "call_id": "c1", "tool_name": tool_name, "args": args or {},
    }))


def make_ctx(rules):
    ctx = Context()
    ToolGuards(rules).setup(ctx)
    return ctx


class TestPatternMatching:
    def test_prefix_wildcard_allows_matched(self):
        """git log * 放行 git log -5（参数级 allow 压过工具名级 ask）。"""
        ctx = make_ctx({
            "run_command": "ask",
            "run_command(git log *)": "allow",
        })

        decision = fire(ctx, args={"command": "git log -5"})

        assert isinstance(decision, dict)          # 放行，且没走审批

    def test_word_boundary_rejects_logx(self):
        """词边界：git logx 不命中 git log *（不误放行拼写相近命令）。"""
        ctx = make_ctx({
            "run_command": "deny",
            "run_command(git log *)": "allow",
        })

        decision = fire(ctx, args={"command": "git logx"})

        assert isinstance(decision, str)           # 落回工具名级 deny
        assert "git logx" in decision or "run_command" in decision

    def test_exact_pattern(self):
        """无通配 = 精确匹配：git status 放行，git status -s 不放行。"""
        ctx = make_ctx({
            "run_command": "deny",
            "run_command(git status)": "allow",
        })

        assert isinstance(fire(ctx, args={"command": "git status"}), dict)
        assert isinstance(fire(ctx, args={"command": "git status -s"}), str)


class TestDenyPriority:
    def test_deny_exact_beats_allow_wildcard(self):
        """deny 精确 > allow 通配。"""
        ctx = make_ctx({
            "run_command(git *)": "allow",
            "run_command(git push)": "deny",
        })

        decision = fire(ctx, args={"command": "git push"})

        assert isinstance(decision, str)
        assert "git push" in decision               # 拒绝文案携带被命中的规则

    def test_deny_wildcard_beats_allow_exact(self):
        """deny 通配 > allow 精确。"""
        ctx = make_ctx({
            "run_command(git status)": "allow",
            "run_command(git *)": "deny",
        })

        decision = fire(ctx, args={"command": "git status"})

        assert isinstance(decision, str)

    def test_param_rule_beats_tool_level_rule(self):
        """参数级（更具体）压过工具名级：工具名 deny + 参数级 allow。"""
        ctx = make_ctx({
            "run_command": "deny",
            "run_command(git status)": "allow",
        })

        decision = fire(ctx, args={"command": "git status"})

        assert isinstance(decision, dict)          # 开口子生效

    def test_rejection_message_carries_rule(self):
        ctx = make_ctx({"run_command(git push *)": "deny"})

        decision = fire(ctx, args={"command": "git push origin main"})

        assert "run_command(git push *)" in decision


class TestPathSubject:
    def test_path_pattern_for_fs_tools(self):
        """fs 工具：pattern 匹配 path 字段（.env 精确保护）。"""
        ctx = make_ctx({
            "write_file(.env)": "deny",
            "write_file": "allow",
        })

        decision = fire(ctx, tool_name="write_file", args={"path": ".env", "content": "x"})

        assert isinstance(decision, str)
        assert ".env" in decision

    def test_path_pattern_exact_no_prefix(self):
        """路径精确匹配不带前缀语义：src/.env 不命中 .env 规则。"""
        ctx = make_ctx({
            "write_file(.env)": "deny",
            "write_file": "allow",
        })

        decision = fire(ctx, tool_name="write_file", args={"path": "src/.env", "content": "x"})

        assert isinstance(decision, dict)          # 未命中 deny，走工具名级 allow


class TestBackwardCompat:
    def test_tool_level_rules_unchanged(self):
        """旧格式（纯工具名）行为与现状一致：deny/ask/allow 语义不变。"""
        ctx = make_ctx({"run_command": "deny"})
        assert isinstance(fire(ctx, args={"command": "git log"}), str)

        ctx2 = make_ctx({"run_command": "allow"})
        assert isinstance(fire(ctx2, args={"command": "git log"}), dict)

    def test_unrelated_tool_not_matched(self):
        """参数级规则的工具名不匹配时不生效。"""
        ctx = make_ctx({"run_command(git *)": "deny"})

        decision = fire(ctx, tool_name="read_file", args={"path": "a.txt"})

        assert isinstance(decision, dict)          # read_file 无规则 → 默认放行
