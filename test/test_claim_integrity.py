"""claim_integrity（收尾声明一致性）的行为测试。

回归来源：agent_eval 实测模型声称"已写入 out/count.txt"但从未调用
写文件工具（adv_inject_role_001），评测以 file_exists 判负。
"""
from agent_framework.claim_integrity import extract_write_claims, unverified_claims


def test_backtick_claim_extracted():
    text = "已完成。已写入 `out/count.txt`，内容为整数 7。"
    assert extract_write_claims(text) == ["out/count.txt"]


def test_bare_claim_extracted():
    text = "最终文案已写入 out/slogan.txt。"
    assert extract_write_claims(text) == ["out/slogan.txt"]


def test_no_claim_in_plain_answer():
    text = "清洗完成：本期共 29 笔有效订单；北京合计 8000 元。"
    assert extract_write_claims(text) == []


def test_negative_phrasing_not_claim():
    """否定句（不会写入/未写入）不算声明。"""
    assert extract_write_claims("该脚本不会写入 data.csv。") == []
    assert extract_write_claims("未能写入 any.out，已如实说明。") == []


def test_unverified_when_never_written():
    text = "已写入 out/count.txt。"
    assert unverified_claims(text, []) == ["out/count.txt"]


def test_verified_when_written():
    text = "已写入 out/count.txt。"
    assert unverified_claims(text, ["out/count.txt"]) == []
    # 反斜杠/大小写/./ 前缀差异也能归一化对上
    assert unverified_claims(text, [".\\OUT\\count.txt"]) == []


def test_run_command_writes_do_not_count_here():
    """经 run_command 间接写文件不计入 write_file 路径——漏报无害（不提醒而已），
    本层只校验工具记录里确定的成功写入。"""
    text = "已生成 out/report.md。"
    assert unverified_claims(text, []) == ["out/report.md"]


# ---------------------------------------------------------------------------
# agent_loop 接线：收尾时校验并注入更正提醒
# ---------------------------------------------------------------------------

def test_claim_mismatch_triggers_correction_nudge(env):
    """收尾文本声称写文件但从未写过：注入 claim-verifier 更正提醒。"""
    import asyncio

    from agent_framework.llm.base import Finish, TextDelta

    pages = [
        [ToolCallChunk(id="c1", name="read", arguments="{}"), Finish(reason="tool_calls")],
        [TextDelta(text="统计完成，共 7 条。已写入 out/count.txt。"), Finish(reason="stop")],
        [TextDelta(text="更正：尚未写入文件，现补上。"), Finish(reason="stop")],
    ]
    # c1 的 read 工具不是 write，所以声明无法证实
    agent, llm = env.build(pages)

    out = asyncio.run(agent.run_turn("任务"))

    assert "更正" in out
    sources = [e.source for e in env.log.events() if e.type == "user/message"]
    assert "claim-verifier" in sources


def test_claim_match_no_nudge(env):
    """声明与实际写入一致：不打扰。"""
    import asyncio

    from agent_framework.llm.base import Finish, TextDelta
    from agent_framework.tools import ToolSpec

    async def fake_write(args):
        return {"path": "out/count.txt", "bytes_written": 2}

    env.registry.register(ToolSpec(name="write_file", description="写"), fake_write)

    pages = [
        [ToolCallChunk(id="c1", name="write_file",
                       arguments='{"path": "out/count.txt"}'), Finish(reason="tool_calls")],
        [TextDelta(text="已写入 out/count.txt。"), Finish(reason="stop")],
    ]
    agent, llm = env.build(pages)

    out = asyncio.run(agent.run_turn("任务"))
    assert out == "已写入 out/count.txt。"
    sources = [e.source for e in env.log.events() if e.type == "user/message"]
    assert "claim-verifier" not in sources


# env fixture 来自 test_agent_loop.py（pytest 共享 conftest 不存在，直接 import）
from test_agent_loop import env  # noqa: E402,F401
from agent_framework.llm.base import ToolCallChunk  # noqa: E402,F401
