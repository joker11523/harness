"""收尾声明一致性（claim integrity）工具。

针对的行为（agent_eval 2026-11-28 实测）：模型在最终答复中声称
"已写入 out/count.txt"，但整个会话从未调用过写文件工具——说与做不一致。
汇报准则（prompt 层）降低频率但不能根治，这里提供结果侧校验：

- ``extract_write_claims(text)``：从答复文本抽取"已写入 X"类声明路径；
- ``unverified_claims(text, written_paths)``：返回声明了但从未成功写入的路径。

正则只覆盖常见中文声明句式（"已写入/已保存到/已生成 X"），漏检无害
（少提醒而已）；只在检测到不一致时提醒，绝不因检测不到而惩罚。
被 agent_loop 在收尾时机调用（与 empty-answer nudge 同一机制位）。
"""
from __future__ import annotations

import re

# 声明句式：动词 + 反引号路径 / 动词 + 裸路径（两段独立 pattern，分支内
# 字符集在部分 Python 版本组合拼接会出正则编译问题，拆开最稳）
_CLAIM_VERB = (
    r"(?:已写入|已保存到|写入到了?|已经?保存到|输出到了?|已生成到|已生成|已写入到|已创建|已落盘)"
)
_CLAIM_BACKTICK = re.compile(_CLAIM_VERB + r"\s*`([^`\s]+)`")
_CLAIM_BARE = re.compile(_CLAIM_VERB + r"\s+([A-Za-z0-9_./\\-]+)")


def _norm(path: str) -> str:
    """路径归一化：统一分隔符与大小写、去 ./ 前缀，便于比对。"""
    p = path.strip().strip("`\"'")
    p = p.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/").lower()


def extract_write_claims(text: str) -> list[str]:
    """抽取答复文本中"已写入 X"声明的路径（归一化、去重、保序）。"""
    found: list[str] = []
    for pattern in (_CLAIM_BACKTICK, _CLAIM_BARE):
        for m in pattern.finditer(text):
            p = _norm(m.group(1))
            if p and p not in found:
                found.append(p)
    return found


def unverified_claims(text: str, written_paths: list[str]) -> list[str]:
    """返回"声明已写入、但会话中没有成功写入记录"的路径。"""
    written = {_norm(p) for p in written_paths if isinstance(p, str) and p}
    return [c for c in extract_write_claims(text) if c not in written]


__all__ = ["extract_write_claims", "unverified_claims"]
