"""权限白名单文件（db_permissions.json）：数据源 → 可执行操作。

## 契约

    {
      "version": 1,
      "_comment": "…（可选，解析时忽略未知顶层键）",
      "default": ["select"],          # 未单独配置的数据源的权限（缺省=只能查）
      "sources": {
        "local_sqlite": ["select", "insert", "update", "delete"],
        "prod_pgsql": ["select"]
      }
    }

规则（确定性、fail-safe）：
- 合法操作全集：``select`` / ``insert`` / ``update`` / ``delete``；
  ``db_list_tables`` / ``db_describe_table`` 是元数据查询，归 ``select``。
- ``sources`` 里没列的数据源 → 用 ``default``；``default`` 缺省 → ``["select"]``
  （只读兜底，宁可拒绝也不能多给）。
- 文件不存在 → 自动写一个只读模板再加载（开箱即用且默认安全）。
- 文件损坏 / 出现未知操作名 → fail loud（构造期抛错，插件不装载，
  绝不静默降级）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

VALID_OPERATIONS = ("select", "insert", "update", "delete")

_TEMPLATE = {
    "version": 1,
    "_comment": (
        "数据库操作权限白名单。合法操作: select / insert / update / delete"
        "（list_tables/describe_table 等元数据查询归 select）。"
        "default 是未在 sources 里单独配置的数据源的权限，缺省只能查；"
        "sources 里按数据源名（见 db_sources.json）逐个覆盖。"
    ),
    "default": ["select"],
    "sources": {},
}


class PermissionsError(Exception):
    """权限文件的业务失败：损坏/未知操作名等，转 is_error 或构造期抛出。"""


@dataclass(frozen=True)
class Permissions:
    """已解析的权限白名单（纯数据 + 查询方法，不做 IO）。"""

    default: tuple[str, ...]
    sources: dict[str, tuple[str, ...]]

    @classmethod
    def load(cls, path: str | Path) -> "Permissions":
        """读权限文件；不存在则先写模板再加载。"""
        file = Path(path)
        if not file.is_file():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(
                json.dumps(_TEMPLATE, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PermissionsError(f"权限文件无法解析: {file} ({exc})") from exc
        if not isinstance(data, dict):
            raise PermissionsError(f"权限文件必须是 JSON 对象: {file}")
        return cls(
            default=cls._parse_ops(data.get("default", ["select"]), "default", file),
            sources={
                str(name): cls._parse_ops(ops, f"sources.{name}", file)
                for name, ops in dict(data.get("sources", {})).items()
            },
        )

    @staticmethod
    def _parse_ops(raw, where: str, file: Path) -> tuple[str, ...]:
        if not isinstance(raw, list):
            raise PermissionsError(
                f"权限文件的 {where} 必须是操作名数组（如 [\"select\"]）: {file}"
            )
        ops: list[str] = []
        for item in raw:
            if not isinstance(item, str) or item not in VALID_OPERATIONS:
                raise PermissionsError(
                    f"权限文件 {where} 出现未知操作 {item!r}——"
                    f"合法操作: {', '.join(VALID_OPERATIONS)}: {file}"
                )
            ops.append(item)
        return tuple(ops)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def allowed_operations(self, source: str) -> tuple[str, ...]:
        """某数据源允许的操作（sources 覆盖 > default > 只读兜底）。"""
        return self.sources.get(source, self.default or ("select",))

    def allows(self, source: str, operation: str) -> bool:
        return operation in self.allowed_operations(source)

    def denied_message(self, source: str, operation: str) -> str:
        allowed = self.allowed_operations(source)
        return (
            f"权限拒绝: 数据源 {source!r} 不允许 {operation} 操作"
            f"（当前允许: {', '.join(allowed) or '无'}）——"
            "如需放开，请在权限文件中为该数据源补充该操作"
        )

    def describe(self) -> dict:
        """``db_permissions`` 工具的自省输出（模型先知道边界，减少无效调用）。"""
        return {
            "valid_operations": list(VALID_OPERATIONS),
            "default": list(self.default or ("select",)),
            "sources": {
                name: list(ops) for name, ops in self.sources.items()
            },
        }


__all__ = ["VALID_OPERATIONS", "Permissions", "PermissionsError"]
