"""db_tools 插件：sqlite / mysql / pgsql 的结构化 CRUD + 权限白名单控制。

## 工具（7 个）

| 工具 | 权限要求 | 说明 |
|---|---|---|
| ``db_select``        | select | 查询（列裁剪/条件/排序/分页） |
| ``db_list_tables``   | select | 列表（元数据查询归 select） |
| ``db_describe_table``| select | 看表结构 |
| ``db_insert``        | insert | 批量插入 |
| ``db_update``        | update | 按条件更新（where 必填，防全表改写） |
| ``db_delete``        | delete | 按条件删除（where 必填，防全表删除） |
| ``db_permissions``   | 无     | 自省：当前权限边界与可用数据源 |

## 安全模型（三层防线，确定性可审计）

1. **操作白名单**：每个数据源在权限文件里配置允许的操作（默认只能查）；
   每次调用先查白名单，拒绝直接返回 is_error 结果，SQL 不会发到数据库。
2. **语句构造器**：只提供结构化 CRUD、不透传任意 SQL（否则操作类型无法
   静态判断，白名单失去意义）；标识符白名单校验 + 方言引号，值全参数绑定。
3. **凭证不落盘**：mysql/pgsql 密码只存环境变量名，连接时读取。

## 失败分级

- 业务失败（权限拒绝/未知数据源/非法参数/驱动缺失/连接失败/执行报错）
  抛 ``DbError`` → 由 ToolRegistry 兜底转 ``is_error=True`` 结果回灌模型；
- 框架错误照常上抛。

## 用法

    plugin = DbTools(sources_file=..., permissions_file=..., workspace=...)
    dispose = plugin.setup(ctx)   # 注册 7 个工具；dispose() 整组撤销

    # 或走文件夹插件工厂（--plugins-dir 外部装载）：
    def create_plugin(config) -> DbTools  # 从 config 取 db_sources_file / db_permissions_file / workspace
"""
from __future__ import annotations

import asyncio
import base64
import datetime
import decimal
from pathlib import Path
from typing import Any, Callable

from agent_framework.plugins.db_tools.permissions import (
    Permissions,
    PermissionsError,
)
from agent_framework.plugins.db_tools.sources import (
    SourceConfig,
    SourcesError,
    execute_with_conn,
    load_sources,
)
from agent_framework.plugins.db_tools.sql import (
    SqlBuildError,
    build_delete,
    build_describe_table,
    build_insert,
    build_list_tables,
    build_select,
    build_update,
)
from agent_framework.tools import ToolSpec


class DbError(Exception):
    """db 工具的业务失败：会转成 is_error 结果，不炸 agent-loop。"""


# 行值 → JSON 可序列化（bytes→base64、datetime→isoformat、Decimal→float）
def _jsonify_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"__bytes_b64__": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return float(value)
    return value


class DbTools:
    """数据库 CRUD 插件：数据源表 + 权限白名单 + 方言构造器。"""

    name = "db_tools"
    version = "0.1.0"

    def __init__(
        self,
        *,
        sources_file: str | Path,
        permissions_file: str | Path | None = None,
        workspace: str | Path = ".",
        default_limit: int = 100,
        max_limit: int = 1000,
        max_rows: int = 1000,
    ) -> None:
        self.workspace = Path(workspace)
        self.default_limit = default_limit
        self.max_limit = max_limit
        self.max_rows = max_rows
        # 构造期校验（fail loud）：坏配置不装载，绝不静默降级
        try:
            self._sources: dict[str, SourceConfig] = load_sources(
                sources_file, self.workspace
            )
        except SourcesError:
            raise
        # 权限文件缺省：与数据源文件同目录；不存在则自动生成只读模板
        perm_path = (
            Path(permissions_file)
            if permissions_file
            else Path(sources_file).parent / "db_permissions.json"
        )
        self._permissions = Permissions.load(perm_path)
        # 权限文件里配置了、但数据源文件里不存在的名字 → 提前暴露（拼写错误立即发现）
        unknown = set(self._permissions.sources) - set(self._sources)
        if unknown:
            raise PermissionsError(
                f"权限文件配置了未知数据源 {sorted(unknown)}——"
                f"请在 db_sources.json 里补充，或修正权限文件里的名字"
            )

    # ------------------------------------------------------------------
    # 插件入口
    # ------------------------------------------------------------------

    def setup(self, ctx) -> Callable[[], None]:
        registry = ctx.get_service("tools")
        disposers = [
            registry.register(self._spec_select(), self.db_select),
            registry.register(self._spec_insert(), self.db_insert),
            registry.register(self._spec_update(), self.db_update),
            registry.register(self._spec_delete(), self.db_delete),
            registry.register(self._spec_list_tables(), self.db_list_tables),
            registry.register(self._spec_describe_table(), self.db_describe_table),
            registry.register(self._spec_permissions(), self.db_permissions),
        ]

        def dispose() -> None:
            for disposer in reversed(disposers):  # LIFO
                disposer()

        return dispose

    # ------------------------------------------------------------------
    # 工具实现（签名统一为 async fn(args) -> 可 JSON 化结果）
    # ------------------------------------------------------------------

    async def db_select(self, args: dict) -> dict:
        source = self._source(args)
        self._authorize(source, "select")
        table = self._require_str(args, "table")
        columns = args.get("columns") or []
        if not isinstance(columns, list):
            raise DbError("columns 必须是字符串数组")
        where = args.get("where", "")
        where_params = args.get("where_params") or {}
        order_by = args.get("order_by", "")
        limit = self._limit(args.get("limit", self.default_limit))

        sql, params = build_select(
            source.type, table, columns, str(where), where_params, str(order_by), limit
        )

        def op(cursor):
            cursor.execute(sql, params)
            columns_out = [d[0] for d in (cursor.description or [])]
            rows = cursor.fetchmany(self.max_rows)
            truncated = bool(cursor.fetchone())
            return rows, columns_out, truncated

        rows, columns_out, truncated = await self._with_conn(source, op)
        return {
            "source": source.name,
            "table": table,
            "columns": columns_out,
            "rows": [[_jsonify_value(v) for v in row] for row in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }

    async def db_insert(self, args: dict) -> dict:
        source = self._source(args)
        self._authorize(source, "insert")
        table = self._require_str(args, "table")
        rows = args.get("rows")
        if not isinstance(rows, list) or not rows:
            raise DbError("rows 必须是非空数组，每项是 {列名: 值}")
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not row:
                raise DbError(f"rows[{i}] 必须是非空对象")
        sql, param_rows = build_insert(source.type, table, rows)
        param_rows = [
            {k: _jsonify_value(v) for k, v in row.items()} for row in param_rows
        ]

        def op(cursor):
            cursor.executemany(sql, param_rows)
            return int(cursor.rowcount or 0)

        inserted = await self._with_conn(source, op)
        return {"source": source.name, "table": table, "inserted": inserted}

    async def db_update(self, args: dict) -> dict:
        source = self._source(args)
        self._authorize(source, "update")
        table = self._require_str(args, "table")
        set_values = args.get("set")
        if not isinstance(set_values, dict) or not set_values:
            raise DbError("set 必须是非空对象 {列名: 新值}")
        where = self._require_str(args, "where", "update 必须带 where（防全表更新）")
        where_params = args.get("where_params") or {}
        sql, params = build_update(
            source.type, table, set_values, where, where_params
        )
        params = {k: _jsonify_value(v) for k, v in params.items()}

        def op(cursor):
            cursor.execute(sql, params)
            return int(cursor.rowcount or 0)

        updated = await self._with_conn(source, op)
        return {"source": source.name, "table": table, "updated": updated}

    async def db_delete(self, args: dict) -> dict:
        source = self._source(args)
        self._authorize(source, "delete")
        table = self._require_str(args, "table")
        where = self._require_str(args, "where", "delete 必须带 where（防全表删除）")
        where_params = args.get("where_params") or {}
        sql, params = build_delete(source.type, table, where, where_params)
        params = {k: _jsonify_value(v) for k, v in params.items()}

        def op(cursor):
            cursor.execute(sql, params)
            return int(cursor.rowcount or 0)

        deleted = await self._with_conn(source, op)
        return {"source": source.name, "table": table, "deleted": deleted}

    async def db_list_tables(self, args: dict) -> dict:
        source = self._source(args)
        self._authorize(source, "select")  # 元数据查询归 select 权限
        sql, params = build_list_tables(source.type)

        def op(cursor):
            cursor.execute(sql, params)
            return cursor.fetchmany(self.max_rows)

        rows = await self._with_conn(source, op)
        return {"source": source.name, "tables": [row[0] for row in rows]}

    async def db_describe_table(self, args: dict) -> dict:
        source = self._source(args)
        self._authorize(source, "select")  # 元数据查询归 select 权限
        table = self._require_str(args, "table")
        sql, params = build_describe_table(source.type, table)

        def op(cursor):
            cursor.execute(sql, params)
            return cursor.fetchall()

        rows = await self._with_conn(source, op)
        return {
            "source": source.name,
            "table": table,
            "columns": self._normalize_describe(source.type, rows),
        }

    async def db_permissions(self, args: dict) -> dict:
        """自省：不触库、不查权限（读的是装载期已解析的内存配置）。"""
        return {
            "sources": [
                {"name": s.name, "type": s.type} for s in self._sources.values()
            ],
            "operations": ["select", "insert", "update", "delete"],
            "note": "list_tables/describe_table 属于元数据查询，归 select 权限",
            "permissions": self._permissions.describe(),
        }

    # ------------------------------------------------------------------
    # 内部：权限 / 数据源 / 执行
    # ------------------------------------------------------------------

    def _source(self, args: dict) -> SourceConfig:
        name = self._require_str(args, "source")
        source = self._sources.get(name)
        if source is None:
            known = ", ".join(sorted(self._sources)) or "（无）"
            raise DbError(f"未知数据源 {name!r}（已配置: {known}）")
        return source

    def _authorize(self, source: SourceConfig, operation: str) -> None:
        if not self._permissions.allows(source.name, operation):
            raise DbError(self._permissions.denied_message(source.name, operation))

    async def _with_conn(self, source: SourceConfig, op: Callable) -> Any:
        """短连接执行（放线程池，避免慢查询阻塞事件循环）。

        op(cursor) 闭包携带 sql/params；这里只管连接、线程调度、异常分级——
        业务失败（DbError/构造/配置）原样上抛，其余执行层错误统一包 DbError。
        """
        def _sync() -> Any:
            with execute_with_conn(source) as conn:
                # sqlite3.Cursor 不支持 with（上下文管理器），pymysql/psycopg2 支持——
                # 统一显式管理，兼容三方
                cursor = conn.cursor()
                try:
                    return op(cursor)
                finally:
                    close = getattr(cursor, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass

        try:
            return await asyncio.to_thread(_sync)
        except (DbError, SqlBuildError, SourcesError):
            raise
        except Exception as exc:
            raise DbError(
                f"数据源 {source.name!r} 执行失败: {type(exc).__name__}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # 小工具
    # ------------------------------------------------------------------

    @staticmethod
    def _require_str(args: dict, key: str, message: str = "") -> str:
        value = args.get(key)
        if not isinstance(value, str) or not value.strip():
            raise DbError(message or f"缺少参数 {key}")
        return value

    def _limit(self, raw: Any) -> int:
        try:
            limit = int(raw)
        except (TypeError, ValueError):
            raise DbError(f"limit 必须是整数，实际: {raw!r}") from None
        if limit < 1:
            raise DbError("limit 必须 >= 1")
        return min(limit, self.max_limit)

    @staticmethod
    def _normalize_describe(dialect: str, rows: list) -> list[dict]:
        """各方言的 describe 行 → 统一 {name, type, nullable} 结构。"""
        columns: list[dict] = []
        for row in rows:
            if dialect == "sqlite":
                # (cid, name, type, notnull, dflt_value, pk)
                columns.append({
                    "name": row[1],
                    "type": row[2],
                    "nullable": not row[3],
                    "pk": bool(row[5]),
                })
            elif dialect == "mysql":
                # (column_name, data_type, is_nullable, column_key)
                columns.append({
                    "name": row[0],
                    "type": row[1],
                    "nullable": row[2] == "YES",
                    "key": row[3],
                })
            else:  # pgsql (column_name, data_type, is_nullable, column_default)
                columns.append({
                    "name": row[0],
                    "type": row[1],
                    "nullable": row[2] == "YES",
                    "default": _jsonify_value(row[3]),
                })
        return columns

    # ------------------------------------------------------------------
    # 工具声明（给模型看的 schema）
    # ------------------------------------------------------------------

    @staticmethod
    def _spec_select() -> ToolSpec:
        return ToolSpec(
            name="db_select",
            description=(
                "查数据库表。where 用命名占位符（如 'id > :min'），值放 where_params"
                "（如 {'min': 3}）。默认返回最多 100 行；columns 留空返回全部列。"
                "需先了解表结构可用 db_describe_table。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "数据源名（见 db_sources.json，可用 db_permissions 查询）"},
                    "table": {"type": "string", "description": "表名（pgsql 可用 schema.table）"},
                    "columns": {"type": "array", "items": {"type": "string"}, "description": "返回列，留空=全部"},
                    "where": {"type": "string", "description": "条件（简单表达式，禁止子查询/注释），如 'id > :min'"},
                    "where_params": {"type": "object", "description": "条件占位符的值，如 {'min': 3}"},
                    "order_by": {"type": "string", "description": "排序，如 'id DESC' 或 'a ASC, b DESC'"},
                    "limit": {"type": "integer", "description": "最多返回行数，默认 100"},
                },
                "required": ["source", "table"],
            },
        )

    @staticmethod
    def _spec_insert() -> ToolSpec:
        return ToolSpec(
            name="db_insert",
            description="向表批量插入行。rows 每项是 {列名: 值}，所有行必须字段一致。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "数据源名"},
                    "table": {"type": "string", "description": "表名"},
                    "rows": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "要插入的行，如 [{'name': 'a', 'age': 1}]",
                    },
                },
                "required": ["source", "table", "rows"],
            },
        )

    @staticmethod
    def _spec_update() -> ToolSpec:
        return ToolSpec(
            name="db_update",
            description=(
                "按条件更新。set 是 {列名: 新值}；where 必填（防全表更新），"
                "占位符写法同 db_select。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "数据源名"},
                    "table": {"type": "string", "description": "表名"},
                    "set": {"type": "object", "description": "要更新的列与新值，如 {'age': 2}"},
                    "where": {"type": "string", "description": "条件（必填），如 'id = :id'"},
                    "where_params": {"type": "object", "description": "条件占位符的值"},
                },
                "required": ["source", "table", "set", "where"],
            },
        )

    @staticmethod
    def _spec_delete() -> ToolSpec:
        return ToolSpec(
            name="db_delete",
            description="按条件删除。where 必填（防全表删除），占位符写法同 db_select。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "数据源名"},
                    "table": {"type": "string", "description": "表名"},
                    "where": {"type": "string", "description": "条件（必填），如 'id = :id'"},
                    "where_params": {"type": "object", "description": "条件占位符的值"},
                },
                "required": ["source", "table", "where"],
            },
        )

    @staticmethod
    def _spec_list_tables() -> ToolSpec:
        return ToolSpec(
            name="db_list_tables",
            description="列出数据源里的所有表（归 select 权限）。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "数据源名"},
                },
                "required": ["source"],
            },
        )

    @staticmethod
    def _spec_describe_table() -> ToolSpec:
        return ToolSpec(
            name="db_describe_table",
            description="查看表结构（列名/类型/可空），写 SQL 前先看这个（归 select 权限）。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "数据源名"},
                    "table": {"type": "string", "description": "表名"},
                },
                "required": ["source", "table"],
            },
        )

    @staticmethod
    def _spec_permissions() -> ToolSpec:
        return ToolSpec(
            name="db_permissions",
            description="查看数据库工具的权限边界与已配置的数据源（调库前先看，避免被拒）。",
            parameters={"type": "object", "properties": {}},
        )


def create_plugin(config: dict) -> DbTools:
    """文件夹插件工厂：从宿主 config 取路径。

    config 约定（缺省值落 workspace）：
    - ``workspace``：工作区根（相对路径基准）
    - ``db_sources_file``：数据源配置（必传，无缺省时取 workspace/db_sources.json）
    - ``db_permissions_file``：权限白名单（缺省取数据源同目录 db_permissions.json）
    """
    workspace = Path(config.get("workspace", "."))
    sources_file = config.get("db_sources_file") or workspace / "db_sources.json"
    return DbTools(
        sources_file=sources_file,
        permissions_file=config.get("db_permissions_file"),
        workspace=workspace,
    )
