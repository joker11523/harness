"""SQL 构造器：方言差异全部集中在本文件，其余层只见统一参数。

## 为什么需要这一层

权限白名单要求"操作类型"在执行前就确定（例如"只能查"）——所以工具层
**只提供结构化 CRUD**，语句由本模块从受校验的部件构造，不做任意 SQL 透传。
这同时把注入面收窄到两点，且都有确定性防线：

1. **标识符**（表名/列名/schema）：白名单正则校验 + 方言引号包裹；
2. **值**：一律参数绑定（named placeholder），绝不字符串拼接。

## 三种方言的统一约定

- 标识符引号：mysql 用反引号 `` `t` ``，pgsql/sqlite 用双引号 `` "t" ``；
  pgsql 支持 ``schema.table`` 点分形式，逐段校验后分别包裹。
- 占位符：模型统一写 ``:name`` 风格（如 ``id = :id``），本模块按方言转换——
  sqlite 原生 ``:name``，mysql(pymysql)/pgsql(psycopg2) 转 ``%(name)s``。
- LIMIT：三方语法一致 ``LIMIT n``。
"""
from __future__ import annotations

import re
from typing import Any

# 合法标识符：字母/下划线开头，后跟字母数字下划线（够覆盖常规命名，
# 拒绝空串、引号、空格、运算符、unicode 混入等一切注入尝试）
_IDENTIFIER_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")
# :name 风格占位符（不匹配 ::x 转义或冒号后紧跟非标识符的情况）
_NAMED_PLACEHOLDER_RE = re.compile(r"(?<![:\w]):([A-Za-z_][A-Za-z0-9_]*)")

DIALECTS = ("sqlite", "mysql", "pgsql")


class SqlBuildError(Exception):
    """SQL 构造的业务失败：非法标识符/非法 where/非法排序等，转 is_error 结果。"""


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def quote_ident(name: str, dialect: str) -> str:
    """校验并按方言包裹标识符；支持 pgsql 的 schema.table 点分形式。"""
    if dialect not in DIALECTS:
        raise SqlBuildError(f"未知方言: {dialect!r}（可选: {', '.join(DIALECTS)}）")
    parts = str(name).split(".")
    for part in parts:
        if not _IDENTIFIER_RE.match(part):
            raise SqlBuildError(
                f"非法标识符: {name!r}——只允许 字母/下划线开头 + 字母数字下划线"
                "（防注入白名单）；如需特殊名，请在数据源侧改名"
            )
    if dialect == "mysql":
        return ".".join(f"`{p}`" for p in parts)
    return ".".join(f'"{p}"' for p in parts)


def _convert_placeholders(fragment: str, dialect: str) -> str:
    """:name → 方言命名占位符（sqlite 原生；mysql/pgsql 为 %(name)s）。"""
    if dialect == "sqlite":
        return fragment

    def _repl(match: re.Match) -> str:
        return f"%({match.group(1)})s"

    return _NAMED_PLACEHOLDER_RE.sub(_repl, fragment)


def validate_where(where: str) -> str:
    """where 片段校验：只许简单条件表达式，禁止改写面。

    禁止项（确定性规则，fail loud）：
    - 分号（多语句）、行注释 ``--`` / 块注释 ``/* */``；
    - 嵌套查询（``select``）与写操作关键词——子查询结果集不可控，
      且语义上 CRUD 工具的 where 不该再发起查询。
    """
    text = str(where).strip()
    if not text:
        raise SqlBuildError("where 不能为空（全表 update/delete 危险，被拒绝）")
    lowered = text.lower()
    forbidden = (";", "--", "/*", "*/", "select", "insert", "update", "delete", "drop", "alter", "create")
    for token in forbidden:
        if token in lowered:
            raise SqlBuildError(
                f"where 含被禁止的成分 {token!r}（分号/注释/嵌套查询/写关键词均不允许），"
                "请用简单条件 + 命名占位符，如: id = :id"
            )
    return text


def validate_order_by(order_by: str) -> str:
    """排序子句校验：形如 ``col ASC, col2 DESC``，逐列白名单校验。"""
    clauses = []
    for raw in str(order_by).split(","):
        parts = raw.strip().split()
        if not parts:
            raise SqlBuildError(f"非法排序子句: {order_by!r}")
        col = parts[0]
        if len(parts) > 2:
            raise SqlBuildError(f"非法排序子句: {raw!r}——只允许 列名 [ASC|DESC]")
        if len(parts) == 2 and parts[1].upper() not in ("ASC", "DESC"):
            raise SqlBuildError(f"非法排序方向: {parts[1]!r}（只允许 ASC/DESC）")
        if not _IDENTIFIER_RE.match(col):
            raise SqlBuildError(f"非法排序列名: {col!r}")
        clauses.append(f"{col} {parts[1].upper()}" if len(parts) == 2 else col)
    return ", ".join(clauses)


# ---------------------------------------------------------------------------
# 语句构造（统一返回 (sql, params)；params 一律 dict / list[dict]）
# ---------------------------------------------------------------------------

def build_select(
    dialect: str,
    table: str,
    columns: list[str] | None,
    where: str,
    where_params: dict | None,
    order_by: str,
    limit: int,
) -> tuple[str, dict]:
    cols_sql = (
        ", ".join(quote_ident(c, dialect) for c in columns)
        if columns
        else "*"
    )
    sql = f"SELECT {cols_sql} FROM {quote_ident(table, dialect)}"
    params: dict[str, Any] = {}
    if where:
        sql += f" WHERE {_convert_placeholders(validate_where(where), dialect)}"
        params = dict(where_params or {})
    if order_by:
        sql += f" ORDER BY {validate_order_by(order_by)}"
    sql += f" LIMIT {int(limit)}"
    return sql, params


def build_insert(
    dialect: str, table: str, rows: list[dict]
) -> tuple[str, list[dict]]:
    if not rows:
        raise SqlBuildError("rows 不能为空")
    first_keys = list(rows[0].keys())
    if not first_keys:
        raise SqlBuildError("插入行的字段不能为空")
    for i, row in enumerate(rows):
        if list(row.keys()) != first_keys:
            raise SqlBuildError(
                f"批量插入的所有行必须字段一致（第 {i + 1} 行与首行不同）"
            )

    cols_sql = ", ".join(quote_ident(c, dialect) for c in first_keys)
    # 占位符名直接复用列名（列名已通过白名单校验，无注入面）
    placeholders_sql = ", ".join(
        _convert_placeholders(f":{c}", dialect) for c in first_keys
    )
    sql = (
        f"INSERT INTO {quote_ident(table, dialect)} ({cols_sql}) "
        f"VALUES ({placeholders_sql})"
    )
    # 标准化每行参数：只取声明列（多余键直接拒绝，防静默丢数据）
    param_rows = []
    for row in rows:
        param_rows.append({c: row[c] for c in first_keys})
    return sql, param_rows


def build_update(
    dialect: str,
    table: str,
    set_values: dict,
    where: str,
    where_params: dict | None,
) -> tuple[str, dict]:
    if not set_values:
        raise SqlBuildError("set 不能为空")
    where_checked = validate_where(where)  # where 必填：防全表更新
    # set 值与 where 值可能撞名（如同列出现在两处）——set 参数统一加前缀隔离
    set_items = []
    params: dict[str, Any] = {}
    for col, value in set_values.items():
        ph = f"__set_{col}"
        set_items.append(f"{quote_ident(col, dialect)} = {_convert_placeholders(f':{ph}', dialect)}")
        params[ph] = value
    for name, value in (where_params or {}).items():
        params[str(name)] = value
    sql = (
        f"UPDATE {quote_ident(table, dialect)} SET {', '.join(set_items)} "
        f"WHERE {_convert_placeholders(where_checked, dialect)}"
    )
    return sql, params


def build_delete(
    dialect: str, table: str, where: str, where_params: dict | None
) -> tuple[str, dict]:
    where_checked = validate_where(where)  # where 必填：防全表删除
    sql = (
        f"DELETE FROM {quote_ident(table, dialect)} "
        f"WHERE {_convert_placeholders(where_checked, dialect)}"
    )
    return sql, dict(where_params or {})


# ---------------------------------------------------------------------------
# 元数据查询（三方言各写各的，无拼接面：表名走参数绑定或白名单引号）
# ---------------------------------------------------------------------------

def build_list_tables(dialect: str) -> tuple[str, dict]:
    if dialect == "sqlite":
        return ("SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name", {})
    if dialect == "mysql":
        return (
            "SELECT table_name AS name FROM information_schema.tables "
            "WHERE table_schema = DATABASE() AND table_type = 'BASE TABLE' "
            "ORDER BY table_name",
            {},
        )
    return (
        "SELECT table_name AS name FROM information_schema.tables "
        "WHERE table_schema = CURRENT_SCHEMA() AND table_type = 'BASE TABLE' "
        "ORDER BY table_name",
        {},
    )


def build_describe_table(dialect: str, table: str) -> tuple[str, dict]:
    if dialect == "sqlite":
        # PRAGMA 不接受参数绑定，表名走 quote_ident（白名单校验后包裹）
        return f"PRAGMA table_info({quote_ident(table, 'sqlite')})", {}
    if dialect == "mysql":
        sql = (
            "SELECT column_name, data_type, is_nullable, column_key "
            "FROM information_schema.columns "
            "WHERE table_schema = DATABASE() AND table_name = %(__table)s "
            "ORDER BY ordinal_position"
        )
        return sql, {"__table": table}
    sql = (
        "SELECT column_name, data_type, is_nullable, column_default "
        "FROM information_schema.columns "
        "WHERE table_schema = CURRENT_SCHEMA() AND table_name = %(__table)s "
        "ORDER BY ordinal_position"
    )
    return sql, {"__table": table}


__all__ = [
    "DIALECTS",
    "SqlBuildError",
    "quote_ident",
    "validate_where",
    "validate_order_by",
    "build_select",
    "build_insert",
    "build_update",
    "build_delete",
    "build_list_tables",
    "build_describe_table",
]
