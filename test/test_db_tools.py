"""db_tools 插件测试。

覆盖面：
- sql.py：方言引号 / 占位符转换 / where·order_by·标识符校验（防注入白名单）；
- permissions.py：模板自动生成 / default 只读兜底 / 未知操作 fail loud；
- sources.py：配置解析 / 坏配置 / :memory: 拒绝 / 密码环境变量缺失（先于驱动）；
- DbTools：sqlite 真库全 CRUD、权限拒绝、防全表改写、is_error 语义、生命周期。

mysql/pgsql 不打真服务器：方言差异全部由 sql.py 构造器单测覆盖，
连接层只测"环境变量缺失"等不依赖驱动的路径。
"""
import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from agent_framework import Context
from agent_framework.plugins.db_tools import DbTools, DbError
from agent_framework.plugins.db_tools.permissions import (
    Permissions,
    PermissionsError,
)
from agent_framework.plugins.db_tools.sql import (
    SqlBuildError,
    build_delete,
    build_insert,
    build_select,
    build_update,
    quote_ident,
    validate_order_by,
    validate_where,
)
from agent_framework.plugins.db_tools.sources import (
    SourceConfig,
    SourcesError,
    load_sources,
)
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


def _write(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    sources = _write(
        tmp_path / "db_sources.json",
        {"sources": {
            "ro": {"type": "sqlite", "path": "ro.db"},
            "rw": {"type": "sqlite", "path": "rw.db"},
        }},
    )
    permissions = _write(
        tmp_path / "db_permissions.json",
        {"version": 1, "default": ["select"],
         "sources": {"rw": ["select", "insert", "update", "delete"]}},
    )
    for db in ("ro.db", "rw.db"):
        conn = sqlite3.connect(str(workspace / db))
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INT)")
        conn.execute("CREATE TABLE logs (id INTEGER PRIMARY KEY, msg TEXT)")
        conn.commit()
        conn.close()

    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)

    plugin = DbTools(
        sources_file=sources,
        permissions_file=permissions,
        workspace=workspace,
    )
    dispose = plugin.setup(ctx)
    yield type("E", (), {
        "plugin": plugin, "ctx": ctx, "registry": registry,
        "workspace": workspace, "sources": sources, "permissions": permissions,
    })()
    dispose()


# ---------------------------------------------------------------------------
# sql.py 构造器（方言差异，纯函数）
# ---------------------------------------------------------------------------

def test_quote_ident_dialects():
    assert quote_ident("users", "mysql") == "`users`"
    assert quote_ident("users", "pgsql") == '"users"'
    assert quote_ident("public.users", "pgsql") == '"public"."users"'


@pytest.mark.parametrize("bad", ["", "user name", "users`", "1users", "a-b", "users; DROP"])
def test_quote_ident_rejects_injection(bad):
    with pytest.raises(SqlBuildError):
        quote_ident(bad, "sqlite")


@pytest.mark.parametrize("bad", ["", "id = 1; DROP TABLE users", "id = (SELECT 1)",
                                 "id = 1 -- comment", "id = 1 /* x */"])
def test_validate_where_rejects(bad):
    with pytest.raises(SqlBuildError):
        validate_where(bad)


def test_validate_where_accepts_simple():
    assert validate_where(" id > :min AND name = :n ") == "id > :min AND name = :n"


def test_validate_order_by():
    assert validate_order_by("age DESC, name") == "age DESC, name"
    with pytest.raises(SqlBuildError):
        validate_order_by("age; DROP")
    with pytest.raises(SqlBuildError):
        validate_order_by("age RANDOM")


def test_build_select_dialects():
    sql, params = build_select("sqlite", "users", ["id"], "id > :m", {"m": 1}, "id DESC", 10)
    assert sql == 'SELECT "id" FROM "users" WHERE id > :m ORDER BY id DESC LIMIT 10'
    assert params == {"m": 1}

    sql, params = build_select("mysql", "users", None, "", None, "", 5)
    assert sql == "SELECT * FROM `users` LIMIT 5"

    sql, _ = build_select("pgsql", "public.users", ["id"], "id > :m", {"m": 1}, "", 10)
    assert "%(m)s" in sql and '"public"."users"' in sql


def test_build_insert_update_delete():
    sql, rows = build_insert("sqlite", "users", [{"id": 1, "name": "a"}])
    assert sql == 'INSERT INTO "users" ("id", "name") VALUES (:id, :name)'
    assert rows == [{"id": 1, "name": "a"}]

    # 字段不一致拒绝
    with pytest.raises(SqlBuildError):
        build_insert("sqlite", "users", [{"id": 1}, {"id": 2, "name": "x"}])

    # set 与 where 撞名：前缀隔离
    sql, params = build_update("sqlite", "users", {"age": 9}, "age > :age", {"age": 1})
    assert "__set_age" in sql and ":__set_age" in sql
    assert params == {"__set_age": 9, "age": 1}

    with pytest.raises(SqlBuildError):  # update 的 where 必填
        build_update("sqlite", "users", {"age": 9}, "", None)

    sql, params = build_delete("pgsql", "users", "id = :i", {"i": 3})
    assert sql == 'DELETE FROM "users" WHERE id = %(i)s'
    with pytest.raises(SqlBuildError):  # delete 的 where 必填
        build_delete("sqlite", "users", "", None)


# ---------------------------------------------------------------------------
# permissions.py
# ---------------------------------------------------------------------------

def test_permissions_template_autocreate(tmp_path):
    path = tmp_path / "db_permissions.json"
    perms = Permissions.load(path)
    assert path.is_file()
    assert perms.allows("any_source", "select") is True
    assert perms.allows("any_source", "insert") is False  # 只读兜底
    assert perms.denied_message("any_source", "insert")


def test_permissions_source_overrides_default(tmp_path):
    path = _write(tmp_path / "db_permissions.json", {
        "version": 1, "default": ["select"],
        "sources": {"prod": ["select"], "dev": ["select", "insert", "update", "delete"]},
    })
    perms = Permissions.load(path)
    assert perms.allows("prod", "insert") is False
    assert perms.allows("dev", "insert") is True
    assert perms.allowed_operations("unknown") == ("select",)


def test_permissions_rejects_unknown_operation(tmp_path):
    path = _write(tmp_path / "db_permissions.json", {"default": ["read"]})
    with pytest.raises(PermissionsError, match="未知操作"):
        Permissions.load(path)


def test_permissions_rejects_bad_json(tmp_path):
    path = tmp_path / "db_permissions.json"
    path.write_text("not-json", encoding="utf-8")
    with pytest.raises(PermissionsError):
        Permissions.load(path)


# ---------------------------------------------------------------------------
# sources.py
# ---------------------------------------------------------------------------

def test_load_sources_ok(tmp_path):
    path = _write(tmp_path / "db_sources.json", {"sources": {
        "s": {"type": "sqlite", "path": "a.db"},
        "p": {"type": "pgsql", "host": "h", "port": 5432,
              "database": "d", "user": "u", "password_env": "P"},
    }})
    sources = load_sources(path, tmp_path)
    assert sources["s"].path == tmp_path / "a.db"
    assert sources["p"].password_env == "P"


def test_load_sources_fail_paths(tmp_path):
    with pytest.raises(SourcesError):  # 文件不存在
        load_sources(tmp_path / "nope.json", tmp_path)
    with pytest.raises(SourcesError):  # 空 sources
        load_sources(_write(tmp_path / "a.json", {"sources": {}}), tmp_path)
    with pytest.raises(SourcesError):  # 未知 type
        load_sources(_write(tmp_path / "b.json",
                            {"sources": {"x": {"type": "oracle"}}}), tmp_path)
    with pytest.raises(SourcesError):  # :memory: 拒绝
        load_sources(_write(tmp_path / "c.json",
                            {"sources": {"x": {"type": "sqlite", "path": ":memory:"}}}),
                     tmp_path)
    with pytest.raises(SourcesError):  # 缺必填字段
        load_sources(_write(tmp_path / "d.json",
                            {"sources": {"x": {"type": "mysql", "database": "d"}}}),
                     tmp_path)


def test_password_env_checked_before_driver(tmp_path, monkeypatch):
    """密码环境变量缺失时先于驱动 import 报错（错误信息落在用户配置上）。"""
    monkeypatch.delenv("PG_PWD_TEST", raising=False)
    source = SourceConfig.from_dict(
        "pg", {"type": "pgsql", "database": "d", "user": "u",
               "password_env": "PG_PWD_TEST"}, tmp_path,
    )
    with pytest.raises(SourcesError, match="PG_PWD_TEST"):
        source.connect()


def test_sqlite_connect_creates_missing_dir(tmp_path):
    source = SourceConfig.from_dict(
        "s", {"type": "sqlite", "path": "sub/dir/app.db"}, tmp_path
    )
    conn = source.connect()
    conn.close()
    assert (tmp_path / "sub" / "dir" / "app.db").exists()


# ---------------------------------------------------------------------------
# DbTools：sqlite 真库全 CRUD
# ---------------------------------------------------------------------------

def test_full_crud_roundtrip(env):
    p = env.plugin
    # 增（批量）
    out = run(p.db_insert({"source": "rw", "table": "users", "rows": [
        {"id": 1, "name": "alice", "age": 30},
        {"id": 2, "name": "bob", "age": 25},
    ]}))
    assert out == {"source": "rw", "table": "users", "inserted": 2}

    # 查（列裁剪 + 条件 + 排序）
    out = run(p.db_select({
        "source": "rw", "table": "users", "columns": ["name", "age"],
        "where": "age > :min", "where_params": {"min": 20},
        "order_by": "age DESC", "limit": 10,
    }))
    assert out["columns"] == ["name", "age"]
    assert out["rows"] == [["alice", 30], ["bob", 25]]
    assert out["row_count"] == 2 and out["truncated"] is False

    # 改
    out = run(p.db_update({"source": "rw", "table": "users", "set": {"age": 26},
                           "where": "name = :n", "where_params": {"n": "bob"}}))
    assert out["updated"] == 1

    # 删
    out = run(p.db_delete({"source": "rw", "table": "users",
                           "where": "id = :id", "where_params": {"id": 2}}))
    assert out["deleted"] == 1

    out = run(p.db_select({"source": "rw", "table": "users"}))
    assert out["rows"] == [[1, "alice", 30]]


def test_metadata_tools(env):
    out = run(env.plugin.db_list_tables({"source": "rw"}))
    assert set(out["tables"]) == {"users", "logs"}

    out = run(env.plugin.db_describe_table({"source": "rw", "table": "users"}))
    cols = {c["name"]: c for c in out["columns"]}
    assert cols["id"]["pk"] is True
    assert cols["name"]["type"] == "TEXT"


def test_permission_denied_by_default_readonly(env):
    # ro 数据源只配了 default（select）——写操作被拒
    with pytest.raises(DbError, match="权限拒绝"):
        run(env.plugin.db_insert({"source": "ro", "table": "users",
                                   "rows": [{"id": 9, "name": "x", "age": 1}]}))
    # 读操作放行
    out = run(env.plugin.db_select({"source": "ro", "table": "users"}))
    assert out["row_count"] == 0


def test_where_required_for_write(env):
    with pytest.raises(DbError, match="防全表"):
        run(env.plugin.db_update({"source": "rw", "table": "users", "set": {"age": 1}}))
    with pytest.raises(DbError, match="防全表"):
        run(env.plugin.db_delete({"source": "rw", "table": "users"}))


def test_unknown_source_and_permissions_introspection(env):
    with pytest.raises(DbError, match="未知数据源"):
        run(env.plugin.db_select({"source": "nope", "table": "users"}))

    out = run(env.plugin.db_permissions({}))
    assert {s["name"] for s in out["sources"]} == {"ro", "rw"}
    assert out["permissions"]["sources"]["rw"] == ["select", "insert", "update", "delete"]


def test_business_errors_are_is_error_via_registry(env):
    """业务失败（权限拒绝）经 ToolRegistry 兜底转 is_error 结果（回灌模型不炸 loop）。"""
    result = run(env.registry.execute_tool(
        "db_insert", "c1",
        {"source": "ro", "table": "users", "rows": [{"id": 1, "name": "x", "age": 1}]},
    ))
    assert result.is_error is True
    assert "权限拒绝" in str(result.result)


def test_select_truncation(env):
    """SQL LIMIT 是显式约束（不打截断标）；fetchmany 超过 max_rows 才打标。"""
    for i in range(15):
        run(env.plugin.db_insert({"source": "rw", "table": "users", "rows": [
            {"id": i, "name": f"n{i}", "age": i}]}))

    # 默认实例：limit 10 < max_rows 1000 → 不打标
    out = run(env.plugin.db_select({"source": "rw", "table": "users", "limit": 10}))
    assert out["row_count"] == 10 and out["truncated"] is False

    # 小 max_rows 实例：limit 100 > max_rows 8 → 取 8 行并打标
    tight = DbTools(sources_file=env.sources, permissions_file=env.permissions,
                    workspace=env.workspace, max_rows=8)
    out = run(tight.db_select({"source": "rw", "table": "users", "limit": 100}))
    assert out["row_count"] == 8 and out["truncated"] is True


# ---------------------------------------------------------------------------
# 构造期 fail loud
# ---------------------------------------------------------------------------

def test_construction_fails_on_bad_sources(tmp_path):
    bad = tmp_path / "missing.json"
    with pytest.raises(SourcesError):
        DbTools(sources_file=bad, workspace=tmp_path)


def test_construction_fails_on_unknown_permission_source(tmp_path):
    """权限文件配置了数据源文件里不存在的名字：拼写错误当场暴露。"""
    sources = _write(tmp_path / "db_sources.json", {
        "sources": {"a": {"type": "sqlite", "path": "a.db"}}})
    permissions = _write(tmp_path / "db_permissions.json", {
        "default": ["select"], "sources": {"b": ["select"]}})  # b 不存在
    with pytest.raises(PermissionsError, match="未知数据源"):
        DbTools(sources_file=sources, permissions_file=permissions,
                workspace=tmp_path)
