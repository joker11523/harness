"""数据源配置（db_sources.json）+ 三库连接适配（sqlite / mysql / pgsql）。

## 契约

    {
      "sources": {
        "local_sqlite": {"type": "sqlite", "path": "app.db"},
        "dev_mysql":   {"type": "mysql", "host": "127.0.0.1", "port": 3306,
                        "database": "demo", "user": "demo",
                        "password_env": "DEV_MYSQL_PASSWORD"},
        "prod_pgsql":  {"type": "pgsql", "host": "127.0.0.1", "port": 5432,
                        "database": "app", "user": "app",
                        "password_env": "PROD_PG_PASSWORD"}
      }
    }

## 凭证不落盘

mysql/pgsql 的密码**只存环境变量名**（``password_env``），连接时才读取——
本文件可以安全提交版本库，泄漏面为零。sqlite 是文件库，无密码。

## 驱动按需延迟 import

- sqlite：标准库，始终可用；
- mysql：``pymysql``（纯 Python）；pgsql：``psycopg2``（``psycopg2-binary``）。
未安装驱动时，**用到该数据源才报错**（报错信息带安装命令），
不影响其他数据源与插件装载。

## 连接策略

每次操作开短连接、用完即关（agent 场景 QPS 极低，无状态最稳）：
``with source.connect() as conn:`` —— 上下文管理器负责 commit/rollback/close。
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_TYPES = ("sqlite", "mysql", "pgsql")

# 各方言的驱动模块名与安装提示
_DRIVER_INFO = {
    "mysql": ("pymysql", "pip install 'agent-framework[mysql]'"),
    "pgsql": ("psycopg2", "pip install 'agent-framework[pgsql]'"),
}


class SourcesError(Exception):
    """数据源配置的业务失败：坏配置/缺数据源/驱动缺失，转 is_error 结果。"""


@dataclass(frozen=True)
class SourceConfig:
    """一个数据源的连接定义（已解析、已校验）。"""

    name: str
    type: str
    # sqlite
    path: Path | None = None
    # mysql / pgsql
    host: str = ""
    port: int = 0
    database: str = ""
    user: str = ""
    password_env: str = ""

    @classmethod
    def from_dict(cls, name: str, data: dict, workspace: Path) -> "SourceConfig":
        if not isinstance(data, dict):
            raise SourcesError(f"数据源 {name!r} 的配置必须是 JSON 对象")
        stype = data.get("type")
        if stype not in VALID_TYPES:
            raise SourcesError(
                f"数据源 {name!r} 的 type 必须是 {', '.join(VALID_TYPES)}，实际: {stype!r}"
            )
        if stype == "sqlite":
            raw_path = data.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise SourcesError(f"sqlite 数据源 {name!r} 缺少 path")
            if raw_path.strip() == ":memory:":
                raise SourcesError(
                    f"sqlite 数据源 {name!r} 不支持 :memory:（短连接模式下每次操作都会重建空库），请用文件"
                )
            path = Path(raw_path)
            if not path.is_absolute():
                path = workspace / path
            return cls(name=name, type=stype, path=path)

        host = data.get("host", "127.0.0.1")
        port = int(data.get("port", 3306 if stype == "mysql" else 5432))
        database = data.get("database")
        user = data.get("user")
        password_env = data.get("password_env")
        for key, value in (("database", database), ("user", user), ("password_env", password_env)):
            if not isinstance(value, str) or not value.strip():
                raise SourcesError(f"{stype} 数据源 {name!r} 缺少必填字段 {key}")
        return cls(
            name=name,
            type=stype,
            host=str(host),
            port=port,
            database=database,
            user=user,
            password_env=password_env,
        )

    # ------------------------------------------------------------------
    # 连接
    # ------------------------------------------------------------------

    def connect(self):
        """建立数据库连接；坏配置/缺密码/缺驱动 fail loud。"""
        if self.type == "sqlite":
            assert self.path is not None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=10.0)
            conn.execute("PRAGMA foreign_keys = ON")
            return conn

        # 密码先于驱动 import 检查：错误信息永远落在"你的配置"上
        password = os.environ.get(self.password_env)
        if not password:
            raise SourcesError(
                f"数据源 {self.name!r} 的密码环境变量 {self.password_env} 未设置"
                f"（凭证不落盘：请在启动前设置该变量）"
            )
        module_name, install_hint = _DRIVER_INFO[self.type]
        try:
            if self.type == "mysql":
                import pymysql as driver
            else:
                import psycopg2 as driver
        except ImportError as exc:
            raise SourcesError(
                f"数据源 {self.name!r} 需要 {module_name} 驱动（未安装）。安装: {install_hint}"
            ) from exc

        try:
            if self.type == "mysql":
                return driver.connect(
                    host=self.host,
                    port=self.port,
                    user=self.user,
                    password=password,
                    database=self.database,
                    connect_timeout=10,
                )
            return driver.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=password,
                dbname=self.database,
                connect_timeout=10,
            )
        except Exception as exc:
            raise SourcesError(
                f"数据源 {self.name!r} 连接失败: {type(exc).__name__}: {exc}"
            ) from exc


def load_sources(path: str | Path, workspace: str | Path) -> dict[str, SourceConfig]:
    """读数据源文件；不存在/坏格式 fail loud（fail closed：不给静默空配置）。"""
    file = Path(path)
    if not file.is_file():
        raise SourcesError(f"数据源文件不存在: {file}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourcesError(f"数据源文件无法解析: {file} ({exc})") from exc
    raw = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise SourcesError(
            f"数据源文件必须含非空 sources 对象（每项一个数据源）: {file}"
        )
    workspace_path = Path(workspace)
    return {
        name: SourceConfig.from_dict(name, cfg, workspace_path)
        for name, cfg in raw.items()
    }


@contextmanager
def execute_with_conn(source: SourceConfig):
    """短连接执行上下文：进入建连，退出按异常与否 commit/rollback，最后关连接。"""
    conn = source.connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:  # pragma: no cover - 回滚失败不掩盖原异常
            pass
        raise
    finally:
        conn.close()


__all__ = [
    "VALID_TYPES",
    "SourcesError",
    "SourceConfig",
    "load_sources",
    "execute_with_conn",
]
