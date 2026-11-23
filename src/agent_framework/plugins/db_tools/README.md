# db_tools 数据库 CRUD 插件

支持 **sqlite / mysql / pgsql** 三种数据源的结构化增删改查，配 **权限白名单文件** 控制每个数据源可执行的操作（默认只能查）。

## 工具（7 个）

| 工具 | 权限要求 | 说明 |
|---|---|---|
| `db_select` | select | 查询（列裁剪 / 条件 / 排序 / 分页） |
| `db_list_tables` | select | 列表（元数据查询归 select） |
| `db_describe_table` | select | 看表结构 |
| `db_insert` | insert | 批量插入 |
| `db_update` | update | 按条件更新（where 必填，防全表改写） |
| `db_delete` | delete | 按条件删除（where 必填，防全表删除） |
| `db_permissions` | 无 | 自省：权限边界与可用数据源（调库前先看，减少被拒） |

## 安全模型（三层防线，确定性可审计）

1. **操作白名单**（`db_permissions.json`）：每次调用先查白名单，拒绝在 SQL 发出之前；**没有任意 SQL 工具**——语句类型必须静态可知，白名单才有意义。
2. **语句构造器**（`sql.py`）：标识符白名单正则校验 + 方言引号包裹；值一律参数绑定（模型统一写 `:name` 占位符，`sqlite` 原生、`mysql/pgsql` 自动转 `%(name)s`）；where 禁止分号 / 注释 / 子查询 / 写关键词。
3. **凭证不落盘**（`sources.py`）：mysql/pgsql 密码只存环境变量名（`password_env`），连接时读取；数据源文件可安全提交版本库。

## 配置文件（两份，均 JSON / UTF-8）

**数据源** `db_sources.json`（必传，不存在则插件不装载）：

```json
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
```

sqlite 的 `path` 相对 workspace；`:memory:` 不支持（短连接模式下每次操作都会重建空库）。

**权限白名单** `db_permissions.json`（缺省与数据源同目录；不存在自动生成只读模板）：

```json
{
  "version": 1,
  "default": ["select"],
  "sources": {
    "local_sqlite": ["select", "insert", "update", "delete"],
    "prod_pgsql": ["select"]
  }
}
```

- 合法操作：`select` / `insert` / `update` / `delete`（`db_list_tables` / `db_describe_table` 归 `select`）；
- `sources` 未列出的数据源 → 用 `default`；`default` 缺省 → `["select"]`（只读兜底，宁可拒绝不多给）；
- 坏文件 / 未知操作名 / 配置了不存在的数据源 → 构造期 fail loud，插件不装载。

## 驱动（按需安装）

```powershell
pip install "agent-framework[mysql]"   # pymysql
pip install "agent-framework[pgsql]"    # psycopg2-binary
```

sqlite 走标准库零依赖；驱动未装时仅对应数据源报错，不影响其他数据源。

## 用法

```python
from agent_framework.plugins.db_tools import DbTools

plugin = DbTools(sources_file="db_sources.json",
                permissions_file="db_permissions.json",
                workspace="./workspace")
dispose = plugin.setup(ctx)   # 注册 7 个工具；dispose() 整组撤销
```

CLI：`dshpy --db-sources <file> [--db-permissions <file>]`；或作为文件夹插件由 `--plugins-dir` 装载（`create_plugin(config)` 从 config 取 `db_sources_file` / `db_permissions_file` / `workspace`）。

## 结果约定

- `db_select`：`{"columns": [...], "rows": [[...]], "row_count": n, "truncated": bool}`（紧凑行列式，行值已 JSON 化：bytes→base64、datetime→isoformat、Decimal→float）
- `db_insert/update/delete`：`{"inserted"|"updated"|"deleted": n}`
- `db_describe_table`：`{"columns": [{"name", "type", "nullable", ...}]}`
- 一切业务失败（权限拒绝 / 未知数据源 / 非法参数 / 连接失败 / 执行报错）→ `DbError` → `is_error=True` 结果回灌模型。

## 目录约定

- `plugin.py`：插件实现 + `create_plugin` 工厂
- `sql.py`：SQL 构造器（方言差异全部收在此）
- `permissions.py`：权限白名单模型
- `sources.py`：数据源配置 + 连接适配
- `plugin.json`：清单
- `assets/`：可选前端/静态资源

> AI生成
