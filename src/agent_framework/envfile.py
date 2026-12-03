"""env 文件加载器：解析 / 注入 / 回收（零依赖、确定性、可回收）。

## 双层 env 约定

- **核心层**：项目根 ``.env``（LLM_API_KEY 等，框架级配置）；
- **插件层**：``workspace/plugin_env/<插件名>.env``（插件专属，如 PG 密码、
  embedding key）——插件解挂时连配置一起带走，核心不留垃圾。

## 语义（确定性规则）

1. **解析**（``parse_env_file``）：
   - ``KEY=VALUE`` 逐行；``#`` 注释与空行跳过；可选 ``export `` 前缀；
   - 值两端的成对单/双引号剥离；键值两端空白剥离；首个 ``=`` 切分
     （值里允许出现 ``=``，如 DSN）；
   - **utf-8-sig 读取**（兼容 BOM，Windows 记事本保存不再炸首键）；
   - 同键重复出现 → 后值覆盖前值（与 dotenv 惯例一致）；
   - 坏行（无 ``=`` 且非注释/空行）→ fail loud，报行号；
   - ``required=False``：文件缺失返回空 dict（默认路径未配置属正常）；
     ``required=True``：显式指定的文件缺失 → fail loud（拼错路径立即暴露）。
2. **注入**（``apply_env_vars``）：只注入 ``os.environ`` 里**不存在**的键，
   返回实际注入清单——已存在的环境变量优先，文件只补缺。
3. **回收**（``remove_env_vars``）：按清单幂等移除——插件 dispose 时只回收
   自己注入的键，外部环境零污染。

线程说明：parse/apply 是进程级操作，插件 setup/dispose 时机调用，
不在热路径上。
"""
from __future__ import annotations

import os
from pathlib import Path


class EnvFileError(Exception):
    """env 文件业务失败：坏行/显式路径缺失，转 is_error 或构造期抛出。"""


def parse_env_file(path: str | Path, *, required: bool = False) -> dict[str, str]:
    """解析 env 文件为 {KEY: VALUE}；缺文件按 required 决定放行或报错。"""
    file = Path(path)
    if not file.is_file():
        if required:
            raise EnvFileError(f"env 文件不存在: {file}")
        return {}
    try:
        # utf-8-sig：吞掉 BOM（Windows 记事本保存的文件首键不再带 \ufeff）
        raw = file.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise EnvFileError(f"env 文件无法读取: {file} ({exc})") from exc
    except UnicodeDecodeError as exc:
        raise EnvFileError(f"env 文件不是 UTF-8 编码: {file} ({exc})") from exc

    vars: dict[str, str] = {}
    for lineno, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].lstrip()
        if "=" not in stripped:
            raise EnvFileError(f"env 文件第 {lineno} 行不是 KEY=VALUE 格式: {file}")
        key, _, value = stripped.partition("=")
        key = key.strip()
        if not key:
            raise EnvFileError(f"env 文件第 {lineno} 行键名为空: {file}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        vars[key] = value  # 同键重复：后值覆盖前值（dotenv 惯例）
    return vars


def apply_env_vars(vars: dict[str, str]) -> list[str]:
    """注入 os.environ：只补缺，不覆盖已有变量；返回实际注入的键清单。"""
    injected: list[str] = []
    for key, value in vars.items():
        if key not in os.environ:
            os.environ[key] = value
            injected.append(key)
    return injected


def remove_env_vars(keys: list[str]) -> None:
    """按清单幂等回收注入的键（不存在的键静默跳过）。"""
    for key in keys:
        os.environ.pop(key, None)


def upsert_env_file(path: str | Path, key: str, value: str) -> Path:
    """把 KEY=VALUE 写进 env 文件（存在则原地替换该行，其余行/注释原样保留）。

    - 文件/父目录不存在则创建；
    - 只匹配首个**非注释**的 ``{key}=`` 行替换；找不到就追加到末尾；
    - 值不做引号包裹（写回的是原始值，读取端自行剥离引号）；
    - 用途：``/model add`` 把测通的 api-key 落进核心 .env，
      models.json 只留 ``api_key_env`` 指针，明文不再进配置文件。
    """
    file = Path(path)
    if not key.strip() or "=" in key:
        raise EnvFileError(f"非法 env 键名: {key!r}")
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.is_file():
        try:
            lines = file.read_text(encoding="utf-8-sig").splitlines()
        except OSError as exc:
            raise EnvFileError(f"env 文件无法读取: {file} ({exc})") from exc
    else:
        lines = []
    new_line = f"{key}={value}"
    replaced = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and stripped.split("=", 1)[0].strip() == key:
            lines[i] = new_line
            replaced = True
            break
    if not replaced:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(new_line)
    file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return file


__all__ = [
    "EnvFileError",
    "parse_env_file",
    "apply_env_vars",
    "remove_env_vars",
    "upsert_env_file",
]
