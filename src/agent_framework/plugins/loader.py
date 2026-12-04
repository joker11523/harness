"""文件夹插件装载器：从插件目录发现并装载插件。

## 为什么插件是文件夹（对齐开源生态）

单 py 文件能表达的东西太少。GitHub 上主流插件生态（VSCode 扩展、opencode、
Chromium 扩展、Claude skills）都是"一个插件一个目录"，目录里至少有：

- 清单（manifest）：元数据 + 声明工具/资源，宿主据此展示与调度；
- 入口：实现插件协议的代码；
- 附属资源：README、拆分的实现模块、前端显示资源（assets/）等。

文件夹化的收益：
- **可保存**：插件自成一个单元，拷贝/分享就是拷目录；
- **可迭代**：实现可以拆多模块、放文档、放前端资源，不用挤一个文件；
- **可扩展**：将来做 Web 前端时，assets/ 里放 HTML/JS 渲染组件即可，
  宿主读清单就能登记，不需要改装载协议。

## 目录契约

    <plugins_root>/<plugin_name>/
    ├── plugin.json    # 清单（必须有）
    ├── plugin.py      # 入口（默认名，清单里可改 entry）
    ├── README.md      # 说明文档（推荐）
    └── assets/        # 前端/静态资源（可选，登记进 manifest.assets）

## plugin.json 契约

    {
      "name": "fs_tools",          # 必填：插件唯一标识（建议与目录名一致）
      "version": "0.1.0",         # 必填
      "description": "一句话说明",  # 必填
      "entry": "plugin.py",       # 可选：入口文件名，默认 plugin.py
      "enabled": true,             # 可选：开关，默认 true；false 则整目录跳过
      "author": "harness",         # 可选
      "tools": ["read_file"],      # 可选：工具名清单（展示用，不做装载校验）
      "assets": [                  # 可选：前端/静态资源声明
        {"name": "panel", "path": "assets/panel.html", "type": "text/html"}
      ]
    }

## 入口的三种形态（按优先级解析）

1. 模块级 ``create_plugin(config: dict) -> Plugin`` 工厂——**外部插件推荐**，
   需要构造参数（workspace 等）的插件用它，参数全部从 config 里取；
2. 模块级 ``PLUGIN`` 实例——写死的单例；
3. 模块里第一个满足 Plugin 协议的类（有 name/version 类属性 + 可调 setup）——
   自动无参实例化；构造需要参数的类请改用形态 1。

## 安全声明

装载插件 = 执行插件代码（与 pip install 一样级别的信任决策）。
``--plugins-dir`` 只应指向你信任来源的插件目录。
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_framework.plugins.protocol import Plugin

MANIFEST_FILENAME = "plugin.json"
DEFAULT_ENTRY = "plugin.py"

# ---------------------------------------------------------------------------
# 内置默认清单（无 plugins.json 时的兜底，顺序即守卫链/装载顺序）
# ---------------------------------------------------------------------------

DEFAULT_MANIFEST: dict[str, dict] = {
    "injection_guards":     {"enabled": True},
    "readonly_guards":      {"enabled": True},
    "tool_guards":          {"enabled": True},
    "fs_tools":             {"enabled": True},
    "shell_tools":          {"enabled": True},
    "web_tools":            {"enabled": True},
    "memory":               {"enabled": True},
    "rag_tools":            {"enabled": True},
    "monotonic_guards":     {"enabled": True},
    "repeat_tool_reminder": {"enabled": True},
    "budget_reminder":      {"enabled": True},
    "mcp":                  {"enabled": False},
    "memory_core":          {"enabled": False},
    "skill_tools":          {"enabled": False},
    "db_tools":             {"enabled": False},
}

# 已加载的入口模块缓存：插件目录绝对路径 -> module（避免重复 import 与副作用二次执行）
_module_cache: dict[str, Any] = {}


class PluginLoaderError(Exception):
    """装载失败：清单缺失/损坏、入口无法解析等。"""


@dataclass
class PluginManifest:
    """plugin.json 的强类型形态（未声明字段走默认值，向前兼容）。"""

    name: str
    version: str
    description: str
    source_dir: Path
    entry: str = DEFAULT_ENTRY
    enabled: bool = True
    author: str = ""
    tools: list[str] = field(default_factory=list)
    assets: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls, plugin_dir: str | Path) -> "PluginManifest":
        """读并校验目录里的 plugin.json；损坏/缺字段 fail loud。"""
        plugin_dir = Path(plugin_dir).resolve()
        manifest_path = plugin_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise PluginLoaderError(f"缺少清单: {manifest_path}")
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PluginLoaderError(f"清单无法解析: {manifest_path} ({exc})") from exc
        if not isinstance(data, dict):
            raise PluginLoaderError(f"清单必须是 JSON 对象: {manifest_path}")

        name = data.get("name")
        version = data.get("version")
        description = data.get("description", "")
        if not isinstance(name, str) or not name.strip():
            raise PluginLoaderError(f"清单缺必填字段 name: {manifest_path}")
        if not isinstance(version, str) or not version.strip():
            raise PluginLoaderError(f"清单缺必填字段 version: {manifest_path}")
        entry = data.get("entry", DEFAULT_ENTRY)
        if not isinstance(entry, str) or not entry.strip():
            raise PluginLoaderError(f"清单 entry 必须是字符串: {manifest_path}")

        tools = [str(t) for t in data.get("tools", []) if isinstance(t, str)]
        assets = [a for a in data.get("assets", []) if isinstance(a, dict)]

        return cls(
            name=name.strip(),
            version=version.strip(),
            description=str(description),
            source_dir=plugin_dir,
            entry=entry.strip(),
            enabled=bool(data.get("enabled", True)),
            author=str(data.get("author", "")),
            tools=tools,
            assets=assets,
        )


@dataclass
class LoadedPlugin:
    """一次成功装载的结果：清单 + 插件对象（交给 PluginHost.mount 用）。"""

    manifest: PluginManifest
    plugin: Plugin

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<LoadedPlugin {self.manifest.name}@{self.manifest.version}>"


# ---------------------------------------------------------------------------
# 发现
# ---------------------------------------------------------------------------

def discover_plugins(root: str | Path) -> list[PluginManifest]:
    """扫描 root 下所有插件，返回清单列表。

    两种形态：
    - 文件夹插件：``<name>/plugin.json``（清单必填）
    - 平铺文件插件：``<name>.py``（自动合成清单：name=stem，version=0.0.0）

    - 坏清单 fail loud（一个插件坏不掩盖，直接抛错让使用者知道）；
    - ``enabled=false`` 的目录仍被返回（调用方据此显示"已禁用"，方便排障）。
    """
    root = Path(root)
    if not root.is_dir():
        raise PluginLoaderError(f"插件目录不存在: {root}")
    manifests: list[PluginManifest] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / MANIFEST_FILENAME).is_file():
            manifests.append(PluginManifest.load(child))
        elif child.is_file() and child.suffix == ".py" and child.stem not in ("__init__",):
            # 平铺文件插件：内容预检（长得像插件才收——有 setup/create_plugin/PLUGIN），
            # 普通脚本（如随手放的工具脚本）不误入候选
            try:
                text = child.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not ("def setup" in text or "create_plugin" in text or "PLUGIN" in text):
                continue
            # 平铺文件插件：合成清单（name=stem）
            manifests.append(PluginManifest(
                name=child.stem,
                version="0.0.0",
                description="平铺插件（自动发现）",
                source_dir=root,
                entry=child.name,
            ))
    return manifests


# ---------------------------------------------------------------------------
# 装载
# ---------------------------------------------------------------------------

def _load_entry_module(manifest: PluginManifest) -> Any:
    """按文件路径加载入口模块（带缓存）；重复装载同一目录只执行一次模块级代码。"""
    entry_path = manifest.source_dir / manifest.entry
    if not entry_path.is_file():
        raise PluginLoaderError(f"入口文件不存在: {entry_path}")

    cache_key = str(entry_path).lower()  # Windows 大小写不敏感
    if cache_key in _module_cache:
        return _module_cache[cache_key]

    # 模块名全局唯一：目录名 + 内容指纹，防止不同插件目录同名互相顶掉
    digest = hashlib.md5(str(manifest.source_dir).encode("utf-8")).hexdigest()[:8]
    module_name = f"agent_framework_plugins_ext_{manifest.name}_{digest}"
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, entry_path)
    if spec is None or spec.loader is None:
        raise PluginLoaderError(f"无法为入口建立 import spec: {entry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise PluginLoaderError(f"入口模块执行失败: {entry_path} ({exc})") from exc

    _module_cache[cache_key] = module
    return module


def _looks_like_plugin_class(obj: Any, *, module_name: str) -> bool:
    """类形态判定：定义于入口模块 + 有 name/version 类属性 + setup 可调。"""
    return (
        inspect.isclass(obj)
        and getattr(obj, "__module__", "") == module_name
        and isinstance(getattr(obj, "name", None), str)
        and isinstance(getattr(obj, "version", None), str)
        and callable(getattr(obj, "setup", None))
    )


def _resolve_plugin_object(module: Any, config: dict) -> Plugin:
    """从入口模块解析插件对象：create_plugin 工厂 → PLUGIN 实例 → 协议类实例化。"""
    # 形态 1：工厂（外部插件推荐——构造参数从 config 取）
    factory = getattr(module, "create_plugin", None)
    if callable(factory):
        plugin = factory(config)
        if plugin is None:
            raise PluginLoaderError(
                "create_plugin() 返回 None；无法构造插件对象"
            )
        return plugin

    # 形态 2：单例实例
    instance = getattr(module, "PLUGIN", None)
    if (
        instance is not None
        and hasattr(instance, "name")
        and hasattr(instance, "version")
        and callable(getattr(instance, "setup", None))
    ):
        return instance

    # 形态 3：第一个满足协议的类，无参实例化
    module_name = getattr(module, "__name__", "")
    classes = [
        obj
        for _, obj in inspect.getmembers(module)
        if _looks_like_plugin_class(obj, module_name=module_name)
    ]
    if not classes:
        raise PluginLoaderError(
            "入口模块里找不到可装载的插件对象。"
            "支持三种形态（按优先级）：模块级 create_plugin(config) 工厂、"
            "模块级 PLUGIN 实例、满足 Plugin 协议的类（无参可实例化）。"
        )
    cls = classes[0]
    try:
        plugin = cls()
    except TypeError as exc:
        raise PluginLoaderError(
            f"插件类 {cls.__name__} 需要构造参数，请改用 create_plugin(config) "
            f"工厂形态（config 由宿主传入）：{exc}"
        ) from exc
    return plugin


def load_plugin(plugin_dir_or_manifest: "str | Path | PluginManifest", config: dict | None = None) -> LoadedPlugin:
    """装载一个插件：读清单 → 加载入口 → 解析插件对象。

    参数既可以是插件目录路径（内部读 plugin.json），也可以是
    已解析的 PluginManifest（如平铺插件由 discover 合成，无实体清单文件）。

    ``config`` 是宿主注入给插件工厂的运行配置（workspace / sessions_dir 等），
    插件自行取用需要的字段；内置/无参插件忽略它。
    """
    if isinstance(plugin_dir_or_manifest, PluginManifest):
        manifest = plugin_dir_or_manifest
    else:
        manifest = PluginManifest.load(plugin_dir_or_manifest)
    module = _load_entry_module(manifest)
    plugin = _resolve_plugin_object(module, config or {})
    return LoadedPlugin(manifest=manifest, plugin=plugin)


def load_plugins(
    root: str | Path, config: dict | None = None
) -> tuple[list[LoadedPlugin], list[tuple[str, str]]]:
    """批量装载目录下所有 enabled 插件。

    返回 (成功列表, [(插件名, 失败原因), ...])：
    - 坏清单直接抛错（目录本身坏了）；
    - 单个插件入口解析失败不炸整批——记进失败列表，其余继续装。
    """
    loaded: list[LoadedPlugin] = []
    failed: list[tuple[str, str]] = []
    for manifest in discover_plugins(root):
        if not manifest.enabled:
            continue
        try:
            loaded.append(load_plugin(manifest, config))
        except PluginLoaderError as exc:
            failed.append((manifest.name, str(exc)))
    return loaded, failed


def manifest_skip_set(manifest: dict | None) -> set[str]:
    """集中清单 → 应跳过硬编码挂载的插件名集合（enabled=false 的那些）。"""
    entries = (manifest or {}).get("plugins") or {}
    return {
        name
        for name, entry in entries.items()
        if isinstance(entry, dict) and not entry.get("enabled", True)
    }


def compose_plugins_config(
    file_manifest: dict | None,
    *,
    workspace: str,
    skills_dirs: list[str] | None = None,
    mcp_config_file: str | None = None,
    db_sources_file: str | None = None,
    db_permissions_file: str | None = None,
    web_search: bool = True,
) -> dict[str, dict]:
    """三步合成最终插件配置：内置默认 → plugins.json 覆盖 → CLI 参数注入/剔除。

    返回 ``{插件名: {"enabled": bool, "config": {...}}}``（dict 顺序即装载顺序），
    直接交给 ``load_manifest_plugins(plugins_dir, {"plugins": <返回值>})``。

    CLI 参数是运行时事实，优先级最高：
    - workspace 强制注入 fs/shell 的 root；
    - web_search=False → web_tools 移除（参数优先于清单）；
    - skills_dirs 为空 → skill_tools 移除；
    - mcp_config_file 未提供 → mcp 移除；
    - db_sources_file 未提供 → db_tools 移除。
    """
    merged = {name: dict(entry) for name, entry in DEFAULT_MANIFEST.items()}

    for name, entry in ((file_manifest or {}).get("plugins") or {}).items():
        if not isinstance(entry, dict):
            continue
        if name in merged:
            merged[name]["enabled"] = entry.get("enabled", merged[name]["enabled"])
            config = dict(merged[name].get("config") or {})
            config.update(entry.get("config") or {})
            merged[name]["config"] = config
        else:
            merged[name] = dict(entry)          # 清单里的新插件（默认之外）

    def _inject(name: str, **config) -> None:
        entry = merged.setdefault(name, {"enabled": True})
        entry["enabled"] = True
        merged_config = dict(entry.get("config") or {})
        merged_config.update(config)
        entry["config"] = merged_config

    _inject("fs_tools", root=workspace)
    _inject("shell_tools", root=workspace)

    if not web_search:
        merged.pop("web_tools", None)

    def _keep_or_inject(
        name: str,
        cli_value: str | list[str] | None,
        required_key: str,
        **inject_kwargs,
    ) -> None:
        """CLI 参数缺失时：清单 enabled 且 config 自带必要字段 → 用清单值保留；
        两者都缺 → 移除（真的装不了）。CLI 参数永远优先于清单 config。"""
        if cli_value:
            _inject(name, **inject_kwargs)
            return
        entry = merged.get(name) or {}
        if entry.get("enabled") and (entry.get("config") or {}).get(required_key):
            _inject(name, **(entry.get("config") or {}))
            return
        merged.pop(name, None)

    _keep_or_inject("skill_tools", skills_dirs, "skills_dirs", skills_dirs=list(skills_dirs or []))
    _keep_or_inject("mcp", mcp_config_file, "servers_path", servers_path=mcp_config_file)
    _keep_or_inject(
        "db_tools", db_sources_file, "db_sources_file",
        db_sources_file=db_sources_file,
        db_permissions_file=db_permissions_file,
        workspace=workspace,
    )
    return merged


def load_manifest_plugins(
    plugins_dir: str | Path,
    manifest: dict | None,
    global_config: dict | None = None,
) -> tuple[list[LoadedPlugin], list[str], list[tuple[str, str]]]:
    """集中清单（plugins.json）驱动装载——"改一个布尔启停插件"的实现。

    契约::

        {"plugins": {
            "fs_tools":  {"enabled": true,  "config": {"root": "workspace"}},
            "memory":    {"enabled": true,  "config": {"backend": "jsonl",
                                                     "store": "memory/mem.jsonl"}},
            "tool_guards": {"enabled": false}
        }}

    - ``enabled=true`` 且插件目录存在 → 装载（config = 全局 config 逐项覆盖 per-plugin config）；
    - ``enabled=false`` → 跳过（skipped 列表，供 CLI 显示"已禁用"）；
    - 清单里**未列出**的插件不装载（显式管理，不让 discovery 全自动上）；
    - 清单列了但插件目录不存在 → fail loud（错名防护，防止配置写错静默失效）。

    返回 (mounted, skipped, failed)。
    """
    entries = (manifest or {}).get("plugins") or {}
    by_name = {m.name: m for m in discover_plugins(plugins_dir)}

    mounted: list[LoadedPlugin] = []
    skipped: list[str] = []
    failed: list[tuple[str, str]] = []

    for name, entry in entries.items():
        if name not in by_name:
            raise PluginLoaderError(
                f"plugins.json 里的插件 {name!r} 在 {plugins_dir} 中不存在"
                "（检查插件名拼写/目录是否在 plugins 目录下）"
            )
        if not isinstance(entry, dict):
            raise PluginLoaderError(f"plugins.json 里 {name!r} 的条目必须是 JSON 对象")
        if not entry.get("enabled", True):
            skipped.append(name)
            continue
        config = {**(global_config or {}), **(entry.get("config") or {})}
        try:
            mounted.append(load_plugin(by_name[name], config))
        except Exception as exc:  # 工厂/入口任何失败都隔离进 failed，不炸整批
            failed.append((name, f"{type(exc).__name__}: {exc}"))
    return mounted, skipped, failed


__all__ = [
    "MANIFEST_FILENAME",
    "DEFAULT_ENTRY",
    "PluginLoaderError",
    "PluginManifest",
    "LoadedPlugin",
    "discover_plugins",
    "load_plugin",
    "load_plugins",
    "manifest_skip_set",
    "load_manifest_plugins",
]
