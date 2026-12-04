"""plugins/loader.py 的插件文件夹装载测试。

验证目标：
- plugin.json 清单解析（必填校验、坏文件 fail loud）；
- 目录发现（无清单目录跳过）；
- 入口三种形态：create_plugin 工厂 / PLUGIN 实例 / 协议类自动实例化；
- enabled=false 跳过、单插件失败不炸整批；
- 内置插件包内 9 份清单全部合法；
- 装载结果可交给 PluginHost 正常 mount/unmount。
"""
import json
from pathlib import Path

import pytest

from agent_framework.context import Context
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.loader import (
    PluginLoaderError,
    PluginManifest,
    discover_plugins,
    load_plugin,
    load_plugins,
)
from agent_framework.tools import ToolRegistry, ToolSpec

BUILTIN_PLUGINS_DIR = Path(__file__).resolve().parents[1] / "src" / "agent_framework" / "plugins"
BUILTIN_NAMES = [
    "fs_tools", "shell_tools", "web_tools", "mcp",
    "memory_core", "memory", "monotonic_guards", "repeat_tool_reminder",
    "skill_tools", "db_tools", "rag_tools", "budget_reminder", "tool_guards",
]


def _make_plugin_dir(root: Path, name: str, entry_code: str,
                     manifest_extra: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    manifest = {"name": name, "version": "0.1.0", "description": f"测试插件 {name}"}
    if manifest_extra:
        manifest.update(manifest_extra)
    (d / "plugin.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    (d / "plugin.py").write_text(entry_code, encoding="utf-8")
    return d


FACTORY_CODE = '''
"""工厂形态：构造参数从 config 取（外部插件推荐）。"""
from agent_framework.tools import ToolSpec


class FactoryTool:
    name = "factory_demo"
    version = "0.1.0"

    def __init__(self, workspace):
        self.workspace = workspace

    async def run(self, args):
        return {"ok": True}

    def setup(self, ctx):
        registry = ctx.get_service("tools")
        spec = ToolSpec(name="demo_tool", description="演示工具",
                        parameters={"type": "object"})
        return registry.register(spec, self.run)


def create_plugin(config):
    return FactoryTool(config["workspace"])
'''

INSTANCE_CODE = '''
"""单例形态：模块级 PLUGIN 实例。"""


class _Demo:
    name = "instance_demo"
    version = "0.2.0"

    def setup(self, ctx):
        return lambda: None


PLUGIN = _Demo()
'''

CLASS_CODE = '''
"""类形态：满足 Plugin 协议的类，自动无参实例化。"""


class ClassDemo:
    name = "class_demo"
    version = "0.3.0"

    def setup(self, ctx):
        return lambda: None
'''

NEEDS_ARGS_CODE = '''
class NeedsArgs:
    name = "needs_args"
    version = "0.1.0"

    def __init__(self, workspace):
        self.workspace = workspace

    def setup(self, ctx):
        return lambda: None
'''

NOTHING_CODE = '''
X = 1
'''


# ---------------------------------------------------------------------------
# 清单
# ---------------------------------------------------------------------------

def test_manifest_load_ok(tmp_path):
    d = _make_plugin_dir(tmp_path, "demo", FACTORY_CODE)
    m = PluginManifest.load(d)
    assert m.name == "demo"
    assert m.version == "0.1.0"
    assert m.enabled is True
    assert m.entry == "plugin.py"
    assert m.source_dir == d.resolve()


def test_manifest_missing_required_fields(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "plugin.json").write_text('{"name": "x"}', encoding="utf-8")
    with pytest.raises(PluginLoaderError):
        PluginManifest.load(d)

    (d / "plugin.json").write_text("not json at all", encoding="utf-8")
    with pytest.raises(PluginLoaderError):
        PluginManifest.load(d)


def test_manifest_file_missing(tmp_path):
    with pytest.raises(PluginLoaderError):
        PluginManifest.load(tmp_path)


# ---------------------------------------------------------------------------
# 发现
# ---------------------------------------------------------------------------

def test_discover_skips_dirs_without_manifest(tmp_path):
    _make_plugin_dir(tmp_path, "alpha", CLASS_CODE)
    _make_plugin_dir(tmp_path, "beta", CLASS_CODE)
    (tmp_path / "not_a_plugin").mkdir()          # 无清单 → 跳过
    (tmp_path / "loose_file.py").write_text("x=1", encoding="utf-8")
    names = [m.name for m in discover_plugins(tmp_path)]
    assert names == ["alpha", "beta"]


def test_discover_missing_root(tmp_path):
    with pytest.raises(PluginLoaderError):
        discover_plugins(tmp_path / "nope")


# ---------------------------------------------------------------------------
# 三种入口形态
# ---------------------------------------------------------------------------

def test_load_factory_takes_config(tmp_path):
    d = _make_plugin_dir(tmp_path, "factory_demo", FACTORY_CODE)
    loaded = load_plugin(d, {"workspace": "WS"})
    assert loaded.manifest.name == "factory_demo"
    assert loaded.plugin.workspace == "WS"
    assert loaded.plugin.name == "factory_demo"


def test_load_plugin_instance(tmp_path):
    d = _make_plugin_dir(tmp_path, "instance_demo", INSTANCE_CODE)
    loaded = load_plugin(d)
    assert loaded.plugin.name == "instance_demo"
    assert loaded.plugin.version == "0.2.0"


def test_load_plugin_class(tmp_path):
    d = _make_plugin_dir(tmp_path, "class_demo", CLASS_CODE)
    loaded = load_plugin(d)
    assert loaded.plugin.name == "class_demo"
    assert loaded.plugin.version == "0.3.0"


def test_load_class_needing_args_fails_loud(tmp_path):
    """需要构造参数的类必须走 create_plugin 工厂——直接报错并给指引。"""
    d = _make_plugin_dir(tmp_path, "needs_args", NEEDS_ARGS_CODE)
    with pytest.raises(PluginLoaderError, match="create_plugin"):
        load_plugin(d)


def test_load_nothing_resolvable(tmp_path):
    d = _make_plugin_dir(tmp_path, "nothing", NOTHING_CODE)
    with pytest.raises(PluginLoaderError, match="三种形态"):
        load_plugin(d)


def test_load_missing_entry(tmp_path):
    d = _make_plugin_dir(tmp_path, "demo", CLASS_CODE)
    (d / "plugin.py").unlink()
    with pytest.raises(PluginLoaderError, match="入口文件不存在"):
        load_plugin(d)


# ---------------------------------------------------------------------------
# 批量装载
# ---------------------------------------------------------------------------

def test_load_plugins_enabled_switch(tmp_path):
    _make_plugin_dir(tmp_path, "on", CLASS_CODE)
    _make_plugin_dir(tmp_path, "off", CLASS_CODE, {"enabled": False})
    loaded, failed = load_plugins(tmp_path)
    assert [l.manifest.name for l in loaded] == ["on"]
    assert failed == []


def test_load_plugins_partial_failure(tmp_path):
    _make_plugin_dir(tmp_path, "good", CLASS_CODE)
    _make_plugin_dir(tmp_path, "bad", NOTHING_CODE)
    loaded, failed = load_plugins(tmp_path)
    assert [l.manifest.name for l in loaded] == ["good"]
    assert len(failed) == 1 and failed[0][0] == "bad"


def test_assets_and_tools_registered_in_manifest(tmp_path):
    d = _make_plugin_dir(
        tmp_path, "with_assets", CLASS_CODE,
        {"tools": ["t1", "t2"],
         "assets": [{"name": "panel", "path": "assets/panel.html", "type": "text/html"}]},
    )
    m = PluginManifest.load(d)
    assert m.tools == ["t1", "t2"]
    assert m.assets[0]["name"] == "panel"


# ---------------------------------------------------------------------------
# 装载后生命周期（与 PluginHost 真实配合）
# ---------------------------------------------------------------------------

def test_mount_loaded_plugin_registers_tools(tmp_path):
    _make_plugin_dir(tmp_path, "factory_demo", FACTORY_CODE)
    loaded, _ = load_plugins(tmp_path, {"workspace": "WS"})
    assert len(loaded) == 1

    ctx = Context()
    registry = ToolRegistry(ctx)
    ctx.set_service("tools", registry)
    host = PluginHost(ctx)

    dispose = host.mount(loaded[0].plugin)
    assert "demo_tool" in [t["function"]["name"] for t in registry.schema()]
    assert "factory_demo" in host.mounted
    dispose()  # mount 返回的 disposer：只撤销注册（ctx.effect 语义），不移出 mounted 列表
    assert "demo_tool" not in [t["function"]["name"] for t in registry.schema()]
    assert host.unmount("factory_demo") is True
    assert "factory_demo" not in host.mounted


# ---------------------------------------------------------------------------
# 内置插件包内清单合法性
# ---------------------------------------------------------------------------

def test_builtin_manifests_all_valid():
    for name in BUILTIN_NAMES:
        m = PluginManifest.load(BUILTIN_PLUGINS_DIR / name)
        assert m.name == name, f"内置插件 {name} 清单 name 应与目录一致"
        assert m.version and m.description


def test_builtin_entry_files_exist():
    for name in BUILTIN_NAMES:
        m = PluginManifest.load(BUILTIN_PLUGINS_DIR / name)
        assert (m.source_dir / m.entry).is_file(), f"{name} 的入口文件缺失"
