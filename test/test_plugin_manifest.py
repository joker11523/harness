"""集中清单（plugins.json）驱动装载的行为测试。

覆盖：
- load_manifest_plugins：enabled 开关、per-plugin config、未列出不装载、错名 fail loud
- manifest_skip_set：CLI 跳过集合
- 平铺文件发现：像插件才收（普通脚本不误入）
- memory / tool_guards 插件的 create_plugin 工厂
- CLI 集成：enabled=false 跳过硬编码挂载、清单 config 覆盖内置默认
- CLI 运行时启停：/plugins on|off 的命令面（挂载 + 清单写回）
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from agent_framework import Context
from agent_framework.plugins.fs_tools.plugin import FsTools
from agent_framework.plugins.loader import (
    DEFAULT_MANIFEST,
    PluginLoaderError,
    discover_plugins,
    load_manifest_plugins,
    load_plugin,
    manifest_skip_set,
)
from agent_framework.memory.plugin import MemoryPlugin
from agent_framework.tools import ToolRegistry


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def plugins_root(tmp_path):
    """模拟内置插件目录：拷真实平铺插件 + fs_tools 文件夹插件（真实现）。"""
    root = tmp_path / "plugins"
    root.mkdir()
    src = Path(__file__).resolve().parents[1] / "src" / "agent_framework" / "plugins"
    for flat in ("readonly_guards.py", "injection_guards.py"):
        (root / flat).write_text((src / flat).read_text(encoding="utf-8"), encoding="utf-8")
    fs_dir = root / "fs_tools"
    fs_dir.mkdir()
    (fs_dir / "plugin.json").write_text(
        json.dumps({"name": "fs_tools", "version": "0.1.0", "description": "d"}),
        encoding="utf-8",
    )
    (fs_dir / "plugin.py").write_text(
        (src / "fs_tools" / "plugin.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    mem_dir = root / "memory"
    mem_dir.mkdir()
    (mem_dir / "plugin.json").write_text(
        json.dumps({"name": "memory", "version": "0.1.0", "description": "d"}),
        encoding="utf-8",
    )
    (mem_dir / "plugin.py").write_text(
        (src / "memory" / "plugin.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return root


def make_manifest(**plugins):
    return {"plugins": plugins}


# ---------------------------------------------------------------------------
# 清单驱动装载
# ---------------------------------------------------------------------------

class TestLoadManifestPlugins:
    def test_enabled_mounted_with_config(self, plugins_root, tmp_path):
        """enabled=true + config：装载且 config 生效（fs root 指向指定目录）。"""
        target = tmp_path / "myws"
        target.mkdir()
        manifest = make_manifest(**{
            "readonly_guards": {"enabled": True},
            "fs_tools": {"enabled": True, "config": {"root": str(target)}},
        })

        mounted, skipped, failed = load_manifest_plugins(plugins_root, manifest)

        assert [lp.manifest.name for lp in mounted] == ["readonly_guards", "fs_tools"]
        assert skipped == []
        assert failed == []
        # config 生效：fs 工具的沙箱根 = manifest 指定目录
        fs = next(lp.plugin for lp in mounted if lp.manifest.name == "fs_tools")
        run_write(fs, target, "hit.txt")
        assert (target / "hit.txt").exists()

    def test_disabled_skipped(self, plugins_root):
        manifest = make_manifest(**{
            "readonly_guards": {"enabled": False},
            "injection_guards": {"enabled": False},
        })

        mounted, skipped, _ = load_manifest_plugins(plugins_root, manifest)

        assert mounted == []
        assert set(skipped) == {"readonly_guards", "injection_guards"}

    def test_unlisted_plugins_not_mounted(self, plugins_root):
        """未列出的插件不装载（显式管理，不让 discovery 全自动上）。"""
        manifest = make_manifest(**{"readonly_guards": {"enabled": True}})

        mounted, _, _ = load_manifest_plugins(plugins_root, manifest)

        assert [lp.manifest.name for lp in mounted] == ["readonly_guards"]

    def test_missing_plugin_dir_skipped_not_fatal(self, plugins_root):
        """清单列了但插件目录不存在（被删除）：静默跳过，不阻母启动。

        完全解耦的语义：插件是自包含单元，删了就是删了——
        拼写错与主动删除无法区分，选择不阻母启动。
        """
        manifest = make_manifest(**{
            "no_such_plugin": {"enabled": True},
            "readonly_guards": {"enabled": True},
        })

        mounted, skipped, _ = load_manifest_plugins(plugins_root, manifest)

        assert "no_such_plugin" in skipped            # 缺失的进跳过列表
        assert [lp.manifest.name for lp in mounted] == ["readonly_guards"]  # 其余照常

    def test_factory_error_goes_to_failed(self, plugins_root):
        """工厂抛错（如 memory 不支持的后端）：进 failed 列表，不炸整批。"""
        manifest = make_manifest(**{
            "readonly_guards": {"enabled": True},
            "memory": {"enabled": True, "config": {"backend": "cognee"}},
        })

        _, _, failed = load_manifest_plugins(plugins_root, manifest)

        assert any(name == "memory" and "jsonl" in reason for name, reason in failed)


def run_write(fs_plugin, target_dir, name):
    """借 fs 插件写文件验证 root 是否指向 manifest 指定目录。"""
    async def go():
        return await fs_plugin.write_file({"path": name, "content": "x"})

    return asyncio.run(go())


# ---------------------------------------------------------------------------
# 平铺文件发现（像插件才收）
# ---------------------------------------------------------------------------

class TestFlatDiscovery:
    def test_real_flat_plugins_discovered(self, plugins_root):
        names = {m.name for m in discover_plugins(plugins_root)}
        assert {"readonly_guards", "injection_guards"} <= names

    def test_plain_script_not_discovered(self, tmp_path):
        """普通脚本（无 setup/create_plugin/PLUGIN）不误入候选。"""
        (tmp_path / "loose_file.py").write_text("x=1", encoding="utf-8")
        (tmp_path / "real_plugin.py").write_text(
            "class P:\n    name='p'\n    version='1'\n    def setup(self, ctx):\n        return lambda: None\n",
            encoding="utf-8",
        )
        names = [m.name for m in discover_plugins(tmp_path)]
        assert names == ["real_plugin"]


# ---------------------------------------------------------------------------
# skip 集合与插件工厂
# ---------------------------------------------------------------------------

class TestSkipSet:
    def test_skip_set_from_manifest(self):
        m = make_manifest(**{
            "a": {"enabled": True},
            "b": {"enabled": False},
            "c": {},                            # 无 enabled 字段 = 默认 true
        })
        assert manifest_skip_set(m) == {"b"}

    def test_empty_manifest(self):
        assert manifest_skip_set(None) == set()
        assert manifest_skip_set({}) == set()


class TestFactories:
    def test_memory_factory_via_loader(self, tmp_path):
        """memory 插件走 loader 全链路：清单 → create_plugin → 装载 → 工具注册。"""
        store = tmp_path / "mem.jsonl"
        root = tmp_path / "plugins"
        (root / "memory").mkdir(parents=True)
        (root / "memory" / "plugin.json").write_text(
            json.dumps({"name": "memory", "version": "0.1.0", "description": "d"}),
            encoding="utf-8",
        )
        (root / "memory" / "plugin.py").write_text(
            "from agent_framework.memory import JsonlMemory, MemoryPlugin\n"
            "def create_plugin(config):\n"
            "    kwargs = {k: v for k, v in config.items() if k in ('auto_remember', 'auto_recall', 'recall_top_k', 'max_context_chars')}\n"
            "    return MemoryPlugin(JsonlMemory(config.get('store', 'memory/mem.jsonl')), **kwargs)\n",
            encoding="utf-8",
        )
        manifest = make_manifest(**{
            "memory": {"enabled": True, "config": {"backend": "jsonl", "store": str(store)}},
        })
        mounted, _, failed = load_manifest_plugins(root, manifest)

        assert not failed
        assert len(mounted) == 1

        ctx = Context()
        registry = ToolRegistry(ctx)
        ctx.set_service("tools", registry)

        class P:
            def build(self):
                return ""

            def set_context_section(self, t):
                pass

        ctx.set_service("system_prompt", P())
        mounted[0].plugin.setup(ctx)
        assert "memory_search" in {t["function"]["name"] for t in registry.schema()}

        # 后端按 manifest 的 store 初始化：remember 后落盘到指定路径
        run(mounted[0].plugin._backend.remember("落盘验证"))
        assert store.exists()
        assert "落盘验证" in store.read_text(encoding="utf-8")

    def test_tool_guards_factory_from_json_rules(self):
        """rules 只支持 allow/deny/ask（回调无法 JSON 化）。"""
        import subprocess
        import sys

        code = (
            "import sys; sys.path.insert(0, r'F:\\pycharmproject\\Agent\\deepseek-harness-python\\src')\n"
            "from agent_framework.plugins.loader import load_plugin\n"
            "import agent_framework.plugins.tool_guards.plugin as m\n"
            "p = m.create_plugin({'rules': {'run_command': 'deny', 'x': 'callback'}})\n"
            "assert p._rules == {'run_command': 'deny'}\n"
            "print('OK')\n"
        )
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
        )
        assert "OK" in r.stdout, r.stderr

# ---------------------------------------------------------------------------
# CLI 运行时启停（/plugins on|off 命令面）
# ---------------------------------------------------------------------------

FAKE_MCP_SERVER = Path(__file__).with_name("fake_mcp_server.py")


class TestRuntimeToggle:
    def _app(self, tmp_path, mcp_servers_path=None):
        from agent_framework.cli import App

        ws = tmp_path / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        manifest_path = tmp_path / "plugins.json"
        manifest = {"plugins": json.loads(json.dumps(DEFAULT_MANIFEST))}
        if mcp_servers_path is not None:
            manifest["plugins"]["mcp"] = {
                "enabled": True, "config": {"servers_path": str(mcp_servers_path)},
            }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

        app = App(
            workspace=ws,
            sessions_dir=tmp_path / "sessions",
            skills_dirs=None,
            api_key="k",
            base_url="http://127.0.0.1:10000/v1",
            model="chat-lite",
            provider="openai",
            plugins_manifest=manifest_path,
        )
        return app, manifest_path

    def test_off_and_on_sync_plugin(self, tmp_path):
        """off：卸载 + 工具消失 + 清单写回 false；on：恢复。"""
        app, manifest_path = self._app(tmp_path)

        result = run(app.cmd_plugin_off("fs_tools"))
        assert "已停用" in result
        assert "fs_tools" not in app.host.mounted
        assert "read_file" not in {t["function"]["name"] for t in app.registry.schema()}
        disk = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert disk["plugins"]["fs_tools"]["enabled"] is False

        result = run(app.cmd_plugin_on("fs_tools"))
        assert "已启用" in result
        assert "fs_tools" in app.host.mounted
        assert "read_file" in {t["function"]["name"] for t in app.registry.schema()}
        disk = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert disk["plugins"]["fs_tools"]["enabled"] is True

    def test_off_memory_removes_tool(self, tmp_path):
        app, manifest_path = self._app(tmp_path)

        result = run(app.cmd_plugin_off("memory"))

        assert "已停用" in result
        assert "memory_search" not in {t["function"]["name"] for t in app.registry.schema()}

    def test_off_not_mounted_plugin(self, tmp_path):
        app, _ = self._app(tmp_path)
        result = run(app.cmd_plugin_off("mcp"))       # mcp 默认未启用
        assert "未在运行" in result

    def test_on_unknown_plugin(self, tmp_path):
        app, _ = self._app(tmp_path)
        result = run(app.cmd_plugin_on("no_such"))
        assert "未找到插件" in result

    def test_mcp_on_off_async_plugin(self, tmp_path):
        """async setup 插件（mcp 起子进程）：on 走 amount，off 走 aunmount。

        on/off 两步必须在同一个事件循环里执行：mcp 的子进程与 reader task
        绑定首次运行的 loop，跨 loop 卸载会撞 "Event loop is closed"。
        （真实 REPL 全程单循环，无此约束——测试模拟同循环场景。）
        """
        servers_file = tmp_path / "mcp_servers.json"
        servers_file.write_text(json.dumps({
            "servers": {"fake": {"command": sys.executable, "args": [str(FAKE_MCP_SERVER)]}}
        }), encoding="utf-8")
        app, manifest_path = self._app(tmp_path, mcp_servers_path=servers_file)

        async def scenario():
            on = await app.cmd_plugin_on("mcp")
            names = {t["function"]["name"] for t in app.registry.schema()}
            off = await app.cmd_plugin_off("mcp")
            return on, names, off

        on, names, off = run(scenario())

        assert "已启用" in on
        assert "mcp__fake__echo" in names
        assert "已停用" in off
        assert "mcp__fake__echo" not in {t["function"]["name"] for t in app.registry.schema()}