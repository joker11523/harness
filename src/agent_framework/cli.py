"""CLI / REPL：deepseek-harness-python 的交互入口。

用法（PowerShell，项目根目录）：
    F:\\anaconda\\envs\\deepseek-harness-python\\python.exe -m agent_framework.cli

模型配置来源（优先级高 → 低）：
    1. 命令行显式参数 --provider/--model/--base-url（单项覆盖）；
    2. models.json 命中的配置（``current`` 指定的那套；REPL 里
       ``/model add``、``/model <配置名>`` 会写入 current，下次启动自动使用）；
       **密钥不存 models.json**：配置里只有 ``api_key_env``（环境变量名指针），
       实际 key 在核心 .env（启动时自动加载，已存在的环境变量优先）；
       旧格式的内联 api_key 仍兼容读取（启动提示建议迁移）；
    3. 环境变量 LLM_PROVIDER/LLM_MODEL/LLM_BASE_URL/LLM_API_KEY；
    4. 内置默认（openai + chat-lite @ http://127.0.0.1:10000/v1）。

首次使用：复制 .env.example 为 .env 填 LLM_API_KEY，REPL 里 ``/model add``
保存网关配置（密钥自动写入 .env，models.json 只留指针），之后启动直接读
models.json。

    # 常用参数
    ... -m agent_framework.cli --prompt "你好"          # headless：跑一轮就退出
    ... -m agent_framework.cli --session s-12345        # 接续指定会话（REPL）
    ... -m agent_framework.cli --workspace ./workspace  # 指定 fs/shell 工作区
    ... -m agent_framework.cli --skills "a;b"           # 多个技能目录（分号分隔）
    ... -m agent_framework.cli --mcp-config mcp_servers.json  # 多 MCP server 配置
    ... -m agent_framework.cli --no-skills              # 不装载技能
    ... -m agent_framework.cli --plain                  # 关闭流式逐字打印

REPL 内置命令（以 / 开头的输入）：
    /help          命令帮助
    /tools         列出当前装载的工具
    /plugins       插件清单；/plugins on|off <name> 运行时启停（写回 plugins.json，重启保持）
    /mcp           MCP server 状态表；/mcp on|off <server> 运行时启停
    /skills        技能清单；/skills refresh 热刷新
    /events        打印当前会话的事件序列（审计）
    /sessions      列出历史会话（sqlite 会话库）
    /clear         开新会话（清上下文，日志另起文件）
    /exit          退出（也可 Ctrl+C / Ctrl+D）
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import signal
import sys
import tempfile

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from agent_framework import Context
from agent_framework.agent_loop import Agent
from agent_framework.compaction import Compactor
from agent_framework.envfile import apply_env_vars, parse_env_file, upsert_env_file
from agent_framework.guards import ToolGuards
from agent_framework.approval import Approval
from agent_framework.llm.base import LLMRequest, TextDelta
from agent_framework.llm.ollama import OLLAMA_BASE_URL_EXAMPLE, OllamaProvider
from agent_framework.llm.openai_compat import OpenAICompatProvider
from agent_framework.log import logger
from agent_framework.plugins.budget_reminder import BudgetReminder
from agent_framework.plugins.db_tools import DbTools
from agent_framework.plugins.fs_tools import FsTools
from agent_framework.plugins.host import PluginHost
from agent_framework.plugins.loader import (
    DEFAULT_MANIFEST,
    PluginLoaderError,
    PluginManifest,
    compose_plugins_config,
    discover_plugins,
    load_manifest_plugins,
    load_plugin,
    load_plugins,
    manifest_skip_set,
)
from agent_framework.plugins.mcp import McpConfigError, McpTools
from agent_framework.plugins.readonly_guards import ReadOnlyGuards
from agent_framework.plugins.repeat_tool_reminder import RepeatToolReminder
from agent_framework.plugins.shell_tools import ShellTools
from agent_framework.plugins.skill_tools import SkillTools
from agent_framework.reporting_guidance import add_reporting_guidance
from agent_framework.render import (
    render_events,
    render_events_json,
    render_tool_result,
    render_tool_started,
    supports_color,
)
from agent_framework.session_log import SessionLog
from agent_framework.subagent import SubagentTools
from agent_framework.system_prompt import SystemPromptProvider
from agent_framework.tools import ToolRegistry

DEFAULT_SKILLS_DIR = r"C:\Users\dell\.config\TeleAgent\skills"

# ---------------------------------------------------------------------------
# models.json：多套模型配置（启动解析 + /model 命令共用契约）
# ---------------------------------------------------------------------------

_MODELS_FILE_NAME = "models.json"
_MODELS_CURRENT_KEY = "current"    # 启动用的配置名（/model 切换/add 时写入）
_MODELS_PROFILES_KEY = "profiles"  # 配置名 → {base_url, api_key_env?, model, provider}
_DEFAULT_API_KEY_ENV = "LLM_API_KEY"  # 核心层默认密钥变量名（.env 与环境变量共用）


@dataclass(frozen=True)
class StartupLLM:
    """启动解析结果。

    ``profile``：命中的 models.json 配置名（None=环境变量/默认值链路）；
    ``notes``：启动提示（回退原因/自动选中说明），REPL 模式由 main 打印。
    """

    provider: str
    model: str
    base_url: str
    api_key: str
    profile: str | None = None
    notes: tuple[str, ...] = ()


def load_models_file(path: str | Path) -> tuple[str | None, dict[str, dict]]:
    """读 models.json → (current, profiles)；坏格式 fail loud（ValueError）。

    支持两种格式：
    - 新格式（save_models_file 落盘形态）：
      ``{"current": "my-gw", "profiles": {"my-gw": {base_url, api_key, model, provider}}}``；
    - 旧格式（顶层直接是 配置名→配置 的扁平结构）：自动视为 profiles
      （current=None），下次保存升级为新格式。

    规则：``current`` 指向不存在的配置名时视为 None（切换时重写，不在此报错）。
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, {}
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法解析: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("顶层必须是 JSON 对象")
    if isinstance(data.get(_MODELS_PROFILES_KEY), dict):
        raw_profiles = data[_MODELS_PROFILES_KEY]
        current = data.get(_MODELS_CURRENT_KEY)
        if current is not None:
            if not isinstance(current, str):
                raise ValueError(f"{_MODELS_CURRENT_KEY!r} 必须是字符串（配置名）")
            if current not in raw_profiles:
                current = None  # 指向失效：当未指定处理（/model 切换时重写）
    else:
        raw_profiles = data  # 旧扁平格式：顶层即 配置名→配置
        current = None
    profiles: dict[str, dict] = {}
    for name, entry in raw_profiles.items():
        if not isinstance(entry, dict):
            raise ValueError(f"配置 [{name}] 必须是 JSON 对象")
        profiles[name] = entry
    return current, profiles


def save_models_file(path: str | Path, current: str | None, profiles: dict[str, dict]) -> None:
    """落盘 models.json（统一写新格式 {current, profiles}；旧扁平格式就此升级）。"""
    Path(path).write_text(
        json.dumps(
            {_MODELS_CURRENT_KEY: current, _MODELS_PROFILES_KEY: profiles},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _resolve_profile_api_key(entry: dict) -> tuple[str, str | None, bool]:
    """解析一份配置的 api_key → (key, 来源变量名, 是否旧格式明文)。

    优先级（高 → 低）：
    1. 内联 ``api_key``（旧格式兼容；非空即用，环境变量不再覆盖）；
    2. ``api_key_env`` 指向的环境变量（新格式：models.json 只存变量名）；
    3. 核心层默认 ``LLM_API_KEY``；
    4. 空串（本机网关免鉴权场景允许）。
    """
    inline = entry.get("api_key")
    if inline:
        return str(inline), None, True
    env_name = entry.get("api_key_env")
    if isinstance(env_name, str) and env_name.strip():
        name = env_name.strip()
        value = os.environ.get(name, "")
        if value:
            return value, name, False
    fallback = os.environ.get(_DEFAULT_API_KEY_ENV, "")
    if fallback:
        return fallback, _DEFAULT_API_KEY_ENV, False
    return "", None, False


def resolve_startup_llm(
    *,
    provider_arg: str | None,
    model_arg: str | None,
    base_url_arg: str | None,
    models_file: Path,
) -> StartupLLM:
    """启动模型配置解析（models.json 命中优先，显式参数单项覆盖）。

    优先级（高 → 低）：
    1. 命令行显式参数 --provider/--model/--base-url（单项覆盖）；
    2. models.json 命中的配置（``current`` 指定；未指定且仅一套时唯一自动选中），
       api_key 解析顺序：内联 api_key（旧格式兼容）→ api_key_env 指向的环境
       变量 → 核心层 LLM_API_KEY（见 _resolve_profile_api_key）；
    3. 环境变量 LLM_PROVIDER/LLM_MODEL/LLM_BASE_URL/LLM_API_KEY；
    4. 内置默认（openai + chat-lite @ http://127.0.0.1:10000/v1）。

    models.json 解析失败/无命中 → 回退 3/4（提示进 notes，不拦启动）；
    ollama 最终缺 model/base_url、openai 非本机缺 key → 打印原因并 SystemExit(2)。
    """
    notes: list[str] = []
    try:
        current, profiles = load_models_file(models_file)
    except ValueError as exc:
        notes.append(f"[启动] ⚠ models.json 读取失败（{exc}），已忽略，改用环境变量/默认配置")
        current, profiles = None, {}

    name: str | None = None
    entry: dict = {}
    if profiles:
        if current in profiles:
            name, entry = current, profiles[current]
        elif len(profiles) == 1:
            name = next(iter(profiles))
            entry = profiles[name]
            notes.append(f"[启动] models.json 未指定 current，唯一配置 [{name}] 自动选中")
        else:
            notes.append(
                f"[启动] models.json 有 {len(profiles)} 套配置但未指定 current"
                f"（{', '.join(profiles)}），改用环境变量/默认配置；"
                f"REPL 里 /model <配置名> 切换后，下次启动自动使用"
            )

    provider = (
        provider_arg
        or (entry.get("provider") if entry else None)
        or os.environ.get("LLM_PROVIDER")
        or "openai"
    )
    model = (
        model_arg
        or (entry.get("model") if entry else None)
        or os.environ.get("LLM_MODEL")
        or ""
    )
    base_url = (
        base_url_arg
        or (entry.get("base_url") if entry else None)
        or os.environ.get("LLM_BASE_URL")
        or ""
    )
    if entry:
        api_key, key_env_name, legacy_inline = _resolve_profile_api_key(entry)
        if legacy_inline:
            notes.append(
                f"[启动] ⚠ 配置 [{name}] 的 api_key 仍为内联明文（models.json）——"
                f"建议迁移为 api_key_env + 核心 .env（/model add 自动用新格式）"
            )
        elif key_env_name:
            notes.append(f"[启动] api_key ← 环境变量 {key_env_name}")
    else:
        # 无命中配置（文件缺失/回退链路）：直接用核心层默认密钥变量
        api_key = os.environ.get(_DEFAULT_API_KEY_ENV, "")

    if provider == "ollama":
        # 本地 Ollama：无需 api-key；但模型与地址必须最终有值，不设默认。
        if not model or not base_url:
            print(
                "使用 --provider ollama 需显式配置："
                "--model <本地模型名> --base-url <如 http://127.0.0.1:11434/v1>"
                "（或 models.json / 环境变量 LLM_MODEL / LLM_BASE_URL）"
            )
            sys.exit(2)
    else:
        model = model or "chat-lite"
        base_url = base_url or "http://127.0.0.1:10000/v1"
        if not api_key:
            host = urlparse(base_url).hostname or ""
            if host not in ("localhost", "127.0.0.1", "::1"):
                print(
                    "缺少 key：请在核心 .env 填 LLM_API_KEY"
                    "（或配置 api_key_env 指向的变量），"
                    "或用 --provider ollama 走本地无 key 模型"
                )
                sys.exit(2)

    return StartupLLM(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        profile=name,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# 装配：一次把服务与插件装好
# ---------------------------------------------------------------------------

class App:
    """组合根：Context + 服务 + 插件宿主 + 会话。"""

    def __init__(
        self,
        *,
        workspace: Path | os.makedirs(os.path.join(os.getcwd(),"workspace"),exist_ok=True),
        sessions_dir: Path,
        skills_dirs: list[Path] | None,
        api_key: str,
        base_url: str,
        model: str,
        provider: str = "openai",
        models_file: Path | None = None,
        plugins_dir: Path | None = None,
        db_sources_file: Path | None = None,
        db_permissions_file: Path | None = None,
        mcp_config_file: Path | None = None,
        plugins_manifest: Path | None = None,
        color: bool = True,
        web_search: bool = True,
    ) -> None:
        self.ctx = Context()
        ctx = self.ctx
        self._base_url = base_url
        self._api_key = api_key
        self._provider_kind = provider
        self._models_file = models_file or (workspace.parent / _MODELS_FILE_NAME)

        if provider == "ollama":
            llm_provider = OllamaProvider(model_name=model, base_url=base_url)
        else:
            llm_provider = OpenAICompatProvider(
                model_name=model, base_url=base_url, api_key=api_key
            )
        ctx.set_service("llm", llm_provider)
        # 审批服务：ask 规则走到这里（模式/记忆见 approval.py；/permissions 切换）
        self.approval = Approval(ctx, workspace=workspace)
        ctx.set_service("approval", self.approval.ask)
        sections = [
            "你是一个通用智能体，可以读写文件、执行命令、联网搜索。",
        ]
        if skills_dirs:
            sections.append("需要方法指导时可查阅技能（list_skills）。")
        provider = SystemPromptProvider(*sections)

        # 固定行为准则段：结果汇报 / 敏感信息处理 / 工作区整洁
        # （reporting_guidance.py 提供文案；此前只有定义未接线，等于死代码）
        add_reporting_guidance(provider)

        # AGENTS.md：仓库级规则文件（开放标准），找到则作为项目须知注入。
        # 查找顺序：cwd → workspace；截断 8000 字符防膨胀。
        self._agents_md_source: Path | None = None
        self._agents_md_text: str | None = None
        agents_text = self._load_agents_md(workspace)
        if agents_text:
            self._agents_md_text = agents_text
            provider.add_section(f"项目须知（AGENTS.md，必须遵守）:\n{agents_text}")
        ctx.set_service("system_prompt", provider)

        self.registry = ToolRegistry(ctx)
        ctx.set_service("tools", self.registry)
        self.host = PluginHost(ctx)

        # 插件元数据登记（/plugins 展示用；内置插件读包内 plugin.json）
        self._manifests: dict[str, PluginManifest] = {}
        self._external: set[str] = set()
        self._color = color
        self._plugins_dir = plugins_dir
        self._plugins_manifest_path = Path(plugins_manifest) if plugins_manifest else None
        # 运行时参数存档：/plugins on|off 运行时启停时，重新合成该插件的 config
        self._skills_dirs = list(skills_dirs or [])
        self._mcp_config_file = Path(mcp_config_file) if mcp_config_file else None
        self._db_sources_file = Path(db_sources_file) if db_sources_file else None
        self._db_permissions_file = Path(db_permissions_file) if db_permissions_file else None
        self._web_search = web_search
        self._pending_plugins = []  # 外部插件（待异步装载，repl/run_once 开场执行）
        self._pending_async: list = []  # 内置的异步插件（如 web_search 要起浏览器）
        self._load_warnings: list[str] = []

        # E-清单管理面：plugins.json 存在时，enabled=false 的内置插件跳过挂载，
        # enabled=true 且不在硬编码名单的插件（如 memory/tool_guards）由 loader 装载
        self._plugins_manifest: dict | None = None
        self._manifest_skip: set[str] = set()
        if plugins_manifest is not None and Path(plugins_manifest).is_file():
            try:
                self._plugins_manifest = json.loads(
                    Path(plugins_manifest).read_text(encoding="utf-8")
                )
                self._manifest_skip = manifest_skip_set(self._plugins_manifest)
            except (OSError, json.JSONDecodeError) as exc:
                self._load_warnings.append(f"plugins.json 解析失败，按无清单处理: {exc}")
                self._plugins_manifest = None
        skip = self._manifest_skip

        # E-清单驱动装载：内置默认清单 → plugins.json 覆盖 → CLI 参数注入/剔除，
        # 三步合成最终配置后统一走 loader。清单是唯一事实来源，
        # 改一个布尔重启即生效；没有双轨制（不存在"谁都不挂"的插件）。
        composed = compose_plugins_config(
            self._plugins_manifest,
            workspace=str(workspace),
            skills_dirs=[str(d) for d in (skills_dirs or [])],
            mcp_config_file=str(mcp_config_file) if mcp_config_file else None,
            db_sources_file=str(db_sources_file) if db_sources_file else None,
            db_permissions_file=str(db_permissions_file) if db_permissions_file else None,
            web_search=web_search,
        )
        try:
            mounted, _skipped, failed = load_manifest_plugins(
                plugins_dir or Path(__file__).parent / "plugins",
                {"plugins": composed},
            )
        except PluginLoaderError as exc:
            # 清单级错误（错名等）进警告不挡启动：坏插件单独缺失好过整个 REPL 起不来
            self._load_warnings.append(f"plugins.json 装载失败: {exc}")
            mounted, _skipped, failed = [], [], []
        for name, reason in failed:
            self._load_warnings.append(f"plugins.json 装载失败 {name}: {reason}")
        for lp in mounted:
            self._manifests[lp.manifest.name] = lp.manifest
            if inspect.iscoroutinefunction(lp.plugin.setup):
                # 异步 setup（如 mcp 起子进程）不能同步 mount：
                # mcp 走既有专用通道（mount_external_plugins 里 amount + failures 警告），
                # 其余异步插件进 _pending_async（同处消费）
                if lp.manifest.name == "mcp":
                    self.mcp = lp.plugin
                else:
                    self._pending_async.append(lp.plugin)
            else:
                self.host.mount(lp.plugin)

        # REPL 命令面引用的两个特殊插件（/mcp、/skills）从已装载集合取回；
        # 清单未启用时为 None，命令自行报"未装载"
        self.skill_tools: SkillTools | None = next(
            (lp.plugin for lp in mounted if lp.manifest.name == "skill_tools"), None
        )
        self.mcp: McpTools | None = next(
            (lp.plugin for lp in mounted if lp.manifest.name == "mcp"), None
        )
        self.session_log: SessionLog | None = None
        self.agent: Agent | None = None
        self.sessions_dir = sessions_dir
        self.workspace = workspace
        # 旧版 *.jsonl 会话一次性导入 sqlite（幂等；无旧文件时零开销）
        SessionLog.migrate_legacy_jsonl(sessions_dir)
        # 外部插件扫描放在 workspace/sessions_dir 就绪之后（config 要用到）
        self._collect_external_plugins(plugins_dir)

    # ------------------------------------------------------------------
    # E-运行时插件启停（/plugins on|off）
    # ------------------------------------------------------------------

    def _read_plugins_manifest(self) -> dict:
        """读集中清单；文件不存在/损坏 → 内置默认清单。"""
        path = self._plugins_manifest_path
        if path is not None and path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                self._load_warnings.append(f"plugins.json 读取失败，回退默认清单: {exc}")
        return {"plugins": dict(DEFAULT_MANIFEST)}

    def _persist_plugins_manifest(self, manifest: dict) -> None:
        path = self._plugins_manifest_path or Path("plugins.json")
        path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _set_plugin_enabled(self, name: str, enabled: bool) -> None:
        """清单写回 enabled（文件不存在时先落默认清单），重启后保持。"""
        manifest = self._read_plugins_manifest()
        plugins = manifest.setdefault("plugins", {})
        plugins.setdefault(name, {})["enabled"] = enabled
        self._persist_plugins_manifest(manifest)

    def _plugin_runtime_config(self, name: str) -> dict:
        """该插件在当前会话下的运行配置 = compose 全量合成后取该项 config。"""
        composed = compose_plugins_config(
            self._read_plugins_manifest(),
            workspace=str(self.workspace),
            skills_dirs=list(self._skills_dirs),
            mcp_config_file=str(self._mcp_config_file) if self._mcp_config_file else None,
            db_sources_file=str(self._db_sources_file) if self._db_sources_file else None,
            db_permissions_file=str(self._db_permissions_file) if self._db_permissions_file else None,
            web_search=self._web_search,
        )
        return ((composed.get(name) or {}).get("config") or {})

    async def cmd_plugin_on(self, name: str) -> str:
        """运行时启用插件：清单写回 enabled=true → loader 装载 → 按分流挂载。"""
        if name in self.host.mounted:
            return f"[{name}] 已在运行"
        plugins_dir = self._plugins_dir or Path(__file__).parent / "plugins"
        matches = [m for m in discover_plugins(plugins_dir) if m.name == name]
        if not matches:
            return f"未找到插件 {name!r}（/plugins 查看可用列表）"

        config = self._plugin_runtime_config(name)
        try:
            loaded = load_plugin(matches[0], config)
        except Exception as exc:
            return f"[{name}] 装载失败: {type(exc).__name__}: {exc}"
        plugin = loaded.plugin
        if inspect.iscoroutinefunction(plugin.setup):
            await self.host.amount(plugin)
        else:
            self.host.mount(plugin)
        self._manifests[name] = loaded.manifest
        if name == "skill_tools":
            self.skill_tools = plugin
        if name == "mcp":
            self.mcp = plugin
        self._set_plugin_enabled(name, True)
        return f"[{name}] 已启用（清单已写回 enabled=true，重启保持）"

    async def cmd_plugin_off(self, name: str) -> str:
        """运行时停用插件：aunmount + 清单写回 enabled=false。"""
        if name not in self.host.mounted:
            return f"[{name}] 未在运行"
        await self.host.aunmount(name)
        if name == "skill_tools":
            self.skill_tools = None
        if name == "mcp":
            self.mcp = None
        self._set_plugin_enabled(name, False)
        return f"[{name}] 已停用（清单已写回 enabled=false，重启保持）"

    def _mount_builtin(self, plugin) -> None:
        """装载内置插件并登记包内 plugin.json 元数据（有则登记）。"""
        self.host.mount(plugin)
        name = getattr(plugin, "name", "")
        manifest_path = Path(__file__).parent / "plugins" / name / "plugin.json"
        if manifest_path.is_file():
            try:
                self._manifests[name] = PluginManifest.load(manifest_path.parent)
            except PluginLoaderError as exc:
                self._load_warnings.append(f"内置插件 {name} 清单读取失败: {exc}")

    def _collect_external_plugins(self, plugins_dir: Path | None) -> None:
        """扫描外部插件目录，把 enabled 插件收进待装载队列（异步装载在启动时）。"""
        if not plugins_dir:
            return
        config = {
            "workspace": str(self.workspace),
            "sessions_dir": str(self.sessions_dir),
        }
        try:
            loaded, failed = load_plugins(plugins_dir, config)
        except PluginLoaderError as exc:
            self._load_warnings.append(f"插件目录扫描失败: {exc}")
            return
        for item in loaded:
            self._pending_plugins.append(item)
        for name, reason in failed:
            self._load_warnings.append(f"外部插件 {name} 装载失败: {reason}")

    async def mount_external_plugins(self) -> None:
        """装载扫描到的外部插件与 MCP（amount 对同步/异步插件都兼容）。"""
        # 内置异步插件（web_search 要起 playwright）：失败不致命——没有浏览器
        # 只是少一个工具，其余能力照常（进警告，REPL 开场打印）。
        pending_async, self._pending_async = self._pending_async, []
        for plugin in pending_async:
            try:
                await self.host.amount(plugin)
            except Exception as exc:
                name = getattr(plugin, "name", type(plugin).__name__)
                self._load_warnings.append(
                    f"{name} 未装载: {type(exc).__name__}: {exc}"
                )
                if plugin is self.search_tools:
                    self.search_tools = None

        pending, self._pending_plugins = self._pending_plugins, []
        for item in pending:
            try:
                await self.host.amount(item.plugin)
            except Exception as exc:
                self._load_warnings.append(
                    f"外部插件 {item.manifest.name} 装载失败: {type(exc).__name__}: {exc}"
                )
                continue
            self._manifests[item.manifest.name] = item.manifest
            self._external.add(item.manifest.name)

        # MCP 插件：setup 是异步（起子进程），失败隔离在插件内部（status 可见）
        if self.mcp is not None:
            try:
                await self.host.amount(self.mcp)
            except Exception as exc:
                self._load_warnings.append(
                    f"mcp 插件装载失败: {type(exc).__name__}: {exc}"
                )
                self.mcp = None
                return
            for name, error in self.mcp.failures.items():
                self._load_warnings.append(f"mcp server {name} 启动失败: {error}")

    def _load_agents_md(self, workspace: Path) -> str | None:
        """读 AGENTS.md（cwd 优先，其次 workspace）；不存在/为空返回 None。"""
        for base in (Path.cwd(), workspace):
            candidate = base / "AGENTS.md"
            if candidate.is_file():
                try:
                    text = candidate.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    continue
                if text:
                    self._agents_md_source = candidate
                    return text[:8_000]
        return None

    def new_session(self, session_id: str | None = None) -> None:
        from time import time
        sid = session_id or f"S{int(time())}"
        self.session_log = SessionLog(session_id=sid, logdir_path=str(self.sessions_dir))
        # 持久化服务由 Agent 每次 run_turn 开场自行调用（可选服务语义）
        self.ctx.set_service("compaction", Compactor(self.ctx, self.session_log))
        # subagent 以当前会话为母
        self._mount_subagent(sid)
        self.agent = Agent(self.ctx, self.session_log)

    def _mount_subagent(self, sid: str) -> None:
        if "subagent_tools" in self.host:
            self.host.unmount("subagent_tools")
        self.host.mount(
            SubagentTools(sessions_dir=self.sessions_dir, parent_session_id=sid)
        )

    def resume_session(self, session_id: str) -> None:
        self.session_log = SessionLog(session_id=session_id, logdir_path=str(self.sessions_dir))
        events = self.session_log.replay()
        self.ctx.set_service("compaction", Compactor(self.ctx, self.session_log))
        self._mount_subagent(session_id)
        self.agent = Agent(self.ctx, self.session_log)
        return events

    # ------------------------------------------------------------------
    # REPL 命令
    # ------------------------------------------------------------------

    def cmd_tools(self) -> str:
        schemas = self.registry.schema()
        return f"工具数: {len(schemas)}\n" + "\n".join(
            f"  - {t['function']['name']}" for t in schemas
        )

    def cmd_plugins(self) -> str:
        names = self.host.mounted
        lines = [f"插件数: {len(names)}"]
        for name in names:
            manifest = self._manifests.get(name)
            if manifest is None:
                # 无清单登记（核心包插件）：只显示名字
                lines.append(f"  - {name}")
                continue
            origin = "外部" if name in self._external else "内置"
            lines.append(
                f"  - {manifest.name} {manifest.version} [{origin}] {manifest.description}"
            )
            if manifest.tools:
                lines.append(f"      工具: {', '.join(manifest.tools)}")
            if manifest.assets:
                lines.append(
                    f"      资源: "
                    + ", ".join(
                        f"{a.get('name', '?')}({a.get('type', '?')})" for a in manifest.assets
                    )
                )
        if self._plugins_dir:
            lines.append(f"外部插件目录: {self._plugins_dir}")
        return "\n".join(lines)

    async def cmd_mcp(self, arg: str = "") -> str:
        """MCP 管理：无参列状态；``/mcp on|off <server>`` 运行时启停。"""
        if self.mcp is None:

            return "MCP 插件未装载（启动参数 --mcp-config <mcp_servers.json>，契约见 mcp 插件 README）"
        arg = arg.strip()
        if not arg:
            source = f"（配置: {self.mcp.config_path}）" if self.mcp.config_path else ""
            lines = [f"MCP server 状态{source}:"]
            for row in self.mcp.status():
                if row["running"]:
                    state = "运行中"
                elif not row["enabled"]:
                    state = "禁用"
                else:
                    state = "未运行"
                lines.append(
                    f"  - {row['name']}  [{state}]  工具 {row['tools']} 个"
                    f"  {row['command']}"
                )
                if row["error"]:
                    lines.append(f"      ⚠ {row['error']}")
            lines.append("启停: /mcp on <server> | /mcp off <server>")
            return "\n".join(lines)

        parts = arg.split()
        if len(parts) != 2 or parts[0] not in ("on", "off"):
            return "用法: /mcp（状态）| /mcp on <server> | /mcp off <server>"
        action, name = parts
        if action == "on":
            return await self.mcp.start(name)
        return await self.mcp.stop(name)

    def cmd_skills(self, arg: str = "") -> str:
        """技能管理：无参列清单；``/skills refresh`` 热刷新。"""
        plugin = self.skill_tools
        if plugin is None:
            return "技能插件未装载（--skills <目录;目录...> 指定，'none' 关闭）"
        if arg.strip().lower() == "refresh":
            warnings = plugin.refresh()
            lines = [f"已刷新: 技能 {len(plugin.skills)} 个（来源: {plugin.sources}）"]
            lines.extend(f"  ⚠ {w}" for w in warnings)
            return "\n".join(lines)

        lines = [f"技能数: {len(plugin.skills)}（来源: {', '.join(str(s) for s in plugin.sources)}）"]
        for entry in plugin.skills.values():
            brief = entry.description.replace("\n", " ").strip()
            if len(brief) > 60:
                brief = brief[:60] + "…"
            lines.append(f"  - {entry.name}: {brief}")
            lines.append(f"      {entry.path}")
        if plugin.disabled:
            lines.append(
                f"已禁用（frontmatter enabled: false）: {', '.join(plugin.disabled)}"
            )
        lines.append("刷新: /skills refresh（新增技能无需重启）")
        return "\n".join(lines)

    def cmd_permissions(self, arg: str = "") -> str:
        """审批策略：无参显示；``/permissions <mode>`` 切换；``/permissions clear`` 清记忆。"""
        approval = getattr(self, "approval", None)
        if approval is None:
            return "审批服务未装载"
        arg = arg.strip().lower()
        if arg == "clear":
            approval.clear_remembered()
            return "已清除本会话的\"同类允许\"记忆"
        if arg:
            try:
                approval.set_mode(arg)
            except ValueError as exc:
                return str(exc)
            return f"审批模式已切换: {approval.mode}"
        remembered = approval.remembered()
        lines = [
            f"审批模式: {approval.mode}",
            "  auto   只读命令免问；workspace 内写入免问；其余逐次询问（默认）",
            "  strict 全部逐次询问",
            "  off    全部放行（显式 deny 规则仍由守卫层拦截）",
            f"本会话已记住的同类允许: {len(remembered)} 条",
        ]
        lines.extend(f"  - {tool}: {subject}" for tool, subject in remembered[:10])
        lines.append("切换: /permissions auto|strict|off    清记忆: /permissions clear")
        return "\n".join(lines)

    def cmd_prompt(self) -> str:
        """提示词预算体检：system prompt 各段 + tools schema 的字符占用。

        每轮请求都会重复计价这些内容，先量化再谈优化（宁缺勿滥）。
        """
        provider = self.ctx.get_optional_service("system_prompt")
        if provider is None:
            return "未装载 system_prompt 服务"
        identity = getattr(provider, "_identity", None)
        sections = getattr(provider, "_sections", [])
        context = getattr(provider, "_context", None)
        full = provider.build()

        def line(label: str, text: str) -> str:
            body = text.strip() if text else ""
            first = body.splitlines()[0][:48] if body else "(空)"
            return f"  - {label:<14} {len(body):>6} 字符   {first}"

        lines = [f"system prompt 合计: {len(full)} 字符"]
        if identity:
            lines.append(line("身份段", identity))
        for i, section in enumerate(sections, 1):
            lines.append(line(f"固定段 #{i}", section))
        if context:
            lines.append(line("运行时上下文", context))

        schemas = self.registry.schema()
        tool_chars = sum(
            len(t["function"]["name"]) + len(t["function"]["description"]) + 30
            for t in schemas
        ) + sum(len(json.dumps(t["function"]["parameters"], ensure_ascii=False)) for t in schemas)
        lines.append(f"tools schema: {len(schemas)} 个工具, 约 {tool_chars} 字符")
        # 单工具占用 top 5（description 已截断，仍可能接近上限）
        per_tool = sorted(
            (
                (
                    t["function"]["name"],
                    len(t["function"]["description"])
                    + len(json.dumps(t["function"]["parameters"], ensure_ascii=False)),
                )
                for t in schemas
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:5]
        if per_tool:
            lines.append("  占用最大的 5 个工具:")
            lines.extend(f"    - {name}  {size} 字符" for name, size in per_tool)

        budget = len(full) + tool_chars
        lines.append(f"每轮固定开销合计: 约 {budget} 字符（不含对话历史）")
        lines.append("优化方向: 精简长段/AGENTS.md；不用的 MCP server 先 /mcp off；description 已自动截断至 500 字符")
        return "\n".join(lines)

    def cmd_events(self, arg: str = "") -> str:
        """事件审计：默认树状人类可读视图；``/events json`` 看原始 JSONL。"""
        assert self.session_log is not None
        events = self.session_log.events()
        if arg.strip().lower() in ("json", "--json"):
            rendered = render_events_json(events)
            return f"事件数: {len(events)}\n{rendered}"
        body = render_events(events, color=self._color)
        return f"事件数: {len(events)}  会话: {self.session_log.session_id}\n{body}"

    def cmd_agents(self) -> str:
        if self._agents_md_text:
            source = self._agents_md_source
            where = f"（来源: {source}）" if source else ""
            return f"AGENTS.md 已加载并注入 system prompt{where}:\n\n{self._agents_md_text}"
        return "未找到 AGENTS.md（查找位置: 当前目录、workspace；创建后重启生效）"

    def _session_summaries(self) -> list[dict]:
        """从 sqlite 会话库取每个会话的摘要（新→旧：时间/事件数/首条用户消息）。"""
        from datetime import datetime

        items = []
        for s in SessionLog.list_sessions(self.sessions_dir):
            try:
                mtime = datetime.fromisoformat(s["last_ts"]).astimezone().strftime("%m-%d %H:%M")
            except ValueError:
                mtime = "--/-- --:--"
            items.append({
                "id": s["id"],
                "events": s["events"],
                "mtime": mtime,
                "preview": s["preview"],
                "last": s["last"],
                "is_sub": s["is_sub"],
            })
        return items

    def cmd_sessions(self) -> str:
        items = [s for s in self._session_summaries() if not s["is_sub"]]
        if not items:
            return "（无历史会话）"
        current = self.session_log.session_id if self.session_log else ""
        lines = []
        for idx, s in enumerate(items, 1):
            mark = " ← 当前" if s["id"] == current else ""
            lines.append(f"  {idx:>3}. {s['id']}  {s['mtime']}  {s['events']:>3} 事件  {s['preview']}{mark}")
        return (
            "历史会话（新→旧）:\n" + "\n".join(lines)
            + f"\n恢复方式: /resume <序号|会话id>"
        )

    def _resolve_session_choice(self, choice: str) -> str | None:
        """/resume 参数 → 会话 id（序号按 /sessions 列表顺序；找不到返回 None）。"""
        choice = choice.strip()
        items = [s for s in self._session_summaries() if not s["is_sub"]]
        if choice.isdigit():
            n = int(choice)
            if 1 <= n <= len(items):
                return items[n - 1]["id"]
            return None
        # 直接给 id：子会话（-subN）不允许恢复
        for s in items:
            if s["id"] == choice:
                return s["id"]
        return None

    def cmd_resume(self, choice: str) -> str:
        sid = self._resolve_session_choice(choice)
        if sid is None:
            return f"找不到会话 {choice!r}（先 /sessions 看序号）"
        if self.session_log and sid == self.session_log.session_id:
            return f"当前已是会话 {sid}"
        events = self.resume_session(sid)
        return f"已恢复会话 {sid}（{len(events)} 个事件）\n继续对话即可；/events 查看全部历史"

    def _fetch_models(self) -> list[str]:
        """向网关拉取可用模型列表（失败返回空，命令仍可用）。"""
        import httpx

        try:
            headers = {}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            response = httpx.get(
                f"{self._base_url.rstrip('/')}/models",
                headers=headers,
                trust_env=False,
                timeout=5,
            )
            return [m.get("id", "") for m in response.json().get("data", []) if m.get("id")]
        except Exception:
            return []

    # ---- models.json：多套模型配置的持久化 ----

    def _load_models_config(self) -> tuple[str | None, dict[str, dict]]:
        """读 models.json（坏格式 fail loud，由调用方转提示）。"""
        return load_models_file(self._models_file)

    def _save_models_config(self, current: str | None, profiles: dict[str, dict]) -> None:
        save_models_file(self._models_file, current, profiles)

    async def _test_model(
        self, base_url: str, api_key: str, model: str, provider: str = "openai"
    ) -> tuple[bool, str]:
        """用新配置发一个最小请求，验证通不通。"""
        if provider == "ollama":
            test_provider = OllamaProvider(model_name=model, base_url=base_url)
        else:
            test_provider = OpenAICompatProvider(
                model_name=model, base_url=base_url, api_key=api_key
            )

        async def consume() -> bool:
            request = LLMRequest(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=8,
            )
            async for _chunk in test_provider.stream(request):
                return True
            return False

        try:
            got = await asyncio.wait_for(consume(), timeout=20)
            return (True, "连通正常") if got else (False, "服务器返回为空（无任何流内容）")
        except asyncio.TimeoutError:
            return False, "连接超时（20s）"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _apply_model_config(self, name: str, entry: dict) -> None:
        """用一份完整配置重建 llm 服务（换 url/key/model/provider 全都生效）。"""
        base_url = str(entry.get("base_url", "")).rstrip("/")
        api_key, _, _ = _resolve_profile_api_key(entry)  # 密钥走 api_key_env 指针，不存文件
        model = str(entry.get("model", ""))
        provider = str(entry.get("provider", "openai"))
        self._base_url = base_url
        self._api_key = api_key
        self._provider_kind = provider
        if provider == "ollama":
            llm = OllamaProvider(model_name=model, base_url=base_url)
        else:
            llm = OpenAICompatProvider(model_name=model, base_url=base_url, api_key=api_key)
        self.ctx.set_service("llm", llm)

    async def cmd_model(self, arg: str) -> str:
        """/model：无参列出；/model add 新增（测通后保存并设为启动配置）；/model <名称|模型名> 切换。"""
        provider = self.ctx.get_service("llm")
        arg = arg.strip()
        try:
            startup_current, profiles = self._load_models_config()
        except ValueError as exc:
            return f"models.json 解析失败: {exc}（文件: {self._models_file}，修复后重试）"

        # ---- 新增配置：交互填写 → 测连通 → 保存并切换 ----
        if arg == "add":
            print("新增模型配置（ollama 无需 api-key，可留空）：")
            name = input("  配置名称（如 my-gw / local-llama）：").strip()
            provider = input("  provider [openai/ollama]（默认 openai）：").strip().lower() or "openai"
            if provider not in ("openai", "ollama"):
                return f"已取消（未知 provider: {provider}）"
            default_url = OLLAMA_BASE_URL_EXAMPLE if provider == "ollama" else "http://127.0.0.1:10000/v1"
            base_url = input(f"  base_url（默认 {default_url}）：").strip() or default_url
            model = input("  模型名（如 chat-lite / llama3.1）：").strip()
            api_key = input("  api-key（ollama 可留空）：").strip()
            if not all((name, base_url, model)):
                return "已取消（名称/地址/模型不能为空）"
            if provider != "ollama" and not api_key:
                return "已取消（openai 需要 api-key）"
            print(f"  测试连通: {base_url} @ {model} …")
            ok, detail = await self._test_model(base_url, api_key, model, provider)
            if not ok:
                return f"✗ 未通过，不保存。原因: {detail}"
            # 密钥不进 models.json：存入核心 .env，配置里只留 api_key_env 指针
            env_name = ""
            if provider != "ollama" and api_key:
                env_name = (
                    input(f"  api-key 存入哪个 env 变量（默认 {_DEFAULT_API_KEY_ENV}，写入核心 .env）：").strip()
                    or _DEFAULT_API_KEY_ENV
                )
            profiles[name] = {
                "base_url": base_url,
                "model": model,
                "provider": provider,
            }
            if env_name:
                profiles[name]["api_key_env"] = env_name
                env_path = self._models_file.parent / ".env"
                try:
                    upsert_env_file(env_path, env_name, api_key)
                except OSError as exc:
                    return f"已测通，但密钥写入 {env_path} 失败: {exc}（配置未保存）"
            self._save_models_config(name, profiles)  # 记为启动配置，下次启动自动使用
            self._apply_model_config(name, profiles[name])
            return (
                f"✓ [{name}] 已保存并切换（已设为启动配置，重启自动生效）: {model} @ {base_url}\n"
                f"  api-key 已写入 {env_path} 的 {env_name}（models.json 只留指针，不再存明文）"
            )

        if not arg:
            available = self._fetch_models()
            current = provider.model_name
            lines = [
                f"当前模型: {current}",
                f"当前网关: {self._base_url}",
                f"当前 provider: {self._provider_kind}",
            ]
            if available:
                lines.append("网关可用模型:")
                lines += [f"  - {m}" + (" ← 当前" if m == current else "") for m in available]
            else:
                lines.append("（网关模型列表获取失败，可直接指定名称切换）")
            if profiles:
                lines.append(f"已保存配置（{self._models_file.name}）:")
                for name, entry in profiles.items():
                    running = " ← 当前" if entry.get("model") == current and entry.get("base_url") == self._base_url else ""
                    startup = " ← 启动配置" if name == startup_current else ""
                    key_src = entry.get("api_key_env") or ("内联明文(旧格式)" if entry.get("api_key") else "-")
                    lines.append(
                        f"  - {name}: {entry.get('model')} @ {entry.get('base_url')}"
                        f"  key←{key_src}{running}{startup}"
                    )
            lines.append("切换: /model <模型名|配置名>（配置切换会记为启动配置，重启生效）   新增: /model add")
            return "\n".join(lines)

        # ---- 切换：已保存配置 → 重建 provider 并记为启动配置；否则只换模型名 ----
        if arg in profiles:
            self._apply_model_config(arg, profiles[arg])
            entry = profiles[arg]
            try:
                self._save_models_config(arg, profiles)
            except OSError as exc:
                return f"已切换到配置 [{arg}]，但启动配置写入失败: {exc}"
            return (
                f"已切换到配置 [{arg}]: {entry.get('model')} @ {entry.get('base_url')}\n"
                f"  已记为启动配置（{self._models_file}），重启自动生效"
            )

        old = provider.model_name
        provider.model_name = arg
        return f"模型已切换: {old} → {arg}（下一轮对话生效）"

    async def shutdown(self) -> None:
        """卸载插件（含异步 disposer），最后关 Context。"""
        await self.host.aunmount_all()
        self.ctx.unload_all()


# 模型偶发把工具调用语法当正文输出（如 DeepSeek 的 <｜DSML｜ calls> /
# <invoke name="..."> 标记），最终答复会变成一段协议碎片。收尾时剥掉
# 这类块，只保留真正的答复文本。
_TOOL_MARKUP_BLOCK = re.compile(
    r"<｜DSML｜ calls>.*?</｜DSML｜ calls>", re.DOTALL
)


def _strip_tool_markup(text: str) -> str:
    """剥掉答复里误输出的工具调用标记块（2026-11-29 GAIA 实测泄漏）。"""
    if not text:
        return text
    cleaned = _TOOL_MARKUP_BLOCK.sub("", text)
    return cleaned.strip()


async def run_once(app: App, prompt: str, plain: bool) -> str:
    """headless：一轮问答后返回。

    异常兜底（2026-11-29 GAIA 实测）：LLM 流中断（StreamStallError）、
    上下文超限（HTTP 400）等异常此前会穿透整个进程，answer 为空、退出码
    非 0——已经做的大量工作全部丢失。这里捕获并输出**可见的占位答复**：
    评测/调用方至少知道"本轮异常终止、做到哪一步"，而不是无信息的失败。
    """
    app.new_session()
    await app.mount_external_plugins()
    assert app.agent is not None

    try:
        if plain:
            answer = await app.agent.run_turn(prompt)
        else:
            disposers = _install_live_display(app, color=app._color)
            try:
                answer = await app.agent.run_turn(prompt)
            finally:
                for disposer in disposers:
                    disposer()
            print()  # 流结束后换行
    except Exception as exc:  # noqa: BLE001 —— 兜底必须宽
        logger.error("run_turn 异常终止: %s: %s", type(exc).__name__, exc)
        # 用会话日志回放最近的 assistant 文本（异常前已产出的内容不丢失）。
        final = ""
        try:
            events = app.agent.recent_assistant_text()
            final = events or ""
        except Exception:  # noqa: BLE001
            final = ""
        head = _strip_tool_markup(final)[:400]
        detail = f"{type(exc).__name__}: {exc}"
        if len(detail) > 300:
            detail = detail[:300] + "…"
        answer = (
            "[本轮异常终止] "
            f"运行中断（{detail}）。"
            + (f"中断前已产出的内容摘录：{head}" if head else "中断前未产出最终答复文本。")
        )
    return _strip_tool_markup(answer)


def _install_live_display(app: App, *, color: bool) -> list:
    """订阅实时过程事件：文本流 + 工具调用/结果单行显示。

    行中状态跟踪：助手文本流打印后行未结束，工具行前补一个换行，
    避免工具行粘在半截正文后面；连续工具行之间则不空行。
    """
    stream_active = False

    async def on_stream(chunk) -> None:
        nonlocal stream_active
        if getattr(chunk, "type", "") == "text":
            stream_active = True
            print(chunk.text, end="", flush=True)

    async def on_tool_started(payload: dict) -> None:
        nonlocal stream_active
        prefix = "\n" if stream_active else ""
        stream_active = False
        print(f"{prefix}{render_tool_started(payload, color=color)}", flush=True)

    async def on_tool_result(payload: dict) -> None:
        print(render_tool_result(payload, color=color), flush=True)

    async def on_subagent_waiting(payload: dict) -> None:
        nonlocal stream_active
        prefix = "\n" if stream_active else ""
        stream_active = False
        ids = ", ".join(payload.get("agent_ids") or [])
        print(f"{prefix}… 主代理挂起，等待后台子代理完成（{ids}）", flush=True)

    return [
        app.ctx.on("assistant/stream", on_stream),
        app.ctx.on("tool/started", on_tool_started),
        app.ctx.on("tool/result", on_tool_result),
        app.ctx.on("subagent/waiting", on_subagent_waiting),
    ]


def _welcome(app: App) -> str:
    sid = app.session_log.session_id if app.session_log else "-"
    return (
        f"会话: {sid} | 工具: {len(app.registry.schema())} | 插件: {len(app.host.mounted)}\n"
        f"输入 /help 查看命令；/exit 退出"
    )


async def repl(app: App, plain: bool, session_id: str | None) -> None:
    if session_id:
        events = app.resume_session(session_id)
        print(f"已恢复会话 {session_id}（{len(events)} 个事件）")
    else:
        app.new_session()
    await app.mount_external_plugins()
    for warning in app._load_warnings:
        print(f"[插件] ⚠ {warning}")
    print(_welcome(app))

    disposers: list = []
    if not plain:
        disposers = _install_live_display(app, color=app._color)

    # F-Ctrl+C 可中断：SIGINT handler 里的取消是线程安全的
    # （call_soon_threadsafe 投递到 loop）。运行中 → 取消当前 turn；
    # 空闲 → 恢复默认行为正常退出。
    loop = asyncio.get_running_loop()
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum, frame) -> None:
        task = turn_task
        if task is not None and not task.done():
            loop.call_soon_threadsafe(task.cancel)
            loop.call_soon_threadsafe(
                lambda: print("\n（正在中断本次运行…）")
            )
            return
        # 空闲：恢复默认 handler 并自投递 SIGINT → 走原有退出路径
        signal.signal(signal.SIGINT, prev_sigint)
        os.kill(os.getpid(), signal.SIGINT)

    signal.signal(signal.SIGINT, _sigint_handler)

    commands = {
        "/help": lambda: _HELP,
        "/tools": app.cmd_tools,
        "/plugins": app.cmd_plugins,
        "/sessions": app.cmd_sessions,
        "/prompt": app.cmd_prompt,
        "/permissions": app.cmd_permissions,
    }

    # E-可中断运行：turn 跑在 task 里，输入移到线程池（不阻塞 loop）——
    # 模型运行中用户仍可输入，/stop 触发 task.cancel() 中断本次运行。
    turn_task: asyncio.Task | None = None

    async def _finish_turn_task() -> tuple[bool, str | None, Exception | None]:
        """等待/收割 turn task，返回 (was_cancelled, answer, error)。"""
        nonlocal turn_task
        assert turn_task is not None
        try:
            answer = await turn_task
            return False, answer, None
        except asyncio.CancelledError:
            return True, None, None
        except Exception as exc:
            return False, None, exc
        finally:
            turn_task = None

    while True:
        # 1) 上一轮 turn 若已跑完，在此收割结果（流式正文已实时打过）
        if turn_task is not None and turn_task.done():
            cancelled, answer, error = await _finish_turn_task()
            if cancelled:
                print("\n[已中断本次运行]")
            elif error is not None:
                print(f"[出错] {type(error).__name__}: {error}")
            elif plain:
                print(f"助手> {answer}")
            else:
                print()

        # 2) 收输入（to_thread：loop 不被阻塞，turn 运行中也能读到用户输入）
        prompt = "\n你> " + ("（运行中，输入 /stop 中断）" if turn_task else "")
        try:
            line = await asyncio.to_thread(input, prompt)
        except (EOFError, KeyboardInterrupt):
            if turn_task is not None and not turn_task.done():
                turn_task.cancel()
            print("\n再见。")
            break
        line = line.strip()
        if line:
            # 斜杠命令宽容归一化：/ plugins、/resume  3 这类多空格输入也能命中
            # （只对 / 开头的命令输入生效，普通对话不受影响）
            line = " ".join(line.split())
        if not line:
            continue

        # 3) /stop：中断正在运行的 turn（取消任务；agent_loop 的 finally
        #    会落 turn/end 事件，中断也完整入日志）
        if line == "/stop":
            if turn_task is None or turn_task.done():
                print("当前没有正在运行的回合")
            else:
                turn_task.cancel()
                cancelled, _, error = await _finish_turn_task()
                if cancelled:
                    print("[已中断本次运行]")
                elif error is not None:
                    print(f"[出错] 中断时发生异常: {error}")
            continue

        # 4) turn 运行中：斜杠命令照常执行（loop 空闲），新对话则拒绝
        if turn_task is not None and not turn_task.done() and not line.startswith("/"):
            print("（本轮运行中——输入 /stop 中断后再发新消息）")
            continue

        if line in ("/exit", "/quit"):
            if turn_task is not None and not turn_task.done():
                turn_task.cancel()               # 退出时中断运行中的回合
            print("\n再见。")
            break
        if line == "/clear":
            app.new_session()
            print(f"新会话: {app.session_log.session_id}")
            continue
        if line.startswith("/resume"):
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                print("用法: /resume <序号|会话id>（先 /sessions 看列表）")
            else:
                print(app.cmd_resume(parts[1]))
            continue
        if line.startswith("/model"):
            parts = line.split(maxsplit=1)
            print(await app.cmd_model(parts[1] if len(parts) > 1 else ""))
            continue
        if line == "/agents":
            print(app.cmd_agents())
            continue
        if line.startswith("/permissions"):
            parts = line.split(maxsplit=1)
            print(app.cmd_permissions(parts[1] if len(parts) > 1 else ""))
            continue
        if line.startswith("/events"):
            parts = line.split(maxsplit=1)
            print(app.cmd_events(parts[1] if len(parts) > 1 else ""))
            continue
        if line.startswith("/mcp"):
            parts = line.split(maxsplit=1)
            print(await app.cmd_mcp(parts[1] if len(parts) > 1 else ""))
            continue
        if line.startswith("/plugins"):
            parts = line.split()
            if len(parts) == 3 and parts[1] in ("on", "off"):
                result = await (
                    app.cmd_plugin_on(parts[2]) if parts[1] == "on"
                    else app.cmd_plugin_off(parts[2])
                )
                print(result)
            else:
                print(app.cmd_plugins())
                print("用法: /plugins on <name> | /plugins off <name>")
            continue
        if line.startswith("/skills"):
            parts = line.split(maxsplit=1)
            print(app.cmd_skills(parts[1] if len(parts) > 1 else ""))
            continue
        if line in commands:
            print(commands[line]())
            continue
        if line.startswith("/"):
            print(f"未知命令 {line}（/help 查看）")
            continue

        # 对话：turn 跑在 task 里（非阻塞）——结果在循环顶收割；
        # 运行中可输入 /stop 中断（见循环顶的 /stop 分支）
        assert app.agent is not None
        if plain:
            # plain 模式无流式渲染，保持同步语义（跑完直接看结果）
            try:
                answer = await app.agent.run_turn(line)
                print(f"助手> {answer}")
            except Exception as exc:
                logger.exception("turn 失败")
                print(f"[出错] {type(exc).__name__}: {exc}")
        else:
            turn_task = asyncio.create_task(app.agent.run_turn(line))

    for disposer in disposers:
        disposer()
    await app.shutdown()


_HELP = """可用命令:
  /help      显示本帮助
  /tools     列出装载的工具
  /plugins   插件清单；/plugins on|off <name> 运行时启停（写回 plugins.json）
  /mcp       MCP server 状态表；/mcp on|off <server> 运行时启停
  /skills    技能清单（名称/简述/来源）；/skills refresh 热刷新
  /permissions 审批策略（auto/strict/off）；/permissions clear 清"同类允许"记忆
  /prompt    提示词预算体检（system prompt 各段 + tools schema 字符占用）
  /events    查看当前会话事件序列（树状人类可读；/events json 看原始 JSONL）
  /sessions  列出历史会话（带序号/时间/事件数/首句预览）
  /resume N  恢复第 N 号历史会话（也可用 /resume <会话id>）
  /model     查看/切换模型（无参列出；/model <配置名> 切换并记为启动配置，重启生效）
  /model add 新增模型配置（填 api-key/url/模型名，测通后保存，密钥写入核心 .env）
  /agents    查看已加载的 AGENTS.md 项目须知
  /stop      中断当前正在运行的回合（Ctrl+C 同效）
  /clear     开新会话
  /exit      退出（空闲时 Ctrl+C 同效；运行中第一次 Ctrl+C = 中断当前回合）"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # src/agent_framework/cli.py → 项目根 = parents[2]（agent_framework, src, root）
    root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        prog="agent_framework",
        description="deepseek-harness-python CLI / REPL",
    )
    parser.add_argument("--prompt", help="headless 模式：跑一轮即退出")
    parser.add_argument("--session", help="REPL 模式下恢复指定会话 id")
    parser.add_argument("--workspace", default=str(root / "workspace"), help="fs/shell 工作区")
    parser.add_argument("--sessions", default=str(root / "sessions"), help="会话日志目录")
    parser.add_argument("--skills", default=DEFAULT_SKILLS_DIR,
                        help="技能目录，支持多个（分号分隔），'none' 关闭")
    parser.add_argument("--provider", choices=("openai", "ollama"),
                        default=None,
                        help="LLM provider：openai(兼容网关) 或 ollama(本地无 key)；缺省读 models.json，其次 LLM_PROVIDER，最终 openai")
    parser.add_argument("--model", default=None,
                        help="模型名（优先级: 本参数 > models.json > LLM_MODEL；openai 最终兜底 chat-lite；ollama 必须最终有值）")
    parser.add_argument("--base-url", default=None,
                        help="LLM 基址（优先级: 本参数 > models.json > LLM_BASE_URL；openai 最终兜底 127.0.0.1:10000/v1；ollama 必须最终有值）")
    parser.add_argument("--models-file", default=None,
                        help="多套模型配置文件（默认 项目根/models.json；启动自动读取 current 指定的配置）")
    parser.add_argument("--plugins-dir", default=None,
                        help="外部插件目录：每个子目录一个插件（plugin.json + plugin.py），装载=执行其代码")
    parser.add_argument("--mcp-config", default=None, metavar="FILE",
                        help="MCP 多 server 配置文件（mcp_servers.json）；提供后装载 mcp 插件")
    parser.add_argument("--db-sources", default=None, metavar="FILE",
                        help="数据库工具数据源配置（db_sources.json）；提供后装载 db_tools 插件")
    parser.add_argument("--db-permissions", default=None, metavar="FILE",
                        help="数据库操作权限白名单（db_permissions.json，默认与 db-sources 同目录；不存在自动生成只读模板）")
    parser.add_argument("--plain", action="store_true", help="关闭流式逐字打印与实时过程显示")
    parser.add_argument("--no-web-search", action="store_true",
                        help="不装载 web_search（默认装载：驱动无头浏览器搜索，需 npx/playwright）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # 核心层 env：项目根 .env 只补缺（已存在的环境变量优先，文件只补缺）
    root = Path(__file__).resolve().parents[2]
    apply_env_vars(parse_env_file(root / ".env"))

    workspace = Path(args.workspace)
    models_file = (
        Path(args.models_file) if args.models_file
        else workspace.parent / _MODELS_FILE_NAME
    )
    llm = resolve_startup_llm(
        provider_arg=args.provider,
        model_arg=args.model,
        base_url_arg=args.base_url,
        models_file=models_file,
    )
    if not args.prompt:  # REPL 打印配置来源；headless 保持 stdout 纯净只输出答案
        for note in llm.notes:
            print(note)
        if llm.profile is not None:
            print(
                f"[启动] 模型配置 [{llm.profile}]（models.json）: "
                f"{llm.model} @ {llm.base_url}（provider {llm.provider}）"
            )

    raw_skills = args.skills.strip()
    if raw_skills.lower() in ("none", ""):
        skills_dirs = None
    else:
        skills_dirs = [Path(p) for p in raw_skills.split(";") if p.strip()] or None
    root = Path(__file__).resolve().parents[2]
    app = App(
        workspace=workspace,
        sessions_dir=Path(args.sessions),
        skills_dirs=skills_dirs,
        api_key=llm.api_key,
        base_url=llm.base_url,
        model=llm.model,
        provider=llm.provider,
        models_file=models_file,
        plugins_dir=Path(args.plugins_dir) if args.plugins_dir else None,
        db_sources_file=Path(args.db_sources) if args.db_sources else None,
        db_permissions_file=Path(args.db_permissions) if args.db_permissions else None,
        mcp_config_file=Path(args.mcp_config) if args.mcp_config else os.path.join(root,'mcp_servers.json'),
        color=supports_color() and not args.plain,
        web_search=not args.no_web_search,
    )
    print(f"[工作环境]:{workspace}")

    if args.prompt:
        answer = asyncio.run(run_once(app, args.prompt, plain=args.plain))
        if args.plain:
            print(answer)
        asyncio.run(app.shutdown())
        return

    try:
        asyncio.run(repl(app, plain=args.plain, session_id=args.session))
    except KeyboardInterrupt:
        pass                     # 空闲态 Ctrl+C：repl 内同步清理已完成，这里安静退出
    finally:
        # 异常退出路径的异步收尾兜底（新循环补跑，幂等）
        asyncio.run(app.shutdown())


if __name__ == "__main__":
    main()