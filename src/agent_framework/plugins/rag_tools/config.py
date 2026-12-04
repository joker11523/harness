"""rag_tools 配置：知识库定义（rag_sources.json）+ 权限白名单（rag_permissions.json）。

## 契约

rag_sources.json（必传，不存在则插件不装载）::

    {
      "kbs": {
        "self_docs": {
          "corpus_path": "kb/self_docs",
          "store": {"type": "pgvector", "host": "127.0.0.1", "port": 5432,
                    "database": "postgres", "user": "postgres",
                    "password_env": "RAG_PG_PASSWORD"},
          "embedding": {"backend": "openai", "base_url": "http://127.0.0.1:10001/v1",
                        "model": "bge-m3", "api_key_env": "EMBED_API_KEY",
                        "dim": 1024}
        }
      }
    }

rag_permissions.json（缺省与数据源同目录；不存在自动生成只读模板）::

    {"version": 1, "default": ["search"], "kbs": {"self_docs": ["search", "index"]}}

## 规则（确定性、fail loud）

- 合法操作全集：``search`` / ``index``；``rag_status`` 是自省，不要求权限。
- 权限文件不存在 → 自动写只读模板再加载（默认安全，宁可拒绝不多给）。
- 坏配置 / 未知操作 / 语料路径逃逸出 workspace / 表名冲突 → 构造期抛错，
  插件不装载，绝不静默降级。
- 凭证不落盘：PG 密码只存环境变量名（``password_env``），embedding 的 API key
  同理（``api_key_env``）；配置文件可安全提交版本库。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

VALID_OPERATIONS = ("search", "index")
VALID_STORE_TYPES = ("pgvector",)
# embedding 后端白名单：均为 OpenAI 兼容协议（共用 OpenAICompatEmbedder），
# 差异只在 base_url/model/api_key_env 配置。新端点按协议接入即可加名。
VALID_EMBEDDING_BACKENDS = ("openai", "siliconflow", "deepseek", "local")

_PERMISSIONS_TEMPLATE = {
    "version": 1,
    "_comment": (
        "rag_tools 权限白名单。合法操作: search / index（rag_status 属自省不要求权限）。"
        "default 是未在 kbs 里单独配置的知识库的权限，缺省只能查（search）；"
        "kbs 里按知识库名（见 rag_sources.json）逐个覆盖。"
    ),
    "default": ["search"],
    "kbs": {},
}


class RagConfigError(Exception):
    """rag 配置的业务失败：坏配置/路径逃逸/未知操作，转 is_error 或构造期抛出。"""


def kb_table_name(kb: str) -> str:
    """知识库名 → pgvector 表名（确定性、白名单字符，防 SQL 注入面）。

    非法字符统一折成 ``_``；数字开头加 ``kb_`` 前缀；空结果 fail loud。
    """
    cleaned = re.sub(r"[^a-z0-9_]+", "_", kb.lower()).strip("_")
    if not cleaned:
        raise RagConfigError(f"知识库名 {kb!r} 无法生成合法表名（请用字母/数字/下划线）")
    if cleaned[0].isdigit():
        cleaned = "kb_" + cleaned
    return f"rag_chunks_{cleaned}"


# ---------------------------------------------------------------------------
# embedding 后端配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingConfig:
    """embedding 后端定义（已解析、已校验）。"""

    backend: str
    base_url: str
    model: str
    dim: int
    api_key_env: str = ""
    timeout: float = 60.0
    trust_env: bool = False  # 默认关：本机网关场景下防系统代理（Clash）劫持

    @classmethod
    def from_dict(cls, data: dict, where: str) -> "EmbeddingConfig":
        if not isinstance(data, dict):
            raise RagConfigError(f"{where} 的 embedding 配置必须是 JSON 对象")
        backend = data.get("backend")
        if backend not in VALID_EMBEDDING_BACKENDS:
            raise RagConfigError(
                f"{where} 的 embedding.backend 必须是 {', '.join(VALID_EMBEDDING_BACKENDS)}，"
                f"实际: {backend!r}"
            )
        base_url = data.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise RagConfigError(f"{where} 缺少 embedding.base_url")
        model = data.get("model")
        if not isinstance(model, str) or not model.strip():
            raise RagConfigError(f"{where} 缺少 embedding.model")
        dim = data.get("dim")
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise RagConfigError(
                f"{where} 的 embedding.dim 必须是正整数（向量维度，须与模型实际输出一致）"
            )
        api_key_env = data.get("api_key_env", "")
        if api_key_env is None:
            api_key_env = ""
        if not isinstance(api_key_env, str):
            raise RagConfigError(f"{where} 的 embedding.api_key_env 必须是字符串（环境变量名）")
        timeout = data.get("timeout", 60.0)
        try:
            timeout = float(timeout)
        except (TypeError, ValueError):
            raise RagConfigError(f"{where} 的 embedding.timeout 必须是数字") from None
        if timeout <= 0:
            raise RagConfigError(f"{where} 的 embedding.timeout 必须 > 0")
        trust_env = data.get("trust_env", False)
        if not isinstance(trust_env, bool):
            raise RagConfigError(f"{where} 的 embedding.trust_env 必须是布尔值")
        return cls(
            backend=backend,
            base_url=base_url.strip(),
            model=model.strip(),
            dim=dim,
            api_key_env=api_key_env,
            timeout=timeout,
            trust_env=trust_env,
        )


# ---------------------------------------------------------------------------
# pgvector 存储配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreConfig:
    """pgvector 连接定义（已解析、已校验）。"""

    type: str
    host: str
    port: int
    database: str
    user: str
    password_env: str

    @classmethod
    def from_dict(cls, data: dict, where: str) -> "StoreConfig":
        if not isinstance(data, dict):
            raise RagConfigError(f"{where} 的 store 配置必须是 JSON 对象")
        stype = data.get("type")
        if stype not in VALID_STORE_TYPES:
            raise RagConfigError(
                f"{where} 的 store.type 必须是 {', '.join(VALID_STORE_TYPES)}，实际: {stype!r}"
            )
        host = data.get("host", "127.0.0.1")
        port = data.get("port", 5432)
        database = data.get("database")
        user = data.get("user")
        password_env = data.get("password_env")
        for key, value in (
            ("database", database),
            ("user", user),
            ("password_env", password_env),
        ):
            if not isinstance(value, str) or not value.strip():
                raise RagConfigError(f"{where} 的 store 缺少必填字段 {key}")
        try:
            port = int(port)
        except (TypeError, ValueError):
            raise RagConfigError(f"{where} 的 store.port 必须是整数") from None
        return cls(
            type=stype,
            host=str(host),
            port=port,
            database=database,
            user=user,
            password_env=password_env,
        )


# ---------------------------------------------------------------------------
# 知识库定义
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KbConfig:
    """一个知识库的完整定义（已解析、已校验、表名已派生）。"""

    name: str
    corpus_path: Path  # 绝对路径，且必在 workspace 内
    table: str
    store: StoreConfig
    embedding: EmbeddingConfig

    @classmethod
    def from_dict(cls, name: str, data: dict, workspace: Path) -> "KbConfig":
        if not isinstance(data, dict):
            raise RagConfigError(f"知识库 {name!r} 的配置必须是 JSON 对象")

        raw_corpus = data.get("corpus_path")
        if not isinstance(raw_corpus, str) or not raw_corpus.strip():
            raise RagConfigError(f"知识库 {name!r} 缺少 corpus_path（语料根目录，相对 workspace）")
        corpus = Path(raw_corpus)
        if not corpus.is_absolute():
            corpus = workspace / corpus
        corpus_resolved = corpus.resolve()
        workspace_resolved = workspace.resolve()
        # 路径守卫：语料根必须落在 workspace 内（防配置里写绝对路径翻出工作区）
        if not corpus_resolved.is_relative_to(workspace_resolved):
            raise RagConfigError(
                f"知识库 {name!r} 的 corpus_path {raw_corpus!r} 解析后越出 workspace"
                f"（{corpus_resolved} 不在 {workspace_resolved} 内）——路径逃逸，拒绝装载"
            )

        store = StoreConfig.from_dict(data.get("store"), f"知识库 {name!r}")
        embedding = EmbeddingConfig.from_dict(data.get("embedding"), f"知识库 {name!r}")
        return cls(
            name=name,
            corpus_path=corpus_resolved,
            table=kb_table_name(name),
            store=store,
            embedding=embedding,
        )


def load_kbs(path: str | Path, workspace: str | Path) -> dict[str, KbConfig]:
    """读知识库定义文件；不存在/坏格式 fail loud（不给静默空配置）。"""
    file = Path(path)
    if not file.is_file():
        raise RagConfigError(f"知识库定义文件不存在: {file}")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RagConfigError(f"知识库定义文件无法解析: {file} ({exc})") from exc
    raw = data.get("kbs") if isinstance(data, dict) else None
    if not isinstance(raw, dict) or not raw:
        raise RagConfigError(f"知识库定义文件必须含非空 kbs 对象（每项一个知识库）: {file}")

    workspace_path = Path(workspace)
    kbs: dict[str, KbConfig] = {}
    tables: dict[str, str] = {}
    for name, cfg in raw.items():
        kb = KbConfig.from_dict(name, cfg, workspace_path)
        # 表名冲突检测：不同知识库名折算出同一表名 → 提前暴露（如 "a-b" 与 "a_b"）
        if kb.table in tables:
            raise RagConfigError(
                f"知识库 {name!r} 与 {tables[kb.table]!r} 派生出同一张表 {kb.table}"
                f"——请改用可区分的知识库名"
            )
        tables[kb.table] = name
        kbs[name] = kb
    return kbs


# ---------------------------------------------------------------------------
# 权限白名单
# ---------------------------------------------------------------------------


class KbPermissionsError(Exception):
    """权限文件的业务失败：损坏/未知操作名等，转 is_error 或构造期抛出。"""


@dataclass(frozen=True)
class KbPermissions:
    """已解析的权限白名单（纯数据 + 查询方法，不做 IO）。"""

    default: tuple[str, ...]
    kbs: dict[str, tuple[str, ...]]

    @classmethod
    def load(cls, path: str | Path) -> "KbPermissions":
        """读权限文件；不存在则先写只读模板再加载（默认安全）。"""
        file = Path(path)
        if not file.is_file():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(
                json.dumps(_PERMISSIONS_TEMPLATE, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KbPermissionsError(f"权限文件无法解析: {file} ({exc})") from exc
        if not isinstance(data, dict):
            raise KbPermissionsError(f"权限文件必须是 JSON 对象: {file}")
        return cls(
            default=cls._parse_ops(data.get("default", ["search"]), "default", file),
            kbs={
                str(name): cls._parse_ops(ops, f"kbs.{name}", file)
                for name, ops in dict(data.get("kbs", {})).items()
            },
        )

    @staticmethod
    def _parse_ops(raw, where: str, file: Path) -> tuple[str, ...]:
        if not isinstance(raw, list):
            raise KbPermissionsError(
                f"权限文件的 {where} 必须是操作名数组（如 [\"search\"]）: {file}"
            )
        ops: list[str] = []
        for item in raw:
            if not isinstance(item, str) or item not in VALID_OPERATIONS:
                raise KbPermissionsError(
                    f"权限文件 {where} 出现未知操作 {item!r}——"
                    f"合法操作: {', '.join(VALID_OPERATIONS)}: {file}"
                )
            ops.append(item)
        return tuple(ops)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def allowed_operations(self, kb: str) -> tuple[str, ...]:
        """某知识库允许的操作（kbs 覆盖 > default > 只读兜底）。"""
        return self.kbs.get(kb, self.default or ("search",))

    def allows(self, kb: str, operation: str) -> bool:
        return operation in self.allowed_operations(kb)

    def denied_message(self, kb: str, operation: str) -> str:
        allowed = self.allowed_operations(kb)
        return (
            f"权限拒绝: 知识库 {kb!r} 不允许 {operation} 操作"
            f"（当前允许: {', '.join(allowed) or '无'}）——"
            "如需放开，请在 rag_permissions.json 中为该知识库补充该操作"
        )

    def describe(self) -> dict:
        """自省输出（模型先知道边界，减少无效调用）。"""
        return {
            "valid_operations": list(VALID_OPERATIONS),
            "default": list(self.default or ("search",)),
            "kbs": {name: list(ops) for name, ops in self.kbs.items()},
        }


__all__ = [
    "VALID_OPERATIONS",
    "VALID_STORE_TYPES",
    "VALID_EMBEDDING_BACKENDS",
    "RagConfigError",
    "KbPermissionsError",
    "EmbeddingConfig",
    "StoreConfig",
    "KbConfig",
    "KbPermissions",
    "kb_table_name",
    "load_kbs",
]
