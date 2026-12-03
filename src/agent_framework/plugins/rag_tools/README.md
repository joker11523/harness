# rag_tools 本地知识库检索插件

基于 **pgvector + OpenAI 兼容 embedding** 的本地知识库语义检索：标题感知切块 → 批量向量化 → 精确 KNN 检索 → 带引用回答。全套本地化（PG 本机容器 + embedding 走本地网关），数据不出网。

## 工具（3 个）

| 工具 | 权限要求 | 说明 |
|---|---|---|
| `rag_search` | search | 语义检索 top-k（带来源路径/标题链/相似度分，单块正文截 500 字省上下文） |
| `rag_index` | index | 幂等索引：文件 sha256 比对，未变跳过、变更整文档替换；v1 支持 `.md/.markdown/.txt` |
| `rag_status` | 无 | 自省：知识库统计 + 配置摘要 + 权限边界（调库前先看，减少被拒） |

## 安全模型（三层防线，确定性可审计）

1. **操作白名单**（`rag_permissions.json`）：默认只读（search）；每次调用先查白名单，拒绝在打库之前发生；`rag_status` 属自省不要求权限。
2. **路径守卫**：`rag_index` 的 path 解析后必须落在该知识库语料根内；语料根在装载期就校验必须位于 workspace 内——双重围栏，越界即拒。
3. **凭证不落盘**：PG 密码与 embedding API key 都只存环境变量名（`password_env` / `api_key_env`），实际值放插件目录内的 `.env`（见下节），不进系统环境变量；配置文件可安全提交版本库。

## 确定性约定

- **精确 KNN 不建 HNSW**：全量扫描保证同输入同结果（可审计）；个人知识库规模（<10 万块）毫秒级，规模大了再补 `hnsw` 索引；
- **幂等索引**：内容哈希比对（未变 `skipped_unchanged`），变更整文档删旧插新并回报 `chunks_removed` 对账；
- **维度守卫**：配置 dim ↔ 建表 `vector(dim)` ↔ 返回向量校验三处一致，不符 fail loud；
- **坏配置不装载**：未知后端/路径逃逸/表名冲突/未知操作 → 构造期抛错。

## 配置文件（两份，均 JSON / UTF-8）

**知识库定义** `rag_sources.json`（必传，不存在则插件不装载）：

```json
{
  "kbs": {
    "self_docs": {
      "corpus_path": "corpus/self_docs",
      "store": {"type": "pgvector", "host": "127.0.0.1", "port": 5432,
                 "database": "postgres", "user": "postgres",
                 "password_env": "RAG_PG_PASSWORD"},
      "embedding": {"backend": "openai", "base_url": "http://127.0.0.1:10001/v1",
                     "model": "bge-m3", "api_key_env": "EMBED_API_KEY", "dim": 1024}
    }
  }
}
```

- `corpus_path` 相对 workspace，解析后必须落在 workspace 内；
- `api_key_env` 可省（本地网关免鉴权场景）；`trust_env` 默认 `false`——**防系统代理（Clash）劫持 127.0.0.1 请求**；
- `dim` 必须与 embedding 模型实际输出维度一致（bge-m3=1024）。

**权限白名单** `rag_permissions.json`（缺省与定义文件同目录；不存在自动生成只读模板）：

```json
{
  "version": 1,
  "default": ["search"],
  "kbs": {"self_docs": ["search", "index"]}
}
```

- 合法操作：`search` / `index`（`rag_status` 归自省）；`kbs` 未列出的知识库用 `default`（缺省只读兜底）；
- 坏文件 / 未知操作 / 配置了不存在的知识库 → 构造期 fail loud，插件不装载。

## 依赖

```powershell
pip install "agent-framework[pgsql]"    # psycopg2-binary
```

- **pgvector 服务端**：`docker run -d --name pgvector -e POSTGRES_PASSWORD=<密码> -v pgvector_data:/var/lib/postgresql/data -p 5432:5432 pgvector/pgvector:pg16`，首次使用需超级用户执行 `CREATE EXTENSION IF NOT EXISTS vector`（插件遇扩展缺失会给出带原因的明确报错）；密码填进本目录 `.env` 的 `RAG_PG_PASSWORD`；
- **embedding 端点**：任何 OpenAI 兼容 `/v1/embeddings` 服务；网关需要鉴权时把 key 填进插件 env 的 `EMBED_API_KEY` 并在 rag_sources.json 里写 `"api_key_env": "EMBED_API_KEY"`；测试用 MockTransport 假端点，不联网。

## 用法

```python
from agent_framework.plugins.rag_tools import RagTools

plugin = RagTools(kbs_file="rag_sources.json",
                 permissions_file="rag_permissions.json",
                 workspace="./workspace")
dispose = plugin.setup(ctx)   # 注册 3 个工具；dispose() 整组撤销
```

CLI：作为文件夹插件由 `--plugins-dir` 装载（`create_plugin(config)` 从 config 取 `rag_sources_file` / `rag_permissions_file` / `workspace`）。

全链路演示：`examples/run_rag_agent.py`（自动播种语料=本仓库文档 + 生成配置 + 先索引后问答）。

## 结果约定

- `rag_search`：`{"kb", "results": [{rank, score, source_path, heading_path, chunk_seq, text}], "result_count", "total_indexed", "embedding"}`；
- `rag_index`：`{"kb", "indexed_files", "skipped_unchanged", "chunks_added", "chunks_removed", "errors"}`（errors 为逐文件读取/解码失败清单，不中断其余文件）；
- `rag_status`：`{"kbs": [{name, corpus_path, store, embedding, operations, docs, chunks, last_indexed}], "permissions"}`；
- 一切业务失败（权限拒绝 / 未知知识库 / 路径越界 / 检索失败 / embedding 失败）→ `RagError` → `is_error=True` 结果回灌模型。

## 目录约定

- `plugin.py`：插件实现 + `create_plugin` 工厂
- `config.py`：定义/权限文件加载校验（fail loud）
- `chunking.py`：标题感知切块器（围栏保护 + 滑窗重叠，纯函数确定性）
- `embedding.py`：后端协议 + OpenAI 兼容实现
- `vectorstore.py`：pgvector 存储（精确 KNN + 幂等 upsert + 自愈建表）
- `plugin.json`：清单
- `env.example`：插件 env 模板（实际 `.env` 在本目录，gitignore 排除）

> AI生成
