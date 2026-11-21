# deepseek-harness-python 项目规划

> 目标：用 Python 复刻 DeepSeek Harness 的**核心内核骨架**，作为你（自研 agent 框架底座）。不做 Web / 桌面 / SDK。
> 架构思想照搬 Harness 精髓：**一切皆插件、注册即 effect、模型可见 ⟺ 已记录**。

---

## 一、总体定位

对标 Harness 的 **6 个内核包 + 插件框架**，用 Python 原生能力实现。skill / MCP 通过**统一插件协议**接入。

用类比理解整体：**Harness 是一台可拆装的主机；我们只复刻"主板 + 总线 + 调度器"，把 skill / MCP 做成即插即用的扩展卡（每张卡自带电源管理，拔出即断电回滚）**。

**明确不做**（避免贪大失控）：
- Web 前端 / Electron 桌面 / JSON-RPC SDK
- PTC 运行时 / 原生 addon
- 浏览器自动化 / 计算机操作等重工具

---

## 二、目录结构（建议）

```
deepseek-harness-python/
├── pyproject.toml              # uv 管理，包名 agent_framework
├── src/agent_framework/
│   ├── __init__.py             # 导出核心 API
│   ├── context.py              # 事件总线 + service 容器（Cordis ctx 对应）
│   ├── session_log.py          # SessionLog：append-only 事件日志 + 判别联合体
│   ├── loop.py                 # agent-loop：turn/step 驱动
│   ├── system_prompt.py        # prompt 段 + 工具 schema 组装
│   ├── tools.py                # 工具注册表 + 守卫执行管线
│   ├── events.py               # 事件类型定义（pydantic）
│   └── llm/
│       ├── __init__.py
│       ├── base.py             # LLMProvider Protocol（流式）
│       └── openai_compat.py    # OpenAI / DeepSeek 兼容实现（httpx）
├── src/agent_framework/plugins/
│   ├── __init__.py
│   ├── protocol.py             # 插件协议（load/effect/setup）
│   ├── skill.py                # skill 插件装载器
│   └── mcp.py                  # MCP 插件装载器
├── plugins/                    # 第三方插件目录（可配置装载）
├── tests/
├── examples/                   # 可跑的最小 demo
└── TODO.md
```

---

## 三、核心模块逻辑

### 1. 事件上下文（`context.py`）—— 一切皆插件的根基

**职责**：事件订阅/发布 + service 容器 + 副作用（effect）管理。

关键设计点（照搬 Cordis 语义）：

```python
class Context:
    def __init__(self): ...

    # 事件订阅，返回 disposer（撤销函数）
    def on(self, event_name: str, handler) -> Callable[[], None]:
        # 挂到该事件的监听列表；返回的 disposer 从列表移除 handler
        ...

    # effect：注册可逆副作用，返回 disposer
    def effect(self, dispose_fn: Callable[[], None]) -> Callable[[], None]:
        ...

    # 发布事件（按注册顺序同步派发）
    def emit(self, event_name: str, payload): ...

    # 瀑布式事件：handler 必须调用 next() 才能继续下游
    # （对应 Cordis waterfall，用于工具管线/请求钩子）
    def emit_waterfall(self, event_name: str, payload): ...
```

**设计要点**：
- `on()` 返回的 disposer 必须幂等可调用（重复调用无副作用）。
- 插件卸载 = 逐个调用其所有 `effect` disposer，**顺序与注册相反**（LIFO，仿 Cordis 回滚语义）。
- service 容器：`set_service(name, obj)` / `get_service(name)`，插件可替换同名 service。

### 2. Session 事件日志（`session_log.py` + `events.py`）

**职责**：append-only 的 `SessionEvent` 序列，作为**唯一真相**与可审计根。

```python
from pydantic import BaseModel, Field
from typing import Literal, Union

# 用 pydantic DiscriminatedUnion，按 type 判别
class SessionEvent(BaseModel):
    type: Literal[...]
    session_id: str
    seq: int           # 单调递增序号
    ts: float

class TurnStart(SessionEvent):  type: Literal["turn/start"] ...
class TurnEnd(SessionEvent):    type: Literal["turn/end"] ...
class StepStart(SessionEvent):  type: Literal["step/start"] ...
class StepEnd(SessionEvent):    type: Literal["step/end"] ...
class AssistantMessage(SessionEvent): type: Literal["assistant/message"] ...
class UserMessage(SessionEvent):      type: Literal["user/message"] ...
class ToolResult(SessionEvent):  type: Literal["tool/result"] ...
# ...按需扩展
```

`SessionLog` 操作：
- `append(event) -> seq`：写入，序号自增。
- `replay()`：从持久化文件逐条重建（JSONL，`json.dumps` 每行一条）。
- `project_history()`：由日志重建发给模型的 history（保证**模型可见 ⟺ 已记录**）。

**持久化**：`session/<id>.jsonl`，写入即 append，读时逐行解析。

### 3. LLM 适配器缝（`llm/base.py`）

**职责**：定义模型流式调用的统一协议，可替换 provider。

```python
from typing import Protocol, AsyncIterator

class LLMProvider(Protocol):
    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        # 流式返回消息块（reasoning / content / tool_calls）
        ...

# 结构：request = messages + model + tools(schema) + effort
# chunk = delta(text) 或 tool_call(fn, args 累积) 或 finish
```

`openai_compat.py`：用 httpx 调 OpenAI/DeepSeek 兼容 `/chat/completions`（stream=true），把 SSE 解析成 `LLMChunk`。

**要点**：适配器是**可替换服务**，测试用 mock provider，不依赖真实 API key，保证可测试、可审计。

### 4. 工具注册表 + 守卫管线（`tools.py`）

**职责**：工具声明、注册、执行、守卫。

```python
@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict    # JSON Schema 子集

class ToolRegistry:
    def register(self, spec: ToolSpec, fn) -> Callable  # 返回 disposer
    def schema(self) -> list[dict]                      # 组装 tools 给 LLM
    async def execute(self, name: str, args: dict) -> ToolResult
```

**守卫管线**（瀑布式，仿 Harness `tools/pre-execute → execute → post-execute`）：
- `pre-execute`：拦截/审批/改写（如权限检查）—— handler 拒绝则短路。
- `execute`：真正执行。
- `post-execute`：结果后处理（记录、审计）。

每个守卫用 `emit_waterfall`，handler 不 `next()` 即短路。

### 5. system-prompt 组装（`system_prompt.py`）

**职责**：把"系统指令 + 工具 schema + 运行时上下文"组装成发给模型的 prompt。

```python
def assemble(system_sections: list[str], tool_specs: list[dict], runtime_context) -> str:
    # 拼装：固定指令段 + 动态工具说明段 + 运行时事实段
```

### 6. agent-loop（`loop.py`）

**职责**：turn/step 驱动。**step = 一次模型请求 + 它调用的工具**；**turn = 零或多步，直到不再欠任何东西**。

```python
async def run_turn(ctx, session_id, input_text):
    # 1. turn/start 事件
    # 2. 组装 system-prompt + 工具 schema
    # 3. 发 LLM 请求（流式）-> assistant/message
    # 4. 若模型发起 tool_calls：
    #    - pre-execute -> execute -> post-execute
    #    - tool/result 事件
    #    - 把结果回灌给模型 -> 下一步（继续循环）
    # 5. 无工具调用 -> turn/end
```

**要点**：
- 每一步请求前，用 SessionLog 重建 history（保证模型所见可重建）。
- 工具还有请求、或有新输入 → 继续 step；否则结束 turn。
- 异常：step 失败时记录缺失工具结果，回退可恢复状态，不丢日志。

---

## 四、插件协议（`plugins/protocol.py`）—— skill / MCP 的接入点

统一插件接口（skill 和 MCP 都实现它）：

```python
class Plugin:
    name: str
    version: str

    def setup(self, ctx: Context) -> Callable[[], None]:
        # 1. 注册工具 / 服务 / 事件
        # 2. 返回 disposer（卸载时回滚）——必须幂等
        ...

    # 可选：
    def enabled(self, config: dict) -> bool:   # 可配置开关
        ...
```

- **skill 插件**（`skill.py`）：扫描目录下的 `SKILL.md` + `SKILL.yaml`，解析为结构化指令，注册为"技能工具"（暴露给模型的调用入口）。按目录扫描装载。
- **MCP 插件**（`mcp.py`）：连接 stdio / HTTP 的 MCP server（JSON-RPC），把远端工具映射成本地 `ToolSpec` 注册进 `ToolRegistry`。
- **配置开关**：每个插件 `enabled(config)` 决定是否装载（做成可配置开关，不做硬编码，符合你的偏好）。

---

## 5、技术选型

- 包管理：`uv`（`pyproject.toml`）
- 异步：`asyncio`
- 校验：`pydantic v2`（SessionEvent 判别联合体 / 配置）
- LLM / MCP 调用：`httpx`
- 测试：`pytest`，LLM 用 mock provider（不依赖真实 API key）

---

## 六、TODO list（实施顺序 + 验收标准）

> 每个里程碑做完用 `pytest` 验证，mock provider 即可，不碰真实 API。

### 阶段 0 · MVP 最小闭环（3~5 天）
- [ ] 0.1 初始化 uv 项目，搭好 `pyproject.toml` + `src` 布局
- [ ] 0.2 实现 `Context`：`on()` / `effect()` / `emit()` / disposer 幂等（带测试）
- [ ] 0.3 定义 `SessionEvent` pydantic 判别联合体 + `SessionLog`（append/replay）
- [ ] 0.4 实现 `LLMProvider` 协议 + `openai_compat` 流式适配（mock 先）
- [ ] 0.5 实现 `agent-loop` 最小 turn 循环（1 次请求 + 工具调用）
- [ ] 0.6 内置 2 个工具：`shell`、`fs`（走 ToolRegistry + execute）
- [ ] 0.7 冒烟测试：mock provider 跑通 1 个 turn + 工具调用，session 可回放
  - ✅ 验收：`pytest` 全绿；turn 日志可 replay 出相同 history

### 阶段 1 · 硬化（+约 1 周）
- [ ] 1.1 工具守卫管线：`pre-execute → execute → post-execute` 瀑布式 + 短路测试
- [ ] 1.2 system-prompt 组装器（指令段 + 工具 schema 注入）
- [ ] 1.3 session 持久化到 JSONL + 重放一致性
- [ ] 1.4 mock provider 的多轮（turn 内多 step）回放测试
- [ ] 1.5 error handling：step 失败记录缺失工具结果，可恢复

### 阶段 2 · 插件化（skill / MCP）
- [ ] 2.1 `plugins/protocol.py` 插件协议落地（setup 返回 disposer）
- [ ] 2.2 `skill.py` 装载器：解析 SKILL.md/yaml，注册技能工具
- [ ] 2.3 `mcp.py` 装载器：连 MCP server，映射成工具
- [ ] 2.4 每个插件挂 demo 用例，验证可开关 + 卸载回滚

### 阶段 3 · 生产化（按需）
- [ ] 3.1 子 agent（subagent）/ 团队协调
- [ ] 3.2 上下文压缩（compaction）
- [ ] 3.3 便捷 CLI / 异步服务入口
- [ ] 3.4 复用你的 Vue3 做 Web 前端（可选）

---

## 七、关键设计原则（写代码时自检）

1. **注册即 effect**：一切贡献走 `ctx.on()`/`ctx.effect()`，返回 disposer，卸载自动回滚。
2. **无特权内核**：模型适配器、工具注册、agent-loop 本身也是插件，可配置替换。
3. **模型可观测 ⟺ 已记录**：任何进入模型的内容都能从 session 日志重建。
4. **瀑布式短路**：`next()` 不调用即短路（守卫/审批钩子）。
5. **可测试、可审计**：不硬依赖真实 API key，mock provider 驱动。

---

## 八、参考（原文对应）

- 插件框架/事件：Cordis primer（`docs/cordis-primer.md`）
- agent-loop / turn 流程：`docs/architecture.md` 的「Turn flow」小节
- 工具管线：`docs/tool-execution-pipeline.md`
- 包映射：核心六件套 `core/session`、`core/system-prompt`、`core/tools`、`core/agent`、`core/agent-loop`、`llm/llm`

> AI生成
