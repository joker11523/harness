from agent_framework.llm.base import LLMProvider, LLMRequest, LLMChunk

class OpenAICompatProvider:
    def __init__(self, model_name: str, base_url: str, api_key: str): ...
        # 存字段；不在这里创建 httpx client（见 _client 说明）

    # ---- 协议方法：实现 base.py 里的 LLMProvider.stream ----
    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        """发起流式请求并把 SSE 翻译成协议 chunk。
        细节全部下放给私有辅助方法，stream 本体只做编排。"""

    # ---- 私有：构建请求 ----
    def _build_payload(self, request: LLMRequest) -> dict:
        """LLMRequest -> OpenAI wire 格式 dict。
        model/messages 直传；tools 非 None 才带（exclude_none 语义）；stream: True。"""

    # ---- 私有：SSE 解析 ----
    @staticmethod
    def _sse_lines(response) -> AsyncIterator[str]:
        """逐行喂出 SSE 的 data: 行（剥前缀、跳 [DONE] 之外的空行）。"""

    # ---- 私有：累积工具调用分片 ----
    def _ToolCallAccumulator(self) -> None:
        """内部类或闭包：按 index 累积 id/name/args 分片，
        流结束时对每个调用整块产出 ToolCallChunk（先吐完 text，再吐 tool_call）。"""

    # ---- 辅助：同步快照（协议外的便捷函数，可选）----
    async def request_once(self, request: LLMRequest) -> str:
        """调 stream() 把所有 TextDelta.text 拼成完整字符串返回。
        注意：它是 stream 的消费者，不是平行路径——复用协议，不开后门。"""
