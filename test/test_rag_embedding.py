"""embedding 后端测试：MockTransport 假端点，全程不联网。

覆盖面：
- 正常向量化（顺序一一对应、float 化）；
- 维度守卫（不符 fail loud）；
- 响应乱序按 index 重排；
- 鉴权头（有/无 api_key_env、环境变量缺失 fail loud）；
- 分批请求（batch_size 切分、次数正确）；
- HTTP 错误 / 网络错误 / 坏 JSON fail loud；
- 空输入短路。
"""
import json

import httpx
import pytest

from agent_framework.plugins.rag_tools.embedding import (
    EmbeddingError,
    OpenAICompatEmbedder,
)


def _make_embedder(handler, *, dim=4, batch_size=64, api_key_env="", base_url="http://fake.local/v1"):
    return OpenAICompatEmbedder(
        base_url=base_url,
        model="test-embed",
        dim=dim,
        api_key_env=api_key_env,
        batch_size=batch_size,
        transport=httpx.MockTransport(handler),
    )


def _embed_response(vectors):
    """按 OpenAI 兼容格式构造响应体。"""
    return {
        "data": [
            {"index": i, "embedding": vec, "object": "embedding"}
            for i, vec in enumerate(vectors)
        ],
        "model": "test-embed",
    }


# ---------------------------------------------------------------------------
# 正常路径
# ---------------------------------------------------------------------------


def test_embed_roundtrip_order():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        texts = captured["body"]["input"]
        return httpx.Response(200, json=_embed_response([[0.1, 0.2, 0.3, 0.4] for _ in texts]))

    embedder = _make_embedder(handler)
    vecs = embedder.embed(["你好", "世界"])
    assert len(vecs) == 2
    assert vecs[0] == [0.1, 0.2, 0.3, 0.4]
    assert vecs[1] == [0.1, 0.2, 0.3, 0.4]
    # 端点 URL = base_url + /embeddings；模型名随请求
    assert captured["url"].endswith("/v1/embeddings")
    assert captured["body"]["model"] == "test-embed"


def test_embed_empty_input_short_circuits():
    called = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        called.append(1)
        return httpx.Response(200, json=_embed_response([]))

    embedder = _make_embedder(handler)
    assert embedder.embed([]) == []
    assert called == []  # 空输入不发请求


def test_embed_out_of_order_index_resorted():
    """服务端乱序返回 → 按 index 字段重排，与输入对齐。"""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        n = len(body["input"])
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": n - 1 - i, "embedding": [float(n - 1 - i)] * 4}
                    for i in range(n)
                ]
            },
        )

    vecs = _make_embedder(handler).embed(["a", "b", "c"])
    assert [v[0] for v in vecs] == [0.0, 1.0, 2.0]  # 已按 index 对齐输入


# ---------------------------------------------------------------------------
# 失败路径（fail loud）
# ---------------------------------------------------------------------------


def test_dim_mismatch_fails_loud():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_embed_response([[0.1, 0.2]]))  # 期望 4 维

    with pytest.raises(EmbeddingError, match="维度不符"):
        _make_embedder(handler, dim=4).embed(["x"])


def test_http_error_fails_loud():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(EmbeddingError, match="HTTP 500"):
        _make_embedder(handler).embed(["x"])


def test_network_error_fails_loud():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(EmbeddingError, match="请求失败"):
        _make_embedder(handler).embed(["x"])


def test_bad_json_fails_loud():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    with pytest.raises(EmbeddingError, match="合法 JSON"):
        _make_embedder(handler).embed(["x"])


def test_missing_data_fails_loud():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list"})

    with pytest.raises(EmbeddingError, match="缺 data"):
        _make_embedder(handler).embed(["x"])


# ---------------------------------------------------------------------------
# 鉴权头
# ---------------------------------------------------------------------------


def test_auth_header_present_when_env_set(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json=_embed_response([[0.0, 0.0, 0.0, 0.0]]))

    monkeypatch.setenv("TEST_EMBED_KEY", "sk-test-123")
    _make_embedder(handler, api_key_env="TEST_EMBED_KEY").embed(["x"])
    assert seen["auth"] == "Bearer sk-test-123"


def test_auth_header_absent_when_no_api_key_env():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json=_embed_response([[0.0, 0.0, 0.0, 0.0]]))

    _make_embedder(handler).embed(["x"])  # 本地网关免鉴权场景
    assert seen["auth"] is None


def test_missing_env_var_fails_loud(monkeypatch):
    monkeypatch.delenv("TEST_EMBED_KEY", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        return httpx.Response(200, json=_embed_response([]))

    with pytest.raises(EmbeddingError, match="TEST_EMBED_KEY 未设置"):
        _make_embedder(handler, api_key_env="TEST_EMBED_KEY").embed(["x"])


# ---------------------------------------------------------------------------
# 分批
# ---------------------------------------------------------------------------


def test_batching_splits_requests():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        texts = body["input"]
        calls.append(len(texts))
        # 从文本回显序号（t0→0.0, t1→1.0...），跨批可验证全局顺序
        return httpx.Response(
            200,
            json=_embed_response(
                [[float(ord(t[-1]) - ord("0"))] * 4 for t in texts]
            ),
        )

    vecs = _make_embedder(handler, batch_size=3).embed([f"t{i}" for i in range(7)])
    assert calls == [3, 3, 1]  # 7 条按 3/请求 → 3 次请求
    assert len(vecs) == 7
    assert [v[0] for v in vecs] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 全局顺序保持
