"""models.json 启动解析测试。

覆盖：
- load_models_file：新格式 / 旧扁平格式自动迁移 / current 指向失效视为 None /
  文件缺失为空 / 坏格式 fail loud；
- resolve_startup_llm：current 命中、唯一配置自动选中、多配置无 current 回退
  环境变量、显式参数单项覆盖、api_key 解析（内联旧格式兼容+迁移提示 /
  api_key_env 指针 / 缺失回退核心层 LLM_API_KEY）、openai 默认兜底、
  ollama 缺配置退出、非本机无 key 退出；
- save_models_file：统一新格式落盘（旧扁平格式就此升级）。
"""
import json

import pytest

from agent_framework.cli import (
    StartupLLM,
    load_models_file,
    resolve_startup_llm,
    save_models_file,
)

_NEW_FORMAT = {
    "current": "my-gw",
    "profiles": {
        "my-gw": {
            "base_url": "http://127.0.0.1:10001/v1",
            "api_key": "k1",
            "model": "chat-pro",
        },
        "cloud": {
            "base_url": "https://example.com/v1",
            "api_key": "sk-x",
            "model": "m2",
        },
    },
}
_LEGACY_FLAT = {
    "my-gw": {
        "base_url": "http://127.0.0.1:10001/v1",
        "api_key": "k1",
        "model": "chat-pro",
    },
}

_ENV_KEYS = ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY")


def _write(tmp_path, data, name="models.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _resolve(models_file, *, provider=None, model=None, base_url=None, env=None, monkeypatch):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    return resolve_startup_llm(
        provider_arg=provider,
        model_arg=model,
        base_url_arg=base_url,
        models_file=models_file,
    )


# ---------------------------------------------------------------------------
# load_models_file
# ---------------------------------------------------------------------------


def test_load_new_format():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), _NEW_FORMAT)
        current, profiles = load_models_file(path)
    assert current == "my-gw"
    assert set(profiles) == {"my-gw", "cloud"}


def test_load_legacy_flat_format_migrates():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), _LEGACY_FLAT)
        current, profiles = load_models_file(path)
    assert current is None  # 旧格式无 current：未指定
    assert set(profiles) == {"my-gw"}


def test_load_stale_current_treated_as_none():
    import tempfile
    from pathlib import Path

    data = dict(_NEW_FORMAT, current="ghost")
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), data)
        current, profiles = load_models_file(path)
    assert current is None
    assert set(profiles) == {"my-gw", "cloud"}


def test_load_missing_file_is_empty():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        current, profiles = load_models_file(Path(td) / "nope.json")
    assert current is None
    assert profiles == {}


def test_load_bad_json_fails_loud():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "models.json"
        path.write_text("{oops", encoding="utf-8")
        with pytest.raises(ValueError):
            load_models_file(path)


def test_load_non_dict_entry_fails_loud():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), {"bad": "not-a-dict"})
        with pytest.raises(ValueError):
            load_models_file(path)


# ---------------------------------------------------------------------------
# save_models_file
# ---------------------------------------------------------------------------


def test_save_writes_new_format_then_load_roundtrip():
    import tempfile
    from pathlib import Path

    profiles = {"a": {"base_url": "http://h/v1", "api_key": "k", "model": "m"}}
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "models.json"
        save_models_file(path, "a", profiles)
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        assert set(on_disk) == {"current", "profiles"}
        assert load_models_file(path) == ("a", profiles)


# ---------------------------------------------------------------------------
# resolve_startup_llm
# ---------------------------------------------------------------------------


def test_resolve_current_profile_wins_over_env(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), _NEW_FORMAT)
        llm = _resolve(
            path,
            env={"LLM_MODEL": "env-model", "LLM_BASE_URL": "http://env/v1", "LLM_API_KEY": "env-key"},
            monkeypatch=monkeypatch,
        )
    assert isinstance(llm, StartupLLM)
    assert llm.profile == "my-gw"
    assert llm.model == "chat-pro"
    assert llm.base_url == "http://127.0.0.1:10001/v1"
    assert llm.api_key == "k1"  # models.json 命中即用，环境变量不再覆盖
    assert llm.provider == "openai"


def test_resolve_single_profile_auto_selected(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), _LEGACY_FLAT)
        llm = _resolve(path, monkeypatch=monkeypatch)
    assert llm.profile == "my-gw"
    assert any("唯一配置" in note for note in llm.notes)


def test_resolve_multi_profiles_without_current_falls_back_to_env(monkeypatch):
    import tempfile
    from pathlib import Path

    data = dict(_NEW_FORMAT)
    data.pop("current")
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), data)
        llm = _resolve(
            path,
            env={"LLM_MODEL": "env-model", "LLM_BASE_URL": "http://127.0.0.1:9999/v1", "LLM_API_KEY": "env-key"},
            monkeypatch=monkeypatch,
        )
    assert llm.profile is None
    assert llm.model == "env-model"
    assert llm.base_url == "http://127.0.0.1:9999/v1"
    assert any("未指定 current" in note for note in llm.notes)


def test_resolve_explicit_args_override_entry_per_field(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), _NEW_FORMAT)
        llm = _resolve(path, base_url="http://override/v1", monkeypatch=monkeypatch)
    assert llm.base_url == "http://override/v1"  # 显式参数覆盖
    assert llm.model == "chat-pro"  # 未覆盖的字段仍取 models.json
    assert llm.profile == "my-gw"


def test_resolve_missing_file_uses_env_then_defaults(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "nope.json"
        llm = _resolve(path, monkeypatch=monkeypatch)
    # 无文件、无环境变量：内置默认链路
    assert llm.profile is None
    assert llm.provider == "openai"
    assert llm.model == "chat-lite"
    assert llm.base_url == "http://127.0.0.1:10000/v1"


def test_resolve_env_used_when_file_missing(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "nope.json"
        llm = _resolve(
            path,
            env={"LLM_MODEL": "env-model", "LLM_BASE_URL": "http://env/v1", "LLM_API_KEY": "env-key"},
            monkeypatch=monkeypatch,
        )
    assert llm.model == "env-model"
    assert llm.base_url == "http://env/v1"
    assert llm.api_key == "env-key"


def test_resolve_ollama_missing_config_exits(monkeypatch):
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "nope.json"
        with pytest.raises(SystemExit):
            _resolve(path, provider="ollama", monkeypatch=monkeypatch)


def test_resolve_openai_remote_without_key_exits(monkeypatch):
    import tempfile
    from pathlib import Path

    entry = {"cloud": {"base_url": "https://example.com/v1", "api_key": "", "model": "m"}}
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), entry)
        with pytest.raises(SystemExit):
            _resolve(path, monkeypatch=monkeypatch)


def test_resolve_local_gw_without_key_is_allowed(monkeypatch):
    import tempfile
    from pathlib import Path

    entry = {"local": {"base_url": "http://127.0.0.1:10001/v1", "api_key": "", "model": "m"}}
    with tempfile.TemporaryDirectory() as td:
        path = _write(Path(td), entry)
        llm = _resolve(path, monkeypatch=monkeypatch)
    assert llm.profile == "local"
    assert llm.api_key == ""


# ---------------------------------------------------------------------------
# api_key 解析：新格式指针 / 回退 / 旧格式兼容
# ---------------------------------------------------------------------------


def _write_pointer_profile(tmp_path, profile: dict, name="models.json"):
    data = {"current": "gw", "profiles": {"gw": profile}}
    return _write(tmp_path, data, name=name)


def test_resolve_api_key_env_pointer(monkeypatch, tmp_path):
    """新格式：models.json 只存 api_key_env 指针，实际 key 在环境变量。"""
    monkeypatch.setenv("MY_GW_KEY", "sk-from-env")
    path = _write_pointer_profile(tmp_path, {
        "base_url": "http://127.0.0.1:8900/v1",
        "api_key_env": "MY_GW_KEY",
        "model": "chat-pro",
    })
    llm = _resolve(path, monkeypatch=monkeypatch)
    assert llm.api_key == "sk-from-env"
    assert llm.profile == "gw"
    assert any("MY_GW_KEY" in note for note in llm.notes)


def test_resolve_api_key_env_unset_falls_back_to_core_env(monkeypatch, tmp_path):
    """指针变量未设置 → 回退核心层默认 LLM_API_KEY。"""
    monkeypatch.delenv("MISSING_KEY", raising=False)
    path = _write_pointer_profile(tmp_path, {
        "base_url": "http://127.0.0.1:8900/v1",
        "api_key_env": "MISSING_KEY",
        "model": "chat-pro",
    })
    llm = _resolve(path, env={"LLM_API_KEY": "core-key"}, monkeypatch=monkeypatch)
    assert llm.api_key == "core-key"


def test_resolve_legacy_inline_key_warns_migration(monkeypatch, tmp_path):
    """旧格式内联 api_key 仍可用（兼容），但启动提示建议迁移。"""
    path = _write_pointer_profile(tmp_path, {
        "base_url": "http://127.0.0.1:8900/v1",
        "api_key": "legacy-inline",
        "model": "chat-pro",
    })
    llm = _resolve(path, monkeypatch=monkeypatch)
    assert llm.api_key == "legacy-inline"  # 旧格式兼容读取
    assert any("内联明文" in note and "迁移" in note for note in llm.notes)
