"""KS 接入校验的测试。

**不打真实网络** —— 所有会发 HTTP 的用例都用 monkeypatch 把
hok.ks_integration.requests.post 换掉。
"""
import json
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import KS_AI_BASE_URL, KS_AI_MODEL, KS_ROOT
from hok.ks_integration import (ERROR, INFO, WARNING, build_probe_user_prompt,
                                check_ai_config, check_d_contract,
                                format_issues, load_ks_config, probe_ollama,
                                probe_ollama_native, recommended_ai_section,
                                summarize)
from hok.prompts import PROMPT_D
from hok.teacher import extract_json


# ---------------------------------------------------------------- 工具

def _cfg(**ai):
    """造一份只含 ai 段的配置。"""
    return {"ai": dict(ai)}


def _good_cfg():
    return {"ai": recommended_ai_section()}


def _levels(issues, level):
    return [i for i in issues if i.level == level]


def _fields(issues, level):
    return [i.field for i in issues if i.level == level]


class FakeResponse:
    """最小可用的 requests.Response 替身。"""

    def __init__(self, status_code=200, payload=None, text=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(
            payload, ensure_ascii=False)

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


def _openai_response(content, reasoning=""):
    message = {"role": "assistant", "content": content}
    if reasoning:
        message["reasoning"] = reasoning
    return FakeResponse(payload={
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    })


VALID_D = {
    "actions": [
        {"priority": "P1", "action": "开龙", "reason": "敌方五人全在, 直接开龙"},
        {"priority": "P2", "action": "推线", "reason": "上路有线权, 先推塔"},
        {"priority": "P3", "action": "发育", "reason": "补刀攒经济, 等队友集合"},
    ]
}


# ------------------------------------------------- KS 侧接口具备性(brief 骨架)

def test_ks_config_has_ai_section():
    cfg = json.loads((KS_ROOT / "config.json").read_text(encoding="utf-8-sig"))
    assert "ai" in cfg


def test_ks_ai_section_supports_local_openai_endpoint():
    cfg = json.loads((KS_ROOT / "config.json").read_text(encoding="utf-8-sig"))
    ai = cfg["ai"]
    assert "base_url" in ai
    assert "model" in ai
    assert "provider" in ai


def test_ks_client_supports_openai_provider():
    src = (KS_ROOT / "kingsinsight" / "ai" / "client.py").read_text(encoding="utf-8")
    assert '"openai"' in src
    assert "chat/completions" in src


def test_ks_client_builds_openai_url_by_appending_to_base_url():
    """KS 是把 base_url 原样拼上 /chat/completions, 所以 base_url 必须带 /v1。"""
    src = (KS_ROOT / "kingsinsight" / "ai" / "client.py").read_text(encoding="utf-8")
    assert 'self.base_url + "/chat/completions"' in src


def test_ks_client_configured_requires_non_empty_api_key():
    """Ollama 不校验 key, 但 KS 的 configured() 要求 api_key 非空。"""
    src = (KS_ROOT / "kingsinsight" / "ai" / "client.py").read_text(encoding="utf-8")
    assert "def configured" in src
    assert "self.resolve_key() and self.base_url" in src


# ------------------------------------------------------------ 配置体检

def test_recommended_ai_section_has_no_error_level_issue():
    issues = check_ai_config(_good_cfg())
    assert _levels(issues, ERROR) == []


def test_recommended_ai_section_points_at_local_ollama():
    ai = recommended_ai_section()
    assert ai["base_url"] == KS_AI_BASE_URL
    assert ai["base_url"].endswith("/v1")
    assert ai["provider"] == "openai"
    assert ai["api_key"].strip()
    assert ai["model"] == KS_AI_MODEL
    assert ai["enabled"] is True


def test_check_ai_config_reports_missing_ai_section():
    issues = check_ai_config({"device": {}})
    assert "ai" in _fields(issues, ERROR)
    assert any("没有 ai 段" in i.message for i in issues)


def test_check_ai_config_reports_empty_api_key():
    """api_key 留空 -> KS 判定未配置, 一次都不会调模型。"""
    ai = recommended_ai_section()
    ai["api_key"] = ""
    issues = check_ai_config({"ai": ai})
    assert "ai.api_key" in _fields(issues, ERROR)
    assert any("configured()" in i.message for i in issues)


def test_check_ai_config_reports_alias_api_key():
    """@ 开头的 api_key 会被 KS 当成取 token 的别名, 本地 Ollama 用不了。"""
    ai = recommended_ai_section()
    ai["api_key"] = "@minimax-local"
    issues = check_ai_config({"ai": ai})
    assert "ai.api_key" in _fields(issues, ERROR)
    assert any("resolve_key" in i.message for i in issues)


def test_check_ai_config_reports_disabled():
    ai = recommended_ai_section()
    ai["enabled"] = False
    issues = check_ai_config({"ai": ai})
    assert "ai.enabled" in _fields(issues, ERROR)
    assert any("advisor" in i.message for i in issues)


def test_check_ai_config_reports_missing_base_url():
    ai = recommended_ai_section()
    ai["base_url"] = ""
    issues = check_ai_config({"ai": ai})
    assert "ai.base_url" in _fields(issues, ERROR)


def test_check_ai_config_reports_base_url_without_v1():
    """少了 /v1 -> KS 会打成 /chat/completions, Ollama 那边是 404。"""
    ai = recommended_ai_section()
    ai["base_url"] = "http://127.0.0.1:11434"
    issues = check_ai_config({"ai": ai})
    assert "ai.base_url" in _fields(issues, ERROR)
    assert any("/v1" in i.message for i in issues)


def test_check_ai_config_reports_remote_base_url_as_info():
    ai = recommended_ai_section()
    ai["base_url"] = "https://agent.minimax.cn/mavis/api/v1/llm/v1"
    issues = check_ai_config({"ai": ai})
    assert "ai.base_url" in _fields(issues, INFO)
    assert not any(i.field == "ai.base_url" for i in _levels(issues, ERROR))


def test_check_ai_config_reports_anthropic_provider():
    """provider=anthropic -> KS 改打 /messages, Ollama 没有这个端点。"""
    ai = recommended_ai_section()
    ai["provider"] = "anthropic"
    issues = check_ai_config({"ai": ai})
    assert "ai.provider" in _fields(issues, ERROR)


def test_check_ai_config_accepts_missing_provider():
    """provider 缺失时 KS 默认按 openai 走, 不该报错。"""
    ai = recommended_ai_section()
    del ai["provider"]
    issues = check_ai_config({"ai": ai})
    assert not any(i.field == "ai.provider" for i in _levels(issues, ERROR))


def test_check_ai_config_reports_missing_model():
    ai = recommended_ai_section()
    ai["model"] = ""
    issues = check_ai_config({"ai": ai})
    assert "ai.model" in _fields(issues, ERROR)


def test_check_ai_config_warns_on_small_timeout():
    ai = recommended_ai_section()
    ai["timeout"] = 20
    issues = check_ai_config({"ai": ai})
    assert "ai.timeout" in _fields(issues, WARNING)


def test_check_ai_config_rejects_non_positive_timeout():
    ai = recommended_ai_section()
    ai["timeout"] = 0
    issues = check_ai_config({"ai": ai})
    assert "ai.timeout" in _fields(issues, ERROR)


def test_check_ai_config_rejects_zero_advice_actions():
    ai = recommended_ai_section()
    ai["advice_actions"] = 0
    issues = check_ai_config({"ai": ai})
    assert "ai.advice_actions" in _fields(issues, ERROR)


def test_check_ai_config_notes_inert_max_history():
    """max_history 存在配置里但 app.py 没传给 Advisor, 填了也不生效。"""
    issues = check_ai_config(_good_cfg())
    assert "ai.max_history" in _fields(issues, INFO)


def test_check_ai_config_does_not_touch_the_file():
    """体检只读: 跑完之后配置文件内容必须一模一样。"""
    path = KS_ROOT / "config.json"
    before = path.read_bytes()
    check_ai_config(load_ks_config(path))
    assert path.read_bytes() == before


def test_format_issues_is_readable_and_orders_errors_first():
    ai = recommended_ai_section()
    ai["enabled"] = False
    ai["api_key"] = ""
    ai["timeout"] = 10
    text = format_issues(check_ai_config({"ai": ai}))
    assert "[错误]" in text
    assert "[警告]" in text
    assert text.index("[错误]") < text.index("[警告]")


def test_summarize_counts_levels():
    ai = recommended_ai_section()
    ai["enabled"] = False
    ai["timeout"] = 10
    counts = summarize(check_ai_config({"ai": ai}))
    assert counts[ERROR] >= 1
    assert counts[WARNING] >= 1


# ------------------------------------------------------------ D 契约

def test_check_d_contract_accepts_valid_payload():
    issues = check_d_contract(VALID_D)
    assert _levels(issues, ERROR) == []


def test_check_d_contract_rejects_action_outside_vocabulary():
    payload = {"actions": [{"priority": "P1", "action": "打暴君", "reason": "理由"}]}
    issues = check_d_contract(payload)
    assert "actions[0].action" in _fields(issues, ERROR)
    assert any("合法词表" in i.message for i in issues)


def test_check_d_contract_rejects_priority_outside_set():
    payload = {"actions": [{"priority": "P0", "action": "开龙", "reason": "理由"}]}
    issues = check_d_contract(payload)
    assert "actions[0].priority" in _fields(issues, ERROR)
    assert any("P1/P2/P3" in i.message for i in issues)


def test_check_d_contract_rejects_missing_priority():
    payload = {"actions": [{"action": "开龙", "reason": "理由"}]}
    issues = check_d_contract(payload)
    assert "actions[0].priority" in _fields(issues, ERROR)


def test_check_d_contract_rejects_missing_reason():
    payload = {"actions": [{"priority": "P1", "action": "开龙"}]}
    issues = check_d_contract(payload)
    assert "actions[0].reason" in _fields(issues, ERROR)


def test_check_d_contract_rejects_empty_actions():
    issues = check_d_contract({"actions": []})
    assert "actions" in _fields(issues, ERROR)


def test_check_d_contract_rejects_non_object_root():
    issues = check_d_contract(["开龙"])
    assert "根节点" in _fields(issues, ERROR)


def test_check_d_contract_rejects_non_list_actions():
    issues = check_d_contract({"actions": {"action": "开龙"}})
    assert "actions" in _fields(issues, ERROR)


def test_check_d_contract_warns_on_unexpected_count():
    issues = check_d_contract(VALID_D, expected_count=3)
    assert _levels(issues, ERROR) == []
    payload = {"actions": VALID_D["actions"][:1]}
    issues = check_d_contract(payload, expected_count=3)
    assert "actions" in _fields(issues, WARNING)


def test_check_d_contract_warns_on_long_reason():
    payload = {"actions": [{"priority": "P1", "action": "开龙",
                            "reason": "理由" * 20}]}
    issues = check_d_contract(payload)
    assert "actions[0].reason" in _fields(issues, WARNING)
    assert _levels(issues, ERROR) == []


def test_check_d_contract_notes_priority_order():
    payload = {"actions": [
        {"priority": "P2", "action": "推线", "reason": "先推塔"},
        {"priority": "P1", "action": "开龙", "reason": "直接开龙"},
    ]}
    issues = check_d_contract(payload)
    assert "actions" in _fields(issues, INFO)


def test_extract_json_rejects_non_json_text():
    """D 契约校验链的第一步: 抠不出 JSON 就直接判失败。"""
    assert extract_json("这不是 JSON, 只是一段话") is None
    assert extract_json(json.dumps(VALID_D, ensure_ascii=False)) == VALID_D


# ------------------------------------------ 端到端探测(mock 掉 HTTP, 不打真网)

def test_probe_ollama_sends_ks_shaped_request(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["body"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _openai_response(json_module_dumps(VALID_D))

    monkeypatch.setattr(requests, "post", fake_post)
    result = probe_ollama(base_url=KS_AI_BASE_URL, model="m", api_key="ollama",
                           timeout=30)

    assert result.ok is True
    assert captured["url"] == KS_AI_BASE_URL + "/chat/completions"
    body = captured["body"]
    assert body["model"] == "m"
    assert body["stream"] is False
    assert body["temperature"] == 0.6
    assert body["max_tokens"] == 600
    assert body["messages"][0]["role"] == "system"
    # system 消息必须与 KS 的 advisor SYSTEM_PROMPT 逐字一致
    assert body["messages"][0]["content"] == PROMPT_D
    assert "请给出恰好 3 条战术指令" in body["messages"][1]["content"]
    assert captured["headers"]["Authorization"] == "Bearer ollama"
    assert result.payload == VALID_D


def test_probe_ollama_reports_empty_content(monkeypatch):
    """思考型模型把预算烧在思考链上时, KS 客户端拿到的就是空内容。"""
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: _openai_response("", reasoning="我在思考..."))
    result = probe_ollama(model="m", timeout=30)
    assert result.ok is False
    assert "空内容" in result.error
    assert result.error_count >= 1
    assert result.reasoning


def test_probe_ollama_reports_http_error(monkeypatch):
    monkeypatch.setattr(
        requests, "post",
        lambda *a, **k: FakeResponse(status_code=404, payload=None, text="404 page not found"))
    result = probe_ollama(model="m", timeout=30)
    assert result.ok is False
    assert "404" in result.error


def test_probe_ollama_reports_unparseable_output(monkeypatch):
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: _openai_response("这不是 JSON, 只是一段话"))
    result = probe_ollama(model="m", timeout=30)
    assert result.ok is False
    assert "JSON" in result.error


def test_probe_ollama_reports_unreachable_endpoint(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "post", boom)
    result = probe_ollama(model="m", timeout=5)
    assert result.ok is False
    assert "请求失败" in result.error


def test_probe_ollama_reports_contract_violation(monkeypatch):
    """端点通了但内容不合契约 —— 必须报出来, 不能当成通过。"""
    bad = {"actions": [{"priority": "P9", "action": "打暴君", "reason": "理由"}]}
    monkeypatch.setattr(requests, "post",
                        lambda *a, **k: _openai_response(json_module_dumps(bad)))
    result = probe_ollama(model="m", timeout=30)
    assert result.ok is False
    assert result.error_count >= 2


def test_probe_user_prompt_matches_training_shape():
    """探测用的 user 消息走训练侧同一个拼装函数。"""
    text = build_probe_user_prompt(3)
    assert "【我方(camp1)】" in text
    assert "请给出恰好 3 条战术指令" in text
    assert "None" not in text


def json_module_dumps(obj):
    """小helper: 测试里统一用 ensure_ascii=False 序列化。"""
    return json.dumps(obj, ensure_ascii=False)


def test_probe_ollama_native_uses_teacher_path(monkeypatch):
    """原生端点对照走的是教师标注那条路(OllamaTeacher, think=false)。"""
    captured = {}

    class FakeTeacher:
        def __init__(self, model=None, host=None, timeout=None):
            captured["init"] = {"model": model, "host": host, "timeout": timeout}

        def generate(self, system, user):
            captured["system"] = system
            captured["user"] = user
            return json_module_dumps(VALID_D)

    monkeypatch.setattr("hok.ks_integration.OllamaTeacher", FakeTeacher)
    result = probe_ollama_native(model="m", host="http://127.0.0.1:11434",
                                  timeout=30)
    assert result.ok is True
    assert result.payload == VALID_D
    assert captured["system"] == PROMPT_D
    assert captured["init"]["model"] == "m"
    assert captured["init"]["host"] == "http://127.0.0.1:11434"


def test_probe_ollama_native_reports_empty_content(monkeypatch):
    class FakeTeacher:
        def __init__(self, **kwargs):
            pass

        def generate(self, system, user):
            return ""

    monkeypatch.setattr("hok.ks_integration.OllamaTeacher", FakeTeacher)
    result = probe_ollama_native(model="m", timeout=30)
    assert result.ok is False
    assert "空内容" in result.error


# ------------------------------------------------------------ 文档与代码不漂移

def _doc_text():
    doc = Path(__file__).resolve().parents[1] / "docs" / "ks_integration.md"
    return doc.read_text(encoding="utf-8")


def test_doc_keeps_recommended_ai_values_in_sync():
    """文档里的 ai 示例必须和 recommended_ai_section() 一致, 免得两边各写各的。"""
    doc = _doc_text()
    ai = recommended_ai_section()
    for key in ("base_url", "api_key", "model", "provider"):
        assert '"%s": "%s"' % (key, ai[key]) in doc
    assert ai["base_url"] in doc


def test_doc_warns_not_to_touch_match_time_region():
    """文档必须明确写清 regions.match_time 与 MATCH_TIME_REGION 不要互相同步。"""
    doc = _doc_text()
    assert "regions.match_time" in doc
    assert "MATCH_TIME_REGION" in doc
    assert "不要" in doc


def test_doc_records_api_key_non_empty_requirement():
    """api_key 必须非空这条是接入最容易踩的坑, 文档里不能漏。"""
    doc = _doc_text()
    assert "api_key" in doc
    assert "configured()" in doc
