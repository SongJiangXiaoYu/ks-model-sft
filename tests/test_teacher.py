import json as _json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.teacher import (OllamaTeacher, TeacherError, _normalize_d_actions,
                         extract_json, label_sample)


def test_extract_json_plain_object():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_inside_code_fence():
    text = "好的\n" + chr(96) * 3 + "json\n" + '{"a": 1}' + chr(96) * 3 + "\n结束"
    assert extract_json(text) == {"a": 1}


def test_extract_json_with_surrounding_prose():
    assert extract_json('结果如下: {"a": 1} 希望有用') == {"a": 1}


def test_extract_json_array():
    assert extract_json('[{"q": "x"}]') == [{"q": "x"}]


def test_extract_json_returns_none_on_garbage():
    assert extract_json("完全没有 JSON") is None


def test_extract_json_prefers_first_complete_block():
    text = '{"a": 1}\n{"b": 2}'
    assert extract_json(text) == {"a": 1}


def test_extract_json_empty_string():
    assert extract_json("") is None


def test_label_sample_uses_capability_prompt():
    captured = {}

    class FakeTeacher:
        def generate(self, system, user):
            captured["system"] = system
            captured["user"] = user
            return '{"actions": [{"priority": "P1", "action": "开龙", "reason": "敌方五人全在"}]}'

    sample = {"state": {"camp1": {"gold": 12000}, "camp2": {"gold": 10000},
                        "players": []},
              "recent_events": ["12:00 击杀敌方英雄"]}
    out = label_sample(sample, "D", FakeTeacher())
    assert out is not None
    assert out["capability"] == "D"
    assert out["target"]["actions"][0]["action"] == "开龙"
    assert "开龙" in captured["system"]
    assert "12000" in captured["user"]


def test_label_sample_returns_none_when_json_unparseable():
    class FakeTeacher:
        def generate(self, system, user):
            return "这不是 JSON"

    assert label_sample({"state": {}}, "D", FakeTeacher()) is None


# --- 以下为 brief 之外的补充用例 ---

def test_extract_json_ignores_braces_inside_strings():
    """reason 里带花括号时不能被当成括号边界。"""
    assert extract_json('{"reason": "用 } 收尾"}') == {"reason": "用 } 收尾"}


def test_extract_json_skips_unparseable_block_for_next_one():
    """首个括号区间坏掉时, 应继续找后面的可解析区间, 而不是整条丢弃。"""
    assert extract_json('{坏掉的片段} {"a": 1}') == {"a": 1}


def test_extract_json_takes_json_inside_fence_over_surrounding_prose():
    text = "先说点别的\n" + chr(96) * 3 + "\n" + '{"a": 1}' + chr(96) * 3
    assert extract_json(text) == {"a": 1}


def test_label_sample_capability_a_keeps_plain_text_answer():
    """A 类提示词要求输出纯中文, 不是 JSON —— 文本本身就是答案, 不能丢。"""
    class FakeTeacher:
        def generate(self, system, user):
            return "澜是一名打野英雄，擅长突进收割。"

    out = label_sample({"state": {}}, "A", FakeTeacher())
    assert out is not None
    assert out["capability"] == "A"
    assert "打野英雄" in out["target"]["answer"]


def test_label_sample_capability_a_wraps_json_string_target():
    class FakeTeacher:
        def generate(self, system, user):
            return '"澜是一名打野英雄"'

    out = label_sample({"state": {}}, "A", FakeTeacher())
    assert out is not None
    assert out["target"] == {"answer": "澜是一名打野英雄"}


def test_label_sample_rejects_unknown_capability():
    class FakeTeacher:
        def generate(self, system, user):
            return "{}"

    with pytest.raises(ValueError):
        label_sample({"state": {}}, "Z", FakeTeacher())


def test_label_sample_returns_none_on_empty_teacher_output():
    class FakeTeacher:
        def generate(self, system, user):
            return ""

    assert label_sample({"state": {}}, "D", FakeTeacher()) is None


def _serve_once(status=200, body=None):
    """起一个本地 HTTP 服务, 记录收到的请求, 返回 (server, captured)。"""
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            captured["path"] = self.path
            captured["headers"] = {k.lower(): v for k, v in self.headers.items()}
            captured["body"] = _json.loads(self.rfile.read(length).decode("utf-8"))
            payload = _json.dumps(body if body is not None
                                  else {"response": '{"ok": true}'}).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, captured


# --- D 类 action 归一化（Task 9 实测 8/13 条 D 样本的 action 不在词表内）---


def test_normalize_d_actions_keeps_exact_legal_action():
    target = {"actions": [{"priority": "P1", "action": "开龙", "reason": "理由"}]}
    assert _normalize_d_actions(target) == target


def test_normalize_d_actions_repairs_sentence_action():
    target = {"actions": [{"priority": "P1", "action": "现在应该开龙", "reason": "理由"}]}
    out = _normalize_d_actions(target)
    assert out["actions"][0]["action"] == "开龙"
    # 只改 action 字段, 其它字段必须原样保留
    assert out["actions"][0]["priority"] == "P1"
    assert out["actions"][0]["reason"] == "理由"


def test_normalize_d_actions_returns_none_when_no_legal_action():
    target = {"actions": [{"priority": "P1", "action": "完全无关的话", "reason": "x"}]}
    assert _normalize_d_actions(target) is None


def test_normalize_d_actions_keeps_repairable_and_drops_hopeless():
    target = {"actions": [
        {"priority": "P1", "action": "抱团", "reason": "a"},
        {"priority": "P2", "action": "完全无关的话", "reason": "b"},
        {"priority": "P3", "action": "现在应该开龙", "reason": "c"},
    ]}
    out = _normalize_d_actions(target)
    assert [a["action"] for a in out["actions"]] == ["抱团", "开龙"]


def test_normalize_d_actions_strips_whitespace_around_legal_action():
    """' 开龙 ' 归一化后必须真的是 '开龙', 否则下游 check_d_sample 仍会判非法。"""
    out = _normalize_d_actions({"actions": [{"action": " 开龙 "}]})
    assert out["actions"][0]["action"] == "开龙"


def test_normalize_d_actions_picks_earliest_mentioned_action():
    """多个合法词都出现时取文本里最早出现的那个, 且与进程无关(可复现)。"""
    out = _normalize_d_actions({"actions": [{"action": "先推线再开龙"}]})
    assert out["actions"][0]["action"] == "推线"


def test_normalize_d_actions_rejects_non_dict_target():
    assert _normalize_d_actions(["开龙"]) is None
    assert _normalize_d_actions(None) is None


def test_normalize_d_actions_rejects_missing_actions_list():
    assert _normalize_d_actions({"foo": 1}) is None
    assert _normalize_d_actions({"actions": "开龙"}) is None


def test_label_sample_d_normalises_action_words():
    class FakeTeacher:
        def generate(self, system, user):
            return ('{"actions": [{"priority": "P1", "action": "现在应该开龙", '
                    '"reason": "敌方五人全在"}]}')

    out = label_sample({"state": {}}, "D", FakeTeacher())
    assert out is not None
    assert out["target"]["actions"][0]["action"] == "开龙"


def test_label_sample_d_returns_none_when_no_action_survives():
    class FakeTeacher:
        def generate(self, system, user):
            return ('{"actions": [{"priority": "P1", "action": "完全无关的话", '
                    '"reason": "x"}]}')

    assert label_sample({"state": {}}, "D", FakeTeacher()) is None


def test_ollama_teacher_posts_expected_request_without_credentials():
    server, captured = _serve_once()
    try:
        teacher = OllamaTeacher(model="m", timeout=10,
                                host=f"http://127.0.0.1:{server.server_address[1]}")
        out = teacher.generate("SYSTEM", "USER")
    finally:
        server.shutdown()
        server.server_close()

    assert out == '{"ok": true}'
    assert captured["path"] == "/api/generate"
    assert captured["body"]["model"] == "m"
    assert captured["body"]["stream"] is False
    assert captured["body"]["think"] is False
    assert "SYSTEM" in captured["body"]["prompt"]
    assert "USER" in captured["body"]["prompt"]
    assert "authorization" not in captured["headers"]
    assert "x-api-key" not in captured["headers"]


def test_ollama_teacher_raises_teacher_error_on_http_error():
    server, _ = _serve_once(status=500, body={"error": "boom"})
    try:
        teacher = OllamaTeacher(model="m", timeout=10,
                                host=f"http://127.0.0.1:{server.server_address[1]}")
        with pytest.raises(TeacherError) as exc:
            teacher.generate("s", "u")
    finally:
        server.shutdown()
        server.server_close()

    assert "500" in str(exc.value)


def test_ollama_teacher_raises_teacher_error_on_truncated_output():
    """截断的输出必然不是完整 JSON, 必须显式报错, 不能悄悄变成"解析失败"。"""
    server, _ = _serve_once(body={"response": '{"a": 1', "done": True,
                                   "done_reason": "length", "eval_count": 1200})
    try:
        teacher = OllamaTeacher(model="m", timeout=10,
                                host=f"http://127.0.0.1:{server.server_address[1]}")
        with pytest.raises(TeacherError) as exc:
            teacher.generate("s", "u")
    finally:
        server.shutdown()
        server.server_close()

    assert "truncated" in str(exc.value)


def test_ollama_teacher_raises_teacher_error_when_host_unreachable():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    free_port = sock.getsockname()[1]
    sock.close()

    teacher = OllamaTeacher(model="m", timeout=5,
                            host=f"http://127.0.0.1:{free_port}")
    with pytest.raises(TeacherError):
        teacher.generate("s", "u")
