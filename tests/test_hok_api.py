import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.hok_api import HokApiError, extract_video_urls


def test_extract_video_urls_from_match_payload():
    payload = {
        "results": [{
            "match_battle_video_list": [{
                "battle_id": "b1",
                "video_list": [{"video_channel": "tencent_video",
                                "video_url": "https://v.qq.com/x/page/u3523ssc2fj.html"}],
            }],
        }]
    }
    urls = extract_video_urls(payload)
    assert urls == ["https://v.qq.com/x/page/u3523ssc2fj.html"]


def test_extract_video_urls_returns_empty_when_absent():
    assert extract_video_urls({"results": [{}]}) == []


def test_extract_video_urls_handles_missing_results():
    assert extract_video_urls({}) == []


def test_client_raises_on_business_error(monkeypatch):
    from hok import hok_api
    from hok.hok_api import HokApiClient, HokApiError

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"code": 404, "message": "数据更新中", "results": []}

    monkeypatch.setattr(hok_api.requests.Session, "get",
                        lambda self, *a, **k: FakeResp())
    client = HokApiClient("20250001")
    with pytest.raises(HokApiError) as exc:
        client.list_matches()
    assert "数据更新中" in str(exc.value)


def test_client_iter_battles_survives_single_failure(monkeypatch):
    from hok import hok_api
    from hok.hok_api import HokApiClient, HokApiError

    monkeypatch.setattr(HokApiClient, "list_matches",
                        lambda self: [{"match_id": "m1"}])
    monkeypatch.setattr(HokApiClient, "list_battles",
                        lambda self, mid: [{"battle_id": "b1"},
                                           {"battle_id": "b2"}])

    calls = {"n": 0}

    def fake_get(self, battle_id):
        calls["n"] += 1
        if battle_id == "b1":
            raise HokApiError("boom")
        return {"battle_id": "b2"}

    monkeypatch.setattr(HokApiClient, "get_battle", fake_get)
    client = HokApiClient("20230004")
    out = list(client.iter_battles())
    assert len(out) == 1
    assert len(client.errors) == 1


def test_missing_results_key_raises_instead_of_silent_empty(monkeypatch):
    """缺 key 必须报错 —— 静默返回空会让采集脚本"零错误零数据"。"""
    from hok import hok_api
    from hok.hok_api import HokApiClient, HokApiError

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"code": 200, "message": ""}

    monkeypatch.setattr(hok_api.requests.Session, "get",
                        lambda self, *a, **k: FakeResp())
    client = HokApiClient("20230004")
    with pytest.raises(HokApiError) as exc:
        client.list_matches()
    assert "results" in str(exc.value)


def test_missing_data_key_raises_for_get_battle(monkeypatch):
    from hok import hok_api
    from hok.hok_api import HokApiClient, HokApiError

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"code": 200, "message": ""}

    monkeypatch.setattr(hok_api.requests.Session, "get",
                        lambda self, *a, **k: FakeResp())
    client = HokApiClient("20230004")
    with pytest.raises(HokApiError):
        client.get_battle("b1")


def test_per_match_failure_is_recorded_with_match_id(monkeypatch):
    """单大场失败不能中断整轮采集, 且错误里必须带 match_id。"""
    from hok.hok_api import HokApiClient, HokApiError

    monkeypatch.setattr(HokApiClient, "list_matches",
                        lambda self: [{"match_id": "m_bad"},
                                       {"match_id": "m_ok"}])

    def fake_list_battles(self, match_id):
        if match_id == "m_bad":
            raise HokApiError("list_battles failed")
        return []

    monkeypatch.setattr(HokApiClient, "list_battles", fake_list_battles)
    client = HokApiClient("20230004")
    list(client.iter_battles())
    assert len(client.errors) == 1
    assert "m_bad" in client.errors[0]


def test_match_without_match_id_is_skipped_and_recorded(monkeypatch):
    from hok.hok_api import HokApiClient

    monkeypatch.setattr(HokApiClient, "list_matches",
                        lambda self: [{"no_id": 1}])
    client = HokApiClient("20230004")
    assert list(client.iter_battles()) == []
    assert len(client.errors) == 1


def test_rate_limiter_is_enforced(monkeypatch):
    """限速是硬约束: 两次调用之间必须真的隔开 min_interval。"""
    import time as _time
    from hok import hok_api
    from hok.hok_api import HokApiClient

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"code": 200, "results": []}

    monkeypatch.setattr(hok_api.requests.Session, "get",
                        lambda self, *a, **k: FakeResp())
    client = HokApiClient("20230004", min_interval=0.30)
    t0 = _time.monotonic()
    client.list_matches()
    client.list_matches()
    assert _time.monotonic() - t0 >= 0.30


def test_list_battles_sends_match_id_param(monkeypatch):
    """端点要的是 match_id 不是 battle_id —— 发错会拿到 code:404。"""
    from hok import hok_api
    from hok.hok_api import HokApiClient

    seen = {}

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"code": 200, "results": []}

    def fake_get(self, url, params=None, timeout=None):
        seen["url"] = url
        seen["params"] = params
        return FakeResp()

    monkeypatch.setattr(hok_api.requests.Session, "get", fake_get)
    client = HokApiClient("20230004")
    client.list_battles("2023111601")
    assert seen["params"] == {"match_id": "2023111601"}


def test_get_battle_returns_data_field(monkeypatch):
    from hok import hok_api
    from hok.hok_api import HokApiClient

    class FakeResp:
        status_code = 200
        text = ""

        def json(self):
            return {"code": 200, "data": {"battle_id": "b1", "gold": 1}}

    monkeypatch.setattr(hok_api.requests.Session, "get",
                        lambda self, *a, **k: FakeResp())
    client = HokApiClient("20230004")
    assert client.get_battle("b1")["battle_id"] == "b1"


def test_extract_video_urls_accepts_single_match_dict():
    single = {"match_battle_video_list": [{"battle_id": "b1",
            "video_list": [{"video_url": "https://v.qq.com/x/page/abc.html"}]}]}
    assert extract_video_urls(single) == ["https://v.qq.com/x/page/abc.html"]


def test_extract_video_urls_ignores_non_dict_payload():
    assert extract_video_urls(None) == []
    assert extract_video_urls([1, 2]) == []
