"""KPL 官方数据接口客户端。

官方接口无需登录、无需签名，直接返回结构化 JSON。
league_id 必须取自 list_leagues()，硬编码会返回 code:404 "数据更新中"。
"""
import time
from typing import Any, Dict, Iterator, List, Optional

import requests

from .config import HOK_API_BASE

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36")


class HokApiError(RuntimeError):
    """接口返回非 200 业务码，或网络层失败。"""


def extract_video_urls(payload: Any) -> List[str]:
    """抽出腾讯视频回放 URL。

    接受两种形态:
      - 信封 {"results": [大场, ...]}   (matches/open 的原始返回)
      - 单个大场 dict                  (list_matches() 返回的列表元素)
    """
    if not isinstance(payload, dict):
        return []
    matches = payload.get("results")
    if matches is None:
        matches = [payload]
    urls: List[str] = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        for battle in match.get("match_battle_video_list") or []:
            for video in battle.get("video_list") or []:
                url = video.get("video_url")
                if url:
                    urls.append(url)
    return urls


class HokApiClient:
    def __init__(self, league_id: str, min_interval: float = 0.2, timeout: int = 25):
        self.league_id = league_id
        self.min_interval = min_interval
        self.timeout = timeout
        self._last_call: Optional[float] = None
        self.errors: List[str] = []
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": _UA})

    def _wait_turn(self) -> None:
        """保证两次请求之间至少隔 min_interval 秒。

        以 time.monotonic() 为准（Windows 上是 15.6ms 刻度的 GetTickCount64，
        time.time() 同理），并且睡到截止时刻之后还要用真实时钟再确认一次:
        单次 time.sleep 会少睡几毫秒，光靠它无法兑现最小间隔。
        """
        if self._last_call is None:
            return
        deadline = self._last_call + self.min_interval
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 0.02))

    def _get(self, path: str, params: Dict[str, Any] | None = None) -> Dict[str, Any]:
        self._wait_turn()
        self._last_call = time.monotonic()
        url = f"{HOK_API_BASE}{path}"
        try:
            resp = self._session.get(url, params=params, timeout=self.timeout)
        except requests.RequestException as exc:
            raise HokApiError(
                f"network failure {url} params={params}: {exc}") from exc
        if resp.status_code != 200:
            raise HokApiError(
                f"HTTP {resp.status_code} {url} params={params} "
                f"body={resp.text[:200]!r}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise HokApiError(
                f"non-JSON response from {url} params={params}") from exc
        if not isinstance(data, dict):
            raise HokApiError(
                f"unexpected JSON type from {url} params={params}: "
                f"{type(data).__name__}")
        code = data.get("code")
        if code != 200:
            raise HokApiError(
                f"business error code={code} msg={data.get('message')!r} "
                f"url={url} params={params}")
        return data

    @staticmethod
    def _require(data: Dict[str, Any], key: str, path: str) -> Any:
        """payload 必须带 key。

        缺 key = 接口结构变了或返回了异常的 200, 必须报错。
        静默返回空会让几小时的采集脚本"零错误零数据", 最难排查。
        """
        if key not in data:
            raise HokApiError(
                f"missing {key!r} key in payload from {path}: "
                f"keys={sorted(data.keys())}")
        return data[key]

    def list_leagues(self) -> List[Dict[str, Any]]:
        return self._require(self._get("/leagues/open"), "results", "/leagues/open")

    def list_matches(self) -> List[Dict[str, Any]]:
        return self._require(
            self._get("/matches/open", {"league_id": self.league_id}),
            "results", "/matches/open")

    def list_battles(self, match_id: str) -> List[Dict[str, Any]]:
        return self._require(
            self._get("/match/battles/open", {"match_id": match_id}),
            "results", "/match/battles/open")

    def get_battle(self, battle_id: str) -> Dict[str, Any]:
        return self._require(
            self._get("/battle/open", {"battle_id": battle_id}),
            "data", "/battle/open")

    def iter_battles(self) -> Iterator[Dict[str, Any]]:
        """遍历本联赛全部小局明细。

        单局失败不中断; 单大场失败也不中断。两种失败都要记进 self.errors,
        且大场失败必须带上 match_id —— 否则几小时后无法定位是哪一场坏了。
        """
        for match in self.list_matches():
            match_id = match.get("match_id")
            if not match_id:
                self.errors.append(
                    f"match without match_id, skipped: {str(match)[:120]}")
                continue
            try:
                battles = self.list_battles(match_id)
            except HokApiError as exc:
                self.errors.append(f"match {match_id}: {exc}")
                continue
            for battle in battles:
                battle_id = battle.get("battle_id")
                if not battle_id:
                    continue
                try:
                    yield self.get_battle(battle_id)
                except HokApiError as exc:
                    self.errors.append(f"{battle_id}: {exc}")
