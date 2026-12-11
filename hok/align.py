"""把「结构化战况」与「视频关键帧」按对局时间对齐。

不对齐 = 随机配对 = 模型学噪声。这是整个数据管线最关键的一步。
"""
import copy
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .config import FRAME_INTERVAL_SECONDS

# 帧文件名: <前缀>_<序号>.jpg。前缀不固定(f_ / g_ 都行), 只按 basename 匹配 ——
# 目录名不能参与匹配, 否则 "frames/f_00125.jpg" 会被误判成非法名。
_FRAME_RE = re.compile(r"^[A-Za-z]*_(\d+)\.jpg$")


def parse_frame_seconds(filename: str) -> int:
    """从帧文件名里取序号: f_00125.jpg -> 125, g_003.jpg -> 3。

    注意这个数字是**帧序号**, 不是视频秒。抽帧用 fps=1/5 时, 第 N 帧对应
    视频第 5*(N-1) 秒 —— 所以等比映射必须经帧间隔换算, 不能直接把
    帧序号当视频秒用。换算系数见 config.FRAME_INTERVAL_SECONDS。
    """
    m = _FRAME_RE.match(filename.replace("\\", "/").rsplit("/", 1)[-1])
    if not m:
        raise ValueError(f"not a frame filename: {filename}")
    return int(m.group(1))


def frame_video_second(frame_index: int) -> float:
    """帧序号 -> 视频秒。

    换算系数在 config.FRAME_INTERVAL_SECONDS(抽帧任务定下真实帧率后改那里),
    这里不硬编码, 免得抽帧节奏一变, 对齐的时间基准就悄悄错掉。
    """
    return FRAME_INTERVAL_SECONDS * frame_index


def build_anchor_map(battle: Dict) -> List[Tuple[int, int]]:
    """从 battle 里提取 (对局秒, 视频秒) 锚点。

    KPL 的 battle JSON 不直接给事件时间戳，锚点来自 video_list 的时间标记；
    没有时返回空列表，走等比映射兜底。
    """
    anchors: List[Tuple[int, int]] = []
    for key in ("video_list", "event_anchors"):
        for item in battle.get(key) or []:
            bt = item.get("battle_time")
            vt = item.get("video_time")
            if isinstance(bt, (int, float)) and isinstance(vt, (int, float)):
                anchors.append((int(bt // 1000), int(vt)))
    return anchors


def fit_offset(anchors: Sequence[Tuple[int, int]],
               video_seconds: int = 0) -> Tuple[float, float]:
    """最小二乘拟合 video_t = battle_t * scale + offset。

    锚点不足 2 个或 x 无变化时退回恒等映射（scale=1, offset=0）。
    video_seconds 是这批帧覆盖的视频时长（秒，与锚点 video_time 同单位）：
    落在 [0, video_seconds] 之外的锚点说明这批锚点不靠谱，直接退回恒等映射，
    不让错误的时间基准混进数据集。
    """
    if len(anchors) < 2:
        return (1.0, 0.0)
    if video_seconds > 0 and any(v < 0 or v > video_seconds
                                for _, v in anchors):
        return (1.0, 0.0)
    xs = [a for a, _ in anchors]
    ys = [b for _, b in anchors]
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0:
        return (1.0, 0.0)
    scale = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    offset = mean_y - scale * mean_x
    return (scale, offset)


def map_battle_to_video(battle_t: int, scale: float, offset: float) -> int:
    return int(round(battle_t * scale + offset))


def _build_state(battle: Dict) -> Dict:
    """从 battle 里抽出用于训练的精简状态。"""
    state: Dict = {
        "battle_id": battle.get("battle_id"),
        "game_duration": battle.get("game_duration"),
        "camp1": battle.get("camp1") or {},
        "camp2": battle.get("camp2") or {},
        "players": [],
    }
    for p in battle.get("battle_player_list") or []:
        state["players"].append({
            "hero_name": p.get("hero_name"),
            "position_desc": p.get("position_desc"),
            "kill_num": p.get("kill_num"),
            "death_num": p.get("death_num"),
            "assist_num": p.get("assist_num"),
            "gold": p.get("gold"),
            "hurt_total": p.get("hurt_total"),
            "be_hurt_total": p.get("be_hurt_total"),
            "mvp_score": p.get("mvp_score"),
            "participation_rate": p.get("participation_rate"),
            "camp": p.get("camp"),
            "is_mvp": p.get("is_mvp"),
        })
    return state


def align_battle(battle: Dict, frames: Sequence[str],
                  clocks: Optional[Dict[str, int]] = None) -> List[Dict]:
    """产出采样点列表, 每项是 {"t_battle": int, "frame": str, "state": dict}。

    clocks 的三种状态必须区分开:
      * None  —— 从没跑过 OCR: 允许退回等比映射(明确的降级路径);
      * {}    —— 跑了 OCR 但一帧都没读到时钟: 这一局没有可用样本, 返回空列表,
        绝不能退回等比映射(那正是要消除的偏移源, 而且静默发生);
      * 非空 —— 有 OCR 时钟: 按真实对局秒对齐; 读不到时钟的帧(演播室/回放
        插播/广告)整帧丢掉, 不猜时间。

    另外每个样本的 state 都是独立副本: 否则下游给某个样本挂 recent_events
    之类的字段, 会连带改掉同一局其它所有样本(state 里的 camp1/camp2 还会
    直接别名着传进来的 battle)。
    """
    if not frames:
        return []
    parsed = sorted(((parse_frame_seconds(f), f) for f in frames),
                     key=lambda x: x[0])
    # clocks=None 表示「从没跑过 OCR」-> 允许退回等比映射(降级路径)
    # clocks={} 表示「跑了 OCR 但一帧都没读到时钟」-> 全部丢弃。
    # 这两种情况必须区分: 混为一谈会让整批数据静默退回错误的等比时间基准,
    # 那正是这个任务要消除的偏移来源。
    if clocks is not None and not clocks:
        return []
    clocks = clocks or {}
    anchors = build_anchor_map(battle)
    video_seconds = frame_video_second(parsed[-1][0])
    scale, offset = fit_offset(anchors, video_seconds)
    base_state = _build_state(battle)

    samples: List[Dict] = []
    for frame_index, frame in parsed:
        video_t = frame_video_second(frame_index)
        battle_t = clocks.get(frame)
        if battle_t is None:
            if clocks:
                # 给了 clocks 却读不到这一帧 —— 这帧不是对局画面
                # (演播室 / 回放插播 / 广告)。等比映射会给出错误的对局时间,
                # 宁可丢掉这帧, 也不能让数据集里混进两种时间基准。
                continue
            if scale != 1.0 or offset != 0.0:
                battle_t = (int(round((video_t - offset) / scale))
                            if scale else video_t)
            else:
                dur_ms = battle.get("game_duration") or 0
                battle_t = (int(video_t * dur_ms / 1000 / max(video_seconds, 1))
                            if dur_ms else video_t)
        # 每个样本必须是**独立的** state: 否则下游给某个样本的 state 挂
        # recent_events 之类的字段, 会连带改掉同一局其它所有样本,
        # 而且 state 里的 camp1/camp2 还直接别名着传进来的 battle dict。
        samples.append({
            "t_battle": max(0, battle_t),
            "frame": frame,
            "state": copy.deepcopy(base_state),
        })
    return samples
