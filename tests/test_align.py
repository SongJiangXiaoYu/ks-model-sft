import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.align import (align_battle, build_anchor_map, fit_offset,
                       map_battle_to_video, parse_frame_seconds)


def test_parse_frame_seconds():
    assert parse_frame_seconds("f_00125.jpg") == 125
    assert parse_frame_seconds("f_00005.jpg") == 5


def test_parse_frame_seconds_accepts_any_prefix_and_path():
    """帧名前缀不固定(f_ / g_ 都行), 路径里的目录名不能参与匹配。"""
    assert parse_frame_seconds("g_003.jpg") == 3
    assert parse_frame_seconds("frames/f_00125.jpg") == 125
    assert parse_frame_seconds("C:/tmp/x/f_00007.jpg") == 7


def test_parse_frame_seconds_raises_on_bad_name():
    import pytest
    with pytest.raises(ValueError):
        parse_frame_seconds("notaframe.jpg")


def test_fit_offset_with_two_anchors_is_exact():
    anchors = [(60, 70), (120, 140)]
    scale, offset = fit_offset(anchors)
    assert abs(map_battle_to_video(60, scale, offset) - 70) <= 1
    assert abs(map_battle_to_video(120, scale, offset) - 140) <= 1


def test_fit_offset_without_anchors_uses_identity():
    scale, offset = fit_offset([])
    assert scale == 1.0
    assert offset == 0.0


def test_fit_offset_with_identical_x_returns_identity():
    scale, offset = fit_offset([(60, 70), (60, 90)])
    assert scale == 1.0
    assert offset == 0.0


def test_build_anchor_map_reads_video_list():
    battle = {"video_list": [{"battle_time": 60000, "video_time": 70}]}
    assert build_anchor_map(battle) == [(60, 70)]


def test_align_battle_produces_samples_with_frames():
    battle = {
        "battle_id": "b1",
        "game_duration": 600000,
        "camp1": {"kill_num": 3, "gold": 12000},
    }
    frames = ["f_00010.jpg", "f_00020.jpg", "f_00030.jpg"]
    samples = align_battle(battle, frames)
    assert len(samples) == 3
    assert samples[0]["frame"] == "f_00010.jpg"
    assert "state" in samples[0]
    assert samples[0]["t_battle"] >= 0


def test_align_battle_empty_frames_returns_empty():
    assert align_battle({"game_duration": 600000}, []) == []


def test_align_battle_uses_ocr_clocks_when_given():
    """有 OCR 时钟就必须用它, 不能退回等比映射。"""
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {"gold": 12000}, "camp2": {"gold": 11000}}
    frames = ["f_00010.jpg", "f_00020.jpg"]
    clocks = {"f_00010.jpg": 86, "f_00020.jpg": 204}
    samples = align_battle(battle, frames, clocks)
    assert [s["t_battle"] for s in samples] == [86, 204]


def test_align_battle_falls_back_to_proportional_without_clocks():
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {}, "camp2": {}}
    samples = align_battle(battle, ["f_00010.jpg", "f_00020.jpg"])
    assert len(samples) == 2
    assert samples[0]["t_battle"] >= 0


def test_align_battle_state_contains_player_fields():
    battle = {
        "battle_id": "b1",
        "game_duration": 600000,
        "battle_player_list": [
            {"hero_name": "澜", "position_desc": "打野", "kill_num": 3,
             "camp": 1, "gold": 9000},
        ],
    }
    samples = align_battle(battle, ["f_00010.jpg"])
    players = samples[0]["state"]["players"]
    assert players[0]["hero_name"] == "澜"
    assert players[0]["kill_num"] == 3


def test_align_battle_drops_frames_without_ocr_clock():
    """给了 clocks 时, 读不到时钟的帧(演播室/回放插播/广告)必须整帧丢掉。

    等比映射会猜一个 t_battle 混进来, 那样同一个数据集里就有两种时间基准,
    训练集直接被污染。宁可少一帧, 不能猜。
    """
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {"gold": 12000}, "camp2": {"gold": 11000}}
    frames = ["f_00010.jpg", "f_00020.jpg", "f_00030.jpg"]
    clocks = {"f_00010.jpg": 86, "f_00030.jpg": 204}
    samples = align_battle(battle, frames, clocks)
    assert [s["frame"] for s in samples] == ["f_00010.jpg", "f_00030.jpg"]
    assert [s["t_battle"] for s in samples] == [86, 204]


def test_align_battle_empty_clocks_returns_no_samples():
    """clocks={} 与 clocks=None 必须区分开。

    clocks={}  = 跑了 OCR 但一帧都没读到时钟 -> 这一局没有可用样本,
    绝不能退回等比映射(那正是要消除的偏移源, 而且静默发生)。
    clocks=None = 从没跑过 OCR -> 才允许等比兜底。
    """
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {}, "camp2": {}}
    frames = ["f_00010.jpg", "f_00020.jpg"]
    assert align_battle(battle, frames, {}) == []
    assert len(align_battle(battle, frames, None)) == 2


def test_align_battle_samples_have_independent_state():
    """每个样本的 state 必须互相独立。

    否则下游给某个样本挂 recent_events 之类的字段, 会连带改掉同一局
    其它所有样本, 而且 state 里的 camp1/camp2 还直接别名着传进来的 battle。
    """
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {"kill_num": 3, "gold": 12000},
              "camp2": {"kill_num": 1, "gold": 11000}}
    samples = align_battle(battle, ["f_00010.jpg", "f_00020.jpg"])
    assert samples[0]["state"] is not samples[1]["state"]
    assert samples[0]["state"]["camp1"] is not samples[1]["state"]["camp1"]
    assert samples[0]["state"]["camp1"] is not battle["camp1"]

    samples[0]["state"]["recent_events"] = ["x"]
    samples[0]["state"]["camp1"]["kill_num"] = 99
    assert "recent_events" not in samples[1]["state"]
    assert samples[1]["state"]["camp1"]["kill_num"] == 3
    assert battle["camp1"]["kill_num"] == 3


def test_align_battle_keeps_all_frames_when_no_clocks_supplied():
    """完全没跑 OCR 时(clocks=None), 全部帧都按等比映射兜底, 一帧都不能丢。

    注意这里必须是 None 而不是 {} —— {} 的含义是「跑了 OCR 但一帧都没读到
    时钟」, 那种情况要返回空列表。
    """
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {}, "camp2": {}}
    samples = align_battle(battle, ["f_00010.jpg", "f_00020.jpg"], None)
    assert len(samples) == 2
    # 等比映射: 视频第 10/20 秒对应整局(600 秒)的一半与全部
    assert [s["t_battle"] for s in samples] == [300, 600]
