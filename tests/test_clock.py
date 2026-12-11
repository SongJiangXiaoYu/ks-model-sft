import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.clock import ClockReader


def test_pick_clock_prefers_bottom_clock():
    """真实帧里该区域上方是比分 "2:0", 下方才是时钟 "03:24"。"""
    blocks = [
        {"text": "2:0", "score": 0.99},
        {"text": "K", "score": 0.99},
        {"text": "03:24", "score": 0.97},
    ]
    assert ClockReader._pick_clock(blocks) == 204


def test_pick_clock_ignores_score_only():
    """比分 "0:0" 冒号后只有 1 位数字, 不该被当成时钟。"""
    assert ClockReader._pick_clock([{"text": "0:0", "score": 0.99}]) is None


def test_pick_clock_returns_none_for_empty_blocks():
    assert ClockReader._pick_clock([]) is None
    assert ClockReader._pick_clock(None) is None


def test_pick_clock_rejects_invalid_seconds():
    assert ClockReader._pick_clock([{"text": "03:75"}]) is None


def test_pick_clock_rejects_absurd_minutes():
    assert ClockReader._pick_clock([{"text": "99:10"}]) is None


def test_pick_clock_takes_last_match_when_several():
    blocks = [{"text": "01:10"}, {"text": "02:20"}]
    assert ClockReader._pick_clock(blocks) == 140


def test_pick_clock_ignores_non_matching_text():
    assert ClockReader._pick_clock([{"text": "VS"}, {"text": "K"}]) is None


def test_pick_clock_prefers_small_box_height_over_order():
    """比分被误读成 "12:11"(能匹配 MM:SS, 但框高大) 与小框高的时钟 "03:24"
    同时出现时, 必须选框高小的时钟 —— 与 OCR 返回顺序无关。"""
    blocks = [
        {"text": "03:24", "box": [[0, 47], [30, 47], [30, 56], [0, 56]]},
        {"text": "12:11", "box": [[0, 0], [48, 0], [48, 47], [0, 47]]},
    ]
    assert ClockReader._pick_clock(blocks) == 204


def test_pick_clock_prefers_small_box_height_when_score_comes_last():
    """同样的两块, 换个顺序, 结果必须一样。"""
    blocks = [
        {"text": "12:11", "box": [[0, 0], [48, 0], [48, 47], [0, 47]]},
        {"text": "03:24", "box": [[0, 47], [30, 47], [30, 56], [0, 56]]},
    ]
    assert ClockReader._pick_clock(blocks) == 204


def test_pick_clock_takes_smallest_box_height_between_two_clocks():
    """两个都能匹配 MM:SS 时, 取框高最小的那个, 与顺序无关。"""
    blocks = [
        {"text": "02:20", "box": [[0, 20], [30, 20], [30, 29], [0, 29]]},
        {"text": "01:10", "box": [[0, 47], [30, 47], [30, 60], [0, 60]]},
    ]
    assert ClockReader._pick_clock(blocks) == 140


def test_pick_clock_without_box_info_falls_back_to_last_match():
    """没有框信息(单测构造的裸块)时, 取列表里的**最后一个**匹配项。

    注意: 这里故意把时间写成递减(02:20 在前, 01:10 在后)——
    旧实现是「时间最大者胜出」, 那样会返回 140; 现在按列表顺序取最后一个,
    应该返回 70。这个用例就是用来钉住新规则的。
    """
    blocks = [{"text": "02:20"}, {"text": "01:10"}]
    assert ClockReader._pick_clock(blocks) == 70


def test_pick_clock_tiebreak_prefers_lowest_on_screen():
    """框高相同时, 取位置最靠下的那个(框底 y 最大)。"""
    blocks = [
        {"text": "02:20", "box": [[0, 0], [30, 0], [30, 9], [0, 9]]},
        {"text": "01:10", "box": [[0, 47], [30, 47], [30, 56], [0, 56]]},
    ]
    assert ClockReader._pick_clock(blocks) == 70


def test_pick_clock_handles_numpy_box():
    """KS detect 模式给的 box 是 numpy 数组。

    用 `if not box` 判空会在 numpy 上抛
    "truth value of an array with more than one element is ambiguous",
    所以这个用例用真的 numpy 数组把实现钉住, 防止有人改回 `if not box`。
    """
    import numpy as np

    clock_box = np.array([[0, 47], [30, 47], [30, 56], [0, 56]],
                         dtype=np.float32)
    score_box = np.array([[0, 0], [48, 0], [48, 47], [0, 47]],
                         dtype=np.float32)
    blocks = [
        {"text": "03:24", "box": clock_box},
        {"text": "12:11", "box": score_box},
    ]
    assert ClockReader._pick_clock(blocks) == 204


def _box(top: float, height: float):
    """造一个高度为 height 的 OCR 框(4 个角点), 方便按几何写用例。"""
    return [[0, top], [10, top], [10, top + height], [0, top + height]]



def test_pick_clock_dot_form_clock_beats_kill_score():
    """OCR 把时钟的冒号读成点时("14.47"), 仍要选时钟, 不能选击杀比分 "9:10"(=550)。

    真实帧里上下两个数字都会匹配宽松正则:
      上槽 大字 = 击杀比分 '9:10'(框高约 25)
      下槽 小字 = 对局时钟 '14.47'(框高约 6)
    框高最小的那个才是时钟。
    """
    blocks = [
        {"text": "9:10", "box": _box(0, 25)},
        {"text": "14.47", "box": _box(29, 6)},
    ]
    assert ClockReader._pick_clock(blocks, region_height=40) == 887


def test_pick_clock_dot_form_clock_is_parsed():
    """点号形式照样按 MM:SS 解析: "14.03" -> 14 分 03 秒 = 843 秒。"""
    blocks = [
        {"text": "9:10", "box": _box(0, 25)},
        {"text": "14.03", "box": _box(29, 6)},
    ]
    assert ClockReader._pick_clock(blocks, region_height=40) == 843


def test_pick_clock_without_separator_is_parsed():
    """冒号整个丢掉时("1253")也要能解析: 12 分 53 秒 = 773 秒。"""
    blocks = [{"text": "1253", "box": _box(29, 6)}]
    assert ClockReader._pick_clock(blocks, region_height=40) == 773


def test_pick_clock_rejects_big_box_only_candidate():
    """只剩击杀比分(大框)时判为「本帧没有可读时钟」, 而不是把比分当对局时间。

    大框 = 框高超过区域高的 0.35(真实 640x360 抽帧区域高 38px, 阈值约 13px)。
    """
    blocks = [{"text": "9:10", "box": _box(0, 25)}]
    assert ClockReader._pick_clock(blocks, region_height=40) is None


def test_pick_clock_keeps_small_box_when_region_height_known():
    """小框高的候选不受大框拒绝影响(区域高 40px, 阈值 14px, 框高 6px)。"""
    blocks = [{"text": "9:10", "box": _box(0, 25)},
              {"text": "13:22", "box": _box(29, 6)}]
    assert ClockReader._pick_clock(blocks, region_height=40) == 802


def _make_frames(tmp_path, names):
    """造几个假帧文件 —— read_clocks 只按文件名索引, 不需要真的 jpg。"""
    for name in names:
        (tmp_path / name).write_bytes(b"x")


def _make_reader(monkeypatch, values):
    """造一个 read_clock 被替换掉的 ClockReader(不加载 OCR 引擎, 不碰网络)。"""
    from hok.clock import ClockReader
    reader = ClockReader()
    monkeypatch.setattr(reader, "read_clock", lambda fp: values[fp.name])
    return reader


def test_read_clocks_discards_clocks_beyond_game_duration(tmp_path, monkeypatch):
    """越界的时钟直接丢弃 —— 回放插播帧里的小字被误读成了对局时钟。

    实测(2026-11-18, KPL 回放): f_00108 读到 2607 秒, 而 game_duration
    只有 1271 秒, 前后邻帧才 82 秒 / 97 秒 —— 量级完全不对。
    """
    _make_frames(tmp_path, ["f_00001.jpg", "f_00002.jpg", "f_00003.jpg"])
    reader = _make_reader(monkeypatch, {
        "f_00001.jpg": 100,
        "f_00002.jpg": 2607,   # 越界(回放插播帧的误读)
        "f_00003.jpg": 200,
    })
    clocks = reader.read_clocks(tmp_path, game_duration_ms=1_271_000)
    assert clocks == {"f_00001.jpg": 100, "f_00003.jpg": 200}
    assert "f_00002.jpg" not in clocks


def test_read_clocks_keeps_clock_exactly_at_game_duration(tmp_path, monkeypatch):
    """正好等于 game_duration 的时钟要留下 —— 验收标准是「<= game_duration」。"""
    _make_frames(tmp_path, ["f_00001.jpg", "f_00002.jpg"])
    reader = _make_reader(monkeypatch, {
        "f_00001.jpg": 1184,
        "f_00002.jpg": 1185,
    })
    clocks = reader.read_clocks(tmp_path, game_duration_ms=1_184_000)
    assert clocks == {"f_00001.jpg": 1184}


def test_read_clocks_without_duration_bound_keeps_everything(tmp_path, monkeypatch):
    """不传 game_duration_ms 时不做上界限制(兼容旧行为)。"""
    _make_frames(tmp_path, ["f_00001.jpg", "f_00002.jpg"])
    reader = _make_reader(monkeypatch, {
        "f_00001.jpg": 100,
        "f_00002.jpg": 99999,
    })
    clocks = reader.read_clocks(tmp_path)
    assert clocks == {"f_00001.jpg": 100, "f_00002.jpg": 99999}


def test_read_clocks_ignores_non_positive_duration(tmp_path, monkeypatch):
    """game_duration_ms 是 0 或负数时按「没有上界」处理, 不能把帧全丢掉。"""
    _make_frames(tmp_path, ["f_00001.jpg"])
    reader = _make_reader(monkeypatch, {"f_00001.jpg": 100})
    assert reader.read_clocks(tmp_path, game_duration_ms=0) == {"f_00001.jpg": 100}
    assert reader.read_clocks(tmp_path, game_duration_ms=-1) == {"f_00001.jpg": 100}


def test_read_clocks_uses_more_than_one_thread(tmp_path, monkeypatch):
    """并发读帧: 同一批帧必须落在多个线程上。

    ONNX session 不是线程安全的, 所以每个 worker 线程要有自己的引擎 ——
    这条测试钉住「确实并行了」, 不是「看起来并行了」。
    """
    names = [f"f_{i:05d}.jpg" for i in range(1, 9)]
    _make_frames(tmp_path, names)
    threads = []
    lock = threading.Lock()

    def fake_read_clock(fp):
        with lock:
            threads.append(threading.get_ident())
        time.sleep(0.02)      # 让两个 worker 都有活干
        return 10

    reader = ClockReader()
    monkeypatch.setattr(reader, "read_clock", fake_read_clock)
    clocks = reader.read_clocks(tmp_path)

    assert len(clocks) == 8
    assert len(set(threads)) >= 2, "read_clocks 没有真的并发"


def test_read_clocks_result_equals_serial_reading(tmp_path, monkeypatch):
    """并发读出来的结果必须与串行逐帧读**完全一致**(值和键集合都相同)。"""
    names = [f"f_{i:05d}.jpg" for i in range(1, 7)]
    _make_frames(tmp_path, names)
    values = {name: 10 * i for i, name in enumerate(names, 1)}

    reader = ClockReader()
    monkeypatch.setattr(reader, "read_clock", lambda fp: values[fp.name])
    parallel = reader.read_clocks(tmp_path)

    serial = {name: values[name] for name in sorted(names)}
    assert parallel == serial
    # 键顺序也要一致(按帧名排序), clocks.json 才可复现
    assert list(parallel) == sorted(names)


def test_read_clocks_output_is_byte_stable_across_runs(tmp_path, monkeypatch):
    """跑两次结果必须一模一样(键顺序也一致)—— clocks.json 要字节可复现。"""
    names = [f"f_{i:05d}.jpg" for i in range(1, 5)]
    _make_frames(tmp_path, names)
    values = {name: 10 * i for i, name in enumerate(names, 1)}

    reader = ClockReader()
    monkeypatch.setattr(reader, "read_clock", lambda fp: values[fp.name])
    first = reader.read_clocks(tmp_path)
    second = reader.read_clocks(tmp_path)

    assert first == second
    assert list(first) == list(second)
    assert json.dumps(first) == json.dumps(second)


def test_read_clocks_drops_out_of_range_in_parallel_mode(tmp_path, monkeypatch):
    """并发模式下越界丢弃照样生效(上界逻辑不能被并发改坏)。"""
    names = [f"f_{i:05d}.jpg" for i in range(1, 5)]
    _make_frames(tmp_path, names)
    values = {
        "f_00001.jpg": 100,
        "f_00002.jpg": 2607,   # 越界
        "f_00003.jpg": 200,
        "f_00004.jpg": 2607,   # 越界
    }

    reader = ClockReader()
    monkeypatch.setattr(reader, "read_clock", lambda fp: values[fp.name])
    clocks = reader.read_clocks(tmp_path, game_duration_ms=1_271_000)

    assert clocks == {"f_00001.jpg": 100, "f_00003.jpg": 200}
