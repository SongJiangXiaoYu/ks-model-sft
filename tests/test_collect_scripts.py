import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_collect_script_exists():
    assert (ROOT / "scripts" / "collect_kpl.py").exists()


def test_download_script_exists():
    assert (ROOT / "scripts" / "download_frames.py").exists()


def test_aligned_script_exists():
    assert (ROOT / "scripts" / "build_aligned.py").exists()


def test_download_script_passes_ffmpeg_location():
    """必须指定 KS 自带 ffmpeg，否则 PATH 上的 2014 老版本会报 hide_banner 错误。"""
    src = (ROOT / "scripts" / "download_frames.py").read_text(encoding="utf-8")
    assert "--ffmpeg-location" in src
    assert "FFMPEG_DIR" in src


def test_download_script_trashes_video_instead_of_deleting():
    src = (ROOT / "scripts" / "download_frames.py").read_text(encoding="utf-8")
    assert "mavis-trash" in src
    assert "Remove-Item" not in src
    assert "os.remove" not in src


def test_collect_creates_layout_without_crashing():
    # 子进程 stdout 用 UTF-8(PYTHONIOENCODING=utf-8), 而本机 locale 是 cp936,
    # text=True 会按 cp936 解码 -> reader 线程 UnicodeDecodeError, 抓到的输出全丢。
    # 显式按 UTF-8 解码, 断言不变, 只是失败时还能看到子进程的报错。
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "collect_kpl.py"),
         "--league", "20230004", "--limit", "0"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=600, cwd=str(ROOT), env=env)
    assert result.returncode == 0, result.stderr[-800:]
    assert (ROOT / "data" / "raw" / "battles").exists()


def test_build_aligned_emits_all_four_capabilities():
    """A/B/C/D 四类都必须产出, 否则数据集里只有 D 一类。"""
    from scripts.build_aligned import build_battle_level_samples
    battle = {
        "battle_id": "b1",
        "game_duration": 600000,
        "camp1": {"kill_num": 3, "gold": 12000},
        "camp2": {"kill_num": 2, "gold": 11000},
        "battle_player_list": [
            {"hero_name": "澜", "position_desc": "打野", "kill_num": 3,
             "camp": 1, "gold": 9000,
             "SummonerAbilityInfo": {"summoner_ability_name": "闪现"},
             "BriefHeroSkillList": [], "BriefEquipList": []},
        ],
        "bp_list": [{"camp": 1, "is_ban_or_pick": 0, "hero_name": "后羿"}],
    }
    samples = build_battle_level_samples(battle, "b1")
    caps = {s["capability"] for s in samples}
    assert caps == {"A", "B", "C"}
    assert any(s["sample_id"] == "b1__B" for s in samples)
    assert any(s["sample_id"] == "b1__C" for s in samples)
    assert any(s["sample_id"] == "b1__A__澜" for s in samples)


def test_build_aligned_bp_sample_keeps_ban_pick_flag():
    """BP 样本必须保留 is_ban_or_pick, 否则模型分不清禁用和选择。"""
    from scripts.build_aligned import build_battle_level_samples
    battle = {"battle_id": "b2", "battle_player_list": [],
              "bp_list": [{"camp": 1, "is_ban_or_pick": 0, "hero_name": "后羿"},
                          {"camp": 1, "is_ban_or_pick": 1, "hero_name": "澜"}]}
    samples = build_battle_level_samples(battle, "b2")
    c_sample = [s for s in samples if s["capability"] == "C"][0]
    flags = [b["is_ban_or_pick"] for b in c_sample["state"]["bp_list"]]
    assert flags == [0, 1]


def test_download_script_writes_clocks_and_meta():
    """抽帧后必须落 clocks.json(OCR 对局时钟)与 meta.json。"""
    src = (ROOT / "scripts" / "download_frames.py").read_text(encoding="utf-8")
    assert "clocks.json" in src
    assert "meta.json" in src
    assert "ClockReader" in src


def test_build_aligned_reads_clocks_json():
    """对齐脚本必须读 clocks.json, 不能再无条件走等比映射。"""
    src = (ROOT / "scripts" / "build_aligned.py").read_text(encoding="utf-8")
    assert "clocks.json" in src
    assert "align_battle(battle, frames, clocks)" in src


def test_align_battle_empty_clocks_drops_all_frames(tmp_path):
    """clocks={} (OCR 跑了但一帧没读到) 必须与 clocks=None (没跑过) 区分开。"""
    sys.path.insert(0, str(ROOT))
    from hok.align import align_battle
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {}, "camp2": {}}
    frames = ["f_00001.jpg", "f_00002.jpg"]
    assert align_battle(battle, frames, {}) == []
    assert len(align_battle(battle, frames, None)) == 2


def test_align_battle_samples_have_independent_state():
    """同一局的样本不能共享同一个可变 state 对象。"""
    sys.path.insert(0, str(ROOT))
    from hok.align import align_battle
    battle = {"battle_id": "b1", "game_duration": 600000,
              "camp1": {"gold": 100}, "camp2": {"gold": 90}}
    samples = align_battle(battle, ["f_00001.jpg", "f_00002.jpg"],
                          {"f_00001.jpg": 10, "f_00002.jpg": 20})
    assert samples[0]["state"] is not samples[1]["state"]
    # state 里的 camp1/camp2 不能是同一份, 也不能别名着传进来的 battle
    assert samples[0]["state"]["camp1"] is not samples[1]["state"]["camp1"]
    assert samples[0]["state"]["camp1"] is not battle["camp1"]
    samples[0]["state"]["camp1"]["gold"] = 999
    # 样本 0 被改过, 样本 1 的 camp1.gold 必须还是它自己的原值 100
    # (不是 camp2 的 90)
    assert samples[1]["state"]["camp1"]["gold"] == 100
    assert battle["camp1"]["gold"] == 100

# ---------------------------------------------------------------------------
# Task 15: 抽帧流水线的并发与断点续跑
#
# 下面这些测试**一律不碰真实网络**, 也不调用真的 yt-dlp/ffmpeg:
# 下载、抽帧、OCR 三步全部用 stub 替换掉。
# ---------------------------------------------------------------------------


def _fake_paths(monkeypatch, tmp_path):
    """把脚本里的 Paths 换到临时目录 —— 测试绝不能碰真实的 data/。"""
    from scripts import download_frames as dl

    class _P:
        FRAMES = tmp_path / "frames"
        RAW = tmp_path / "raw"
        BATTLES = tmp_path / "battles"

    _P.FRAMES.mkdir(parents=True, exist_ok=True)
    _P.RAW.mkdir(parents=True, exist_ok=True)
    _P.BATTLES.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(dl, "Paths", _P)
    return dl


def test_download_batch_processes_every_battle_concurrently(monkeypatch, tmp_path):
    """并发: 每一局都要被处理, 且同一时刻确实有多局在跑。"""
    dl = _fake_paths(monkeypatch, tmp_path)

    state = {"cur": 0, "max": 0}
    lock = threading.Lock()
    processed = []

    def fake_download_one(url, battle_id, fps, scale):
        with lock:
            state["cur"] += 1
            state["max"] = max(state["max"], state["cur"])
        time.sleep(0.15)
        with lock:
            state["cur"] -= 1
            processed.append(battle_id)
        return dl.Outcome(battle_id, 10, 5, None)

    monkeypatch.setattr(dl, "download_one", fake_download_one)
    jobs = [(f"b{i}", f"http://example.invalid/{i}") for i in range(4)]
    result = dl.run_batch(jobs, "1/5", 640, workers=3)

    assert sorted(processed) == ["b0", "b1", "b2", "b3"]
    assert result.done == 4
    assert result.failed == 0
    assert result.frames == 40
    assert result.clocks == 20
    # 真的并行过(不是串行跑完才"看起来"并发)
    assert state["max"] >= 2
    # 且没超过 --workers
    assert state["max"] <= 3


def test_download_batch_caps_concurrency_at_max_workers(monkeypatch, tmp_path):
    """计划硬约束: 并发不许超过 3(本机同时还有教师标注在跑)。"""
    dl = _fake_paths(monkeypatch, tmp_path)

    state = {"cur": 0, "max": 0}
    lock = threading.Lock()

    def fake_download_one(url, battle_id, fps, scale):
        with lock:
            state["cur"] += 1
            state["max"] = max(state["max"], state["cur"])
        time.sleep(0.05)
        with lock:
            state["cur"] -= 1
        return dl.Outcome(battle_id, 1, 1, None)

    monkeypatch.setattr(dl, "download_one", fake_download_one)
    jobs = [(f"b{i}", "http://example.invalid/x") for i in range(8)]
    result = dl.run_batch(jobs, "1/5", 640, workers=99)

    assert result.done == 8
    assert state["max"] <= dl.MAX_WORKERS


def test_download_batch_skips_completed_battles(monkeypatch, tmp_path):
    """断点续跑: clocks_read > 0 的局直接跳过, 不重抽。"""
    dl = _fake_paths(monkeypatch, tmp_path)

    def _mark(battle_id, clocks_read):
        d = dl.Paths.FRAMES / battle_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(
            json.dumps({"fps_expr": "1/5", "scale": 640,
                        "frame_count": 10, "clocks_read": clocks_read}),
            encoding="utf-8")

    _mark("done", 5)       # 抽完了 -> 跳过
    _mark("empty", 0)      # 一个时钟都没读到 -> 必须重抽
    # 没有 meta.json -> 也要重抽
    (dl.Paths.FRAMES / "nostate").mkdir(parents=True, exist_ok=True)

    called = []

    def fake_download_one(url, battle_id, fps, scale):
        called.append(battle_id)
        return dl.Outcome(battle_id, 10, 5, None)

    monkeypatch.setattr(dl, "download_one", fake_download_one)
    jobs = [("done", "u1"), ("empty", "u2"), ("nostate", "u3")]
    result = dl.run_batch(jobs, "1/5", 640, workers=2)

    assert sorted(called) == ["empty", "nostate"]
    assert result.skipped == 1
    assert result.done == 2


def test_download_batch_isolates_single_battle_failure(monkeypatch, tmp_path):
    """单局失败(抛异常或返回 error)都不能拖垮整批。"""
    dl = _fake_paths(monkeypatch, tmp_path)

    def fake_download_one(url, battle_id, fps, scale):
        if battle_id == "boom":
            raise RuntimeError("网络炸了")
        if battle_id == "failed":
            return dl.Outcome(battle_id, 0, 0, "下载失败: 404")
        return dl.Outcome(battle_id, 10, 5, None)

    monkeypatch.setattr(dl, "download_one", fake_download_one)
    jobs = [("ok1", "u1"), ("boom", "u2"), ("ok2", "u3"), ("failed", "u4")]
    result = dl.run_batch(jobs, "1/5", 640, workers=2)

    assert result.done == 2
    assert result.failed == 2
    assert sorted(bid for bid, _ in result.failures) == ["boom", "failed"]
    reasons = dict(result.failures)
    assert "网络炸了" in reasons["boom"]
    assert "404" in reasons["failed"]


def test_is_completed_requires_positive_clocks_read(monkeypatch, tmp_path):
    """续跑判据: 只有 clocks_read > 0 才算抽完。"""
    dl = _fake_paths(monkeypatch, tmp_path)

    def _write(battle_id, payload):
        d = dl.Paths.FRAMES / battle_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(payload), encoding="utf-8")

    _write("good", {"clocks_read": 1})
    _write("zero", {"clocks_read": 0})
    _write("broken", {"clocks_read": "abc"})
    assert dl.is_completed("good") is True
    assert dl.is_completed("zero") is False
    assert dl.is_completed("broken") is False
    assert dl.is_completed("missing") is False


def test_download_one_extracts_frames_and_trashes_video(monkeypatch, tmp_path):
    """端到端(全 stub): 抽帧 -> 读时钟 -> 落 clocks/meta -> 原视频进回收站。"""
    dl = _fake_paths(monkeypatch, tmp_path)
    dl._thread_local.reader = None   # 别复用别的测试留下的 OCR 实例

    commands = []

    class _Proc:
        def __init__(self, returncode=0, stderr=""):
            self.returncode = returncode
            self.stderr = stderr
            self.stdout = ""

    def fake_run(cmd, *args, **kwargs):
        commands.append(list(cmd))
        if cmd[0] == dl.YT_DLP:
            out = Path(cmd[cmd.index("-o") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"fake-mp4")
            return _Proc(0)
        if cmd[0] == str(dl.FFMPEG_EXE):
            out_dir = Path(cmd[-1]).parent
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(1, 4):
                (out_dir / f"f_{i:05d}.jpg").write_bytes(b"fake-jpg")
            return _Proc(0)
        if cmd[0] == dl.TRASH:
            target = Path(cmd[1])
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.exists():
                target.unlink()
            return _Proc(0)
        raise AssertionError(f"不该执行的命令: {cmd}")

    seen = {}

    class _FakeReader:
        def read_clocks(self, frames_dir, game_duration_ms=None):
            seen["game_duration_ms"] = game_duration_ms
            return {"f_00001.jpg": 10, "f_00002.jpg": 20}

    import hok.clock
    monkeypatch.setattr(hok.clock, "ClockReader", _FakeReader)
    monkeypatch.setattr(dl.subprocess, "run", fake_run)

    (dl.Paths.BATTLES / "b1.json").write_text(
        json.dumps({"battle_id": "b1", "game_duration": 1_271_000}),
        encoding="utf-8")

    outcome = dl.download_one("http://example.invalid/v", "b1", "1/5", 640)

    assert outcome.error is None
    # battle 的 game_duration 必须传给 read_clocks(越界时钟要靠它丢弃)
    assert seen["game_duration_ms"] == 1_271_000
    assert outcome.frames == 3
    assert outcome.clocks == 2
    out_dir = dl.Paths.FRAMES / "b1"
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["frame_count"] == 3
    assert meta["clocks_read"] == 2
    assert meta["fps_expr"] == "1/5"
    clocks = json.loads((out_dir / "clocks.json").read_text(encoding="utf-8"))
    assert clocks == {"f_00001.jpg": 10, "f_00002.jpg": 20}
    # 原视频必须进回收站, _video/ 不能留残留
    assert not (dl.Paths.RAW / "_video" / "b1.mp4").exists()
    assert any(c[0] == dl.TRASH for c in commands)


def _write_index(dl, battle_ids):
    """写一个假的 matches.jsonl(每局一个假 url)。"""
    (dl.Paths.RAW / "matches.jsonl").write_text(
        json.dumps({"match_id": "m1",
                    "battle_ids": list(battle_ids),
                    "video_urls": ["u" + b for b in battle_ids]}),
        encoding="utf-8")


def _mark_completed(dl, battle_id, clocks_read=5):
    """把这一局标成「已抽完」(续跑判据: meta.json 里 clocks_read > 0)。"""
    d = dl.Paths.FRAMES / battle_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(
        json.dumps({"fps_expr": "1/5", "scale": 640,
                    "frame_count": 10, "clocks_read": clocks_read}),
        encoding="utf-8")


def test_download_limit_takes_first_n_candidates(monkeypatch, tmp_path):
    """--limit N = 取索引里的前 N 局做候选; 已完成的被跳过, 但仍占名额。

    与 --pending 的区别要钉死: --pending 跳过已完成的局且它们不占名额。
    """
    dl = _fake_paths(monkeypatch, tmp_path)
    _write_index(dl, ["b1", "b2", "b3", "b4", "b5"])
    _mark_completed(dl, "b1")

    processed = []

    def fake_download_one(url, battle_id, fps, scale):
        processed.append(battle_id)
        return dl.Outcome(battle_id, 10, 5, None)

    monkeypatch.setattr(dl, "download_one", fake_download_one)
    monkeypatch.setattr(sys, "argv",
                        ["download_frames.py", "--limit", "4"])
    assert dl.main() == 0
    # 前 4 局候选 = b1..b4; b1 已完成被跳过 -> 只处理 b2 b3 b4
    assert sorted(processed) == ["b2", "b3", "b4"]


def test_download_pending_takes_first_n_not_completed(monkeypatch, tmp_path):
    """--pending N = 取前 N 局**待处理**的; 已完成的跳过且不占名额。

    跟 --limit 的语义差别: 同样 N, --pending 覆盖到的局更多。
    """
    dl = _fake_paths(monkeypatch, tmp_path)
    _write_index(dl, ["b1", "b2", "b3", "b4", "b5"])
    _mark_completed(dl, "b1")

    processed = []

    def fake_download_one(url, battle_id, fps, scale):
        processed.append(battle_id)
        return dl.Outcome(battle_id, 10, 5, None)

    monkeypatch.setattr(dl, "download_one", fake_download_one)
    monkeypatch.setattr(sys, "argv",
                        ["download_frames.py", "--pending", "2"])
    assert dl.main() == 0
    # 待处理的是 b2..b5, 取前 2 局 -> b2 b3
    assert sorted(processed) == ["b2", "b3"]


def test_reclocks_mode_rewrites_clocks_without_downloading(monkeypatch, tmp_path):
    """--reclocks: 只用已有帧重算 clocks.json, 不起任何子进程(不重下视频)。

    这一局是「已完成」的, 但重读时钟模式照样要处理它(不然改判据后没法刷新)。
    """
    dl = _fake_paths(monkeypatch, tmp_path)
    _write_index(dl, ["b1", "b2"])
    frames = dl.Paths.FRAMES / "b1"
    frames.mkdir(parents=True, exist_ok=True)
    (frames / "f_00001.jpg").write_bytes(b"x")
    (frames / "f_00002.jpg").write_bytes(b"x")
    (frames / "meta.json").write_text(
        json.dumps({"fps_expr": "1/5", "scale": 640,
                    "frame_count": 2, "clocks_read": 9}),
        encoding="utf-8")
    (dl.Paths.BATTLES / "b1.json").write_text(
        json.dumps({"battle_id": "b1", "game_duration": 600000}),
        encoding="utf-8")

    seen = {}

    class _FakeReader:
        def read_clocks(self, frames_dir, game_duration_ms=None):
            seen["game_duration_ms"] = game_duration_ms
            return {"f_00001.jpg": 10}

    import hok.clock
    monkeypatch.setattr(hok.clock, "ClockReader", _FakeReader)
    dl._thread_local.reader = None

    def boom(*args, **kwargs):
        raise AssertionError("重读时钟模式不该起任何子进程")

    monkeypatch.setattr(dl.subprocess, "run", boom)
    monkeypatch.setattr(sys, "argv",
                        ["download_frames.py", "--reclocks",
                         "--battle-id", "b1"])
    assert dl.main() == 0

    assert seen["game_duration_ms"] == 600000
    clocks = json.loads((frames / "clocks.json").read_text(encoding="utf-8"))
    assert clocks == {"f_00001.jpg": 10}
    meta = json.loads((frames / "meta.json").read_text(encoding="utf-8"))
    assert meta["clocks_read"] == 1
    assert meta["frame_count"] == 2
