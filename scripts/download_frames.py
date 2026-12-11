"""下载腾讯视频回放并抽帧。原视频抽完立即丢进回收站。

本脚本支持**并发**(--workers)与**断点续跑**(默认开启)。

断点续跑判据: `data/frames/<battle_id>/meta.json` 里 `clocks_read > 0`。
  抽帧是小时级任务, 中断后重跑不能从头再来 —— 已经抽好的局直接跳过,
  既不重下视频也不重抽帧。
  meta.json 缺失/损坏/clocks_read 为 0 的局视为"没抽完", 会重抽。

单局失败(下载失败/ffmpeg 失败/OCR 失败)只记进失败清单, 不影响其它局,
  最后统一汇总。

并发上限 MAX_WORKERS=3: ffmpeg/yt-dlp 都吃 CPU 与带宽, 本机同时还有教师
  标注任务在跑, 计划里明确要求"并发不要超过 3"。
"""
import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import FFMPEG_DIR, FFMPEG_EXE, Paths, YT_DLP, ensure_dirs

TRASH = r"<LOCAL_PATH>"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 并发上限 —— ffmpeg/yt-dlp 都吃 CPU 与带宽, 本机同时还有教师标注任务在跑。
MAX_WORKERS = 3

# 单局下载 / 抽帧的超时(秒)
DOWNLOAD_TIMEOUT = 3600
FRAME_TIMEOUT = 1800

_print_lock = threading.Lock()
_thread_local = threading.local()


class Outcome(NamedTuple):
    """一局的处理结果。error 为 None 表示成功。"""

    battle_id: str
    frames: int
    clocks: int
    error: Optional[str] = None


class BatchResult(NamedTuple):
    """一批局的汇总。"""

    done: int                  # 抽成功的局数
    skipped: int               # 续跑跳过的局数
    failed: int                # 失败的局数
    frames: int                # 抽出的总帧数
    clocks: int                # 读到的总时钟数
    failures: List[Tuple[str, str]]   # (battle_id, 失败原因)


def _log(msg: str) -> None:
    """并发下打印要加锁, 否则多线程输出会互相穿插。"""
    with _print_lock:
        print(msg, flush=True)


def _trash(path: Path) -> None:
    """安全删除：走 mavis-trash，不做永久删除。"""
    if not path.exists():
        return
    subprocess.run([TRASH, str(path)], check=False, creationflags=NO_WINDOW)


def is_completed(battle_id: str) -> bool:
    """这一局是否已经抽完(断点续跑的判据)。

    已有 `data/frames/<battle_id>/meta.json` 且 `clocks_read > 0` 才算抽完:
    clocks_read 为 0 说明 OCR 一个时钟都没读到, 这局的帧没有可靠时间基准,
    必须重抽。
    """
    meta_path = Paths.FRAMES / battle_id / "meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict):
        return False
    try:
        return int(meta.get("clocks_read") or 0) > 0
    except (TypeError, ValueError):
        return False


def load_game_duration_ms(battle_id: str) -> Optional[int]:
    """读这一局 battle JSON 的 game_duration(毫秒)。

    时钟上界要用它: 回放插播帧里的小字会被 OCR 误读成对局时钟, 读出来的
    值能远远超过对局时长(实测见过 2607 秒 vs game_duration 1271 秒),
    那种帧必须丢掉。

    读不到 / 非法 / 非正数 -> 返回 None, 表示不做上界限制(兼容旧行为)。
    """
    path = Paths.BATTLES / f"{battle_id}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        gd = int(data.get("game_duration"))
    except (TypeError, ValueError):
        return None
    return gd if gd > 0 else None


def _clock_reader():
    """每个工作线程一个 ClockReader(线程内复用)。

    OCR 引擎加载约 3 秒, 一局一个实例太浪费; 但 ClockReader 不是线程安全的,
    所以按线程各建各的, 不跨线程共享。
    """
    reader = getattr(_thread_local, "reader", None)
    if reader is None:
        from hok.clock import ClockReader
        reader = ClockReader()
        _thread_local.reader = reader
    return reader


def _reset_out_dir(out_dir: Path) -> None:
    """重抽前把旧输出目录整个丢进回收站, 再重建空目录。

    为什么要清: ffmpeg 从 f_00001 开始写, 上一轮抽到 400 帧而这轮只抽到
    300 帧时, 旧的 f_00301~f_00400 会留在目录里, 而 meta.frame_count 记的是
    300 —— 帧数与实际文件数对不上, 下游对齐会读到错帧。
    删除走回收站(不永久删除), 与"抽完即删"的既有做法一致。
    """
    if out_dir.exists():
        _trash(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


def download_one(url: str, battle_id: str, fps: str, scale: int) -> Outcome:
    """下载一局视频 -> 抽帧 -> OCR 读对局时钟。

    失败不抛异常, 只把原因放进返回值的 error 字段 —— 抽帧流水线要能扛住
    单局失败, 不能因为一局网络抖动整批中断。
    """
    out_dir = Paths.FRAMES / battle_id
    video = Paths.RAW / "_video" / f"{battle_id}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)

    # 上一轮可能留下了半截 mp4。yt-dlp 看到同名文件会当"已下载"直接跳过,
    # 于是 ffmpeg 会拿半截视频抽帧 —— 而 clocks 仍可能 > 0, 续跑就会把这局
    # 误判成"已完成"。所以下载前先清掉残留。
    if video.exists():
        _trash(video)

    cmd = [
        YT_DLP, "--no-warnings",
        "--ffmpeg-location", str(FFMPEG_DIR),
        "-f", "shd-0",
        "-o", str(video),
        url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True,
                             timeout=DOWNLOAD_TIMEOUT, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        _trash(video)
        return Outcome(battle_id, 0, 0, f"下载超时({DOWNLOAD_TIMEOUT}s)")
    except Exception as exc:  # noqa: BLE001 - 单局异常不能拖垮整批
        _trash(video)
        return Outcome(battle_id, 0, 0, f"下载异常: {exc}")
    if res.returncode != 0 or not video.exists():
        # 半截文件必须清掉, 否则 _video/ 会残留 mp4(Task 7 的验收项)
        _trash(video)
        return Outcome(battle_id, 0, 0, f"下载失败: {res.stderr[-300:]}")

    # 下载成功才清旧帧: 下载失败时保留上一轮的帧, 下次重跑还能复用。
    _reset_out_dir(out_dir)

    frame_cmd = [
        str(FFMPEG_EXE), "-hide_banner", "-loglevel", "error",
        "-i", str(video),
        "-vf", f"fps={fps},scale={scale}:-1",
        "-q:v", "4",
        str(out_dir / "f_%05d.jpg"),
    ]
    try:
        fres = subprocess.run(frame_cmd, capture_output=True, text=True,
                              timeout=FRAME_TIMEOUT, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        _trash(video)
        return Outcome(battle_id, 0, 0, f"ffmpeg 抽帧超时({FRAME_TIMEOUT}s)")
    except Exception as exc:  # noqa: BLE001
        _trash(video)
        return Outcome(battle_id, 0, 0, f"ffmpeg 异常: {exc}")
    if fres.returncode != 0:
        _trash(video)
        return Outcome(battle_id, 0, 0, f"ffmpeg 失败: {fres.stderr[-300:]}")

    # ---- 读对局时钟(OCR), 落 clocks.json ----
    # 帧文件名里的数字是**帧序号**不是视频秒; 真正的时间基准来自帧里
    # 游戏 HUD 的时钟(见 hok/clock.py)。抽完帧立刻读, 免得后面再扫一遍。
    clocks = {}
    error = None
    try:
        gd_ms = load_game_duration_ms(battle_id)
        clocks = _clock_reader().read_clocks(out_dir, game_duration_ms=gd_ms)
    except Exception as exc:  # noqa: BLE001 - 读不到时钟不应中断抽帧
        error = f"读时钟失败({exc}), 该局将退回等比映射"
        _log(f"  {battle_id}: {error}")
    (out_dir / "clocks.json").write_text(
        json.dumps(clocks, ensure_ascii=False, indent=1), encoding="utf-8")
    # meta.json: 记录抽帧参数。等比映射要知道帧序号对应多少视频秒。
    n_frames = len(list(out_dir.glob("f_*.jpg")))
    (out_dir / "meta.json").write_text(
        json.dumps({"fps_expr": fps, "scale": scale,
                    "frame_count": n_frames,
                    "clocks_read": len(clocks)}, ensure_ascii=False, indent=1),
        encoding="utf-8")

    _trash(video)
    _log(f"{battle_id}: {n_frames} 帧, 读到时钟 {len(clocks)} 个")
    return Outcome(battle_id, n_frames, len(clocks), error)


def _safe_work(worker, job: Tuple[str, str]) -> Outcome:
    """单局处理的总兜底: 任何异常都只影响这一局, 不会拖垮整批。"""
    try:
        return worker(job)
    except Exception as exc:  # noqa: BLE001 - 任何异常都不能拖垮整批
        return Outcome(job[0], 0, 0, f"未预期异常: {exc}")


def _download_worker(fps: str, scale: int):
    """抽帧 worker: 下载 -> 抽帧 -> 读时钟。"""
    def _run(job: Tuple[str, str]) -> Outcome:
        battle_id, url = job
        return download_one(url, battle_id, fps, scale)
    return _run


def _reclocks_worker(job: Tuple[str, str]) -> Outcome:
    """重读时钟 worker: 只用已有的帧, 不碰网络。"""
    return reclocks_one(job[0])


def reclocks_one(battle_id: str) -> Outcome:
    """只重读时钟: 用已有的帧重算 clocks.json, 不重下视频也不重抽帧。

    用途: 时钟判据或抽帧规则改了之后, 不用重新下载几百 MB 视频就能重算
    时钟(实测一局 300~400 帧, 重读时钟比重新抽帧快一个量级)。
    """
    out_dir = Paths.FRAMES / battle_id
    if not out_dir.exists():
        return Outcome(battle_id, 0, 0, "帧目录不存在, 跳过")
    n_frames = len(list(out_dir.glob("f_*.jpg")))
    try:
        gd_ms = load_game_duration_ms(battle_id)
        clocks = _clock_reader().read_clocks(out_dir, game_duration_ms=gd_ms)
    except Exception as exc:  # noqa: BLE001
        return Outcome(battle_id, 0, 0, f"读时钟失败: {exc}")
    (out_dir / "clocks.json").write_text(
        json.dumps(clocks, ensure_ascii=False, indent=1), encoding="utf-8")
    # meta.json 里的 clocks_read 也要跟着更新, 否则它和 clocks.json 对不上
    meta_path = out_dir / "meta.json"
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    if not isinstance(meta, dict):
        meta = {}
    meta["clocks_read"] = len(clocks)
    meta.setdefault("frame_count", n_frames)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    _log(f"{battle_id}: 重读时钟 {len(clocks)} 个(共 {n_frames} 帧)")
    return Outcome(battle_id, n_frames, len(clocks), None)


def run_batch(jobs: Sequence[Tuple[str, str]], fps: str, scale: int,
              workers: int = 1, force: bool = False,
              worker=None, skip_completed: bool = True) -> BatchResult:
    """并发跑一批局。

    jobs: [(battle_id, url), ...]
    workers: 并发线程数, 1 = 串行(与改造前行为一致), 上限 MAX_WORKERS
    force: True 时忽略续跑判据, 强制重抽
    worker: 自定义单局处理函数, 签名 worker((battle_id, url)) -> Outcome;
      默认是 download_one(下载 + 抽帧 + 读时钟); 重读时钟模式用 reclocks_one。
    skip_completed: False 时不管这局是不是"已完成"都处理(重读时钟模式用)。

    续跑: 已完成的局直接跳过。失败: 只记进 failures, 其它局照跑。
    """
    todo: List[Tuple[str, str]] = []
    skipped = 0
    for battle_id, url in jobs:
        if skip_completed and not force and is_completed(battle_id):
            skipped += 1
            _log(f"[跳过] {battle_id} 已完成")
            continue
        todo.append((battle_id, url))

    if not todo:
        return BatchResult(0, skipped, 0, 0, 0, [])

    workers = max(1, min(int(workers), MAX_WORKERS))

    if worker is None:
        worker = _download_worker(fps, scale)

    outcomes: List[Outcome] = []
    with ThreadPoolExecutor(max_workers=workers,
                             thread_name_prefix="dlframes") as pool:
        futures = [pool.submit(_safe_work, worker, job) for job in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            outcome = fut.result()
            outcomes.append(outcome)
            if outcome.error:
                _log(f"[{i}/{len(todo)}] {outcome.battle_id} 失败: {outcome.error}")
            else:
                _log(f"[{i}/{len(todo)}] {outcome.battle_id} "
                     f"完成: {outcome.frames} 帧, {outcome.clocks} 个时钟")

    failures = [(o.battle_id, o.error) for o in outcomes if o.error]
    ok = [o for o in outcomes if not o.error]
    return BatchResult(
        done=len(ok),
        skipped=skipped,
        failed=len(failures),
        frames=sum(o.frames for o in outcomes),
        clocks=sum(o.clocks for o in outcomes),
        failures=failures,
    )


def load_jobs(index: Path, battle_id: str = "") -> List[Tuple[str, str]]:
    """从 matches.jsonl 读出 [(battle_id, video_url), ...]。"""
    jobs: List[Tuple[str, str]] = []
    for line in index.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        for bid, url in zip(entry.get("battle_ids") or [],
                            entry.get("video_urls") or []):
            if battle_id and bid != battle_id:
                continue
            jobs.append((bid, url))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(
        description="下载腾讯视频回放并抽帧(支持并发与断点续跑)")
    ap.add_argument("--battle-id", default="", help="只处理这一局")
    ap.add_argument("--fps", default="1/5")
    ap.add_argument("--scale", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0,
                    help="取索引里的前 N 局作为候选(已完成的会被续跑跳过)")
    ap.add_argument("--pending", type=int, default=0,
                    help="只处理前 N 局待处理的(已完成的跳过且不占名额)")
    ap.add_argument("--workers", type=int, default=1,
                    help=f"并发线程数, 默认 1(串行, 与改造前一致); 上限 {MAX_WORKERS}")
    ap.add_argument("--reclocks", action="store_true",
                    help="只重读时钟: 用已有帧重算 clocks.json, 不重下视频也不重抽帧")
    ap.add_argument("--force", action="store_true",
                    help="忽略续跑判据, 强制重抽(会重下视频)")
    args = ap.parse_args()

    ensure_dirs()
    index = Paths.RAW / "matches.jsonl"
    if not index.exists():
        print(f"缺少 {index}, 先跑 collect_kpl.py", file=sys.stderr)
        return 2

    jobs = load_jobs(index, args.battle_id)
    if args.limit:
        jobs = jobs[:args.limit]
    if args.pending and not args.reclocks:
        jobs = [j for j in jobs if not is_completed(j[0])][:args.pending]
    elif args.pending:
        print("--pending 在 --reclocks 模式下无意义(重读时钟不过滤已完成的局), 已忽略",
              file=sys.stderr)

    workers = max(1, min(args.workers, MAX_WORKERS))
    if workers != args.workers:
        print(f"--workers {args.workers} 超过上限 {MAX_WORKERS}, 已按 {workers} 执行",
              file=sys.stderr)

    if args.reclocks:
        print(f"候选 {len(jobs)} 局, 并发 {workers}, 重读时钟模式(不重下视频)")
    else:
        print(f"候选 {len(jobs)} 局, 并发 {workers}, 续跑 "
              f"{'关闭(--force)' if args.force else '开启'}")
    if args.reclocks:
        result = run_batch(jobs, args.fps, args.scale, workers=workers,
                           worker=_reclocks_worker, skip_completed=False)
    else:
        result = run_batch(jobs, args.fps, args.scale, workers=workers,
                           force=args.force)
    print(f"完成 {result.done} 局, 跳过 {result.skipped} 局, "
          f"失败 {result.failed} 局, 共 {result.frames} 帧, {result.clocks} 个时钟")
    if result.failures:
        print("失败清单:")
        for battle_id, reason in result.failures:
            print(f"  {battle_id}: {reason}")
    # 退出码保持 0(与改造前一致): 批量任务里"部分局失败"不该让整批崩掉,
    # 失败清单已经打在输出里, 由操作者/后续脚本按需解析。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
