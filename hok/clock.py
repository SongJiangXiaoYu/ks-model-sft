r"""从 KPL 回放帧里 OCR 出对局时钟(秒)。

为什么必须用 OCR 而不是按 game_duration 等比缩放:
  KPL 回放视频包含赛前/赛后演播室、暂停、回放插播、广告, 视频时间轴与对局
  时间轴不是线性关系。等比缩放会整体偏移, 而且在回放插播处直接错位。
  帧里游戏 HUD 顶部的时钟就是真实对局时间, 直接读它最准。

实测(2026-11-17, KPL 2023 世界冠军杯回放 720P / 1280x720):
  detect 模式 6/6 帧读出时钟: 01:26 / 02:26 / 03:24 / 04:24 / 04:10 / 06:24
  其中 04:10 是演播室插播的回放片段 —— 等比映射不可能发现这种情况, OCR 能。
  视频前 240 秒是演播室(读不到时钟), 420 秒后才进正片 —— OCR 自动跳过。

实现要点:
  1. 复用 KingsInsight 的 OCREngine —— 它已针对这款游戏调优过(rec_width=160 提速、
     数字归一化、常见误识字符映射), 不重复造轮子。
  2. 必须用 mode="detect": 该区域同时含大号比分 "2:0" 和小号时钟 "03:24",
     fast 模式只返回一个文本块, 实测抓到的是比分, 时钟读不到。
  3. 读出全部块后用 CLOCK_RE 挑 MM:SS。该区域里有上下两个数字, 都会长得像 MM:SS:
     上槽(大字) = 击杀比分, 如 "9:10" —— 连续多帧不变;
     下槽(小字) = 对局时钟, 如 "13:22" —— 逐帧递增。
     所以要三个判据一起用:
     a) 宽松解析 —— OCR 常把冒号读成点(14.47) 或整个丢掉(1253), 严格 MM:SS 会漏掉;
     b) 框高最小 —— 时钟是小字(约 6px), 比分是大字(约 25px), 不依赖 OCR 返回顺序;
     c) 大框拒绝 —— 选中项框高超过区域高的 0.35 就是比分, 本帧判为「没有可读时钟」。
"""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from .config import (CLOCK_RE, KS_ROOT, MATCH_TIME_REGION,
                     OCR_SCORE_THRESHOLD)


class ClockReader:
    """复用 KingsInsight 的 OCREngine 读 KPL 回放帧里的对局时钟。"""

    def __init__(self, ks_root: Optional[Path] = None,
                 score_threshold: float = OCR_SCORE_THRESHOLD):
        self.ks_root = Path(ks_root) if ks_root else Path(KS_ROOT)
        self.score_threshold = float(score_threshold)
        # OCR 引擎**按线程各存一份**(见 _ensure_engine):
        # ONNX session 不是线程安全的, 共享会读出错乱结果甚至崩。
        self._local = threading.local()
        self._cv2 = None
        self._crop = None

    def _ensure_engine(self):
        """延迟加载: 依赖 KS 项目路径, rapidocr 首次加载约 3 秒。

        **每个线程一份引擎**: ONNX 的 session 不是线程安全的, 多个线程共用
        一个 engine 会读出错乱的结果甚至直接崩。所以引擎存在
        threading.local 里, 每个工作线程各自建一份。

        intra_threads=2 是实测最优: 默认值(-1 = 全开)在 16 核机器上会互相
        抢推理线程, 反而慢 3 倍(KS 侧 OCREngine 的注释里也写明了这点)。
        """
        engine = getattr(self._local, "engine", None)
        if engine is not None:
            return engine
        root = str(self.ks_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        try:
            import cv2
            from kingsinsight.vision.ocr import OCREngine
            from kingsinsight.vision.regions import crop_by_ratio
        except ImportError as exc:
            raise RuntimeError(
                "无法导入 KingsInsight 的 OCR 模块。请确认 KingsInsight 位于 "
                f"{self.ks_root}, 且已安装 rapidocr-onnxruntime 与 opencv-python。"
            ) from exc
        self._cv2 = cv2
        self._crop = crop_by_ratio
        engine = OCREngine(score_threshold=self.score_threshold,
                           digit_only=True, mode="detect",
                           intra_threads=2, rec_width=160)
        engine.warmup()
        self._local.engine = engine
        return engine

    def read_clock(self, frame_path: Path) -> Optional[int]:
        """读出该帧的对局秒; 读不到(非对局画面/纯演播室)返回 None。"""
        engine = self._ensure_engine()
        img = self._cv2.imread(str(frame_path))
        if img is None:
            return None
        crop = self._crop(img, MATCH_TIME_REGION)
        return self._pick_clock(engine.read(crop),
                               region_height=float(crop.shape[0]))

    @staticmethod
    def _pick_clock(blocks: Optional[List[Dict]],
                    region_height: float = 0.0) -> Optional[int]:
        """从 OCR 文本块里挑出对局时钟(秒)。

        该区域里有上下两个数字, 都会长得像 MM:SS:
          上槽(大字) = 击杀比分, 如 "9:10" —— 连续多帧不变
          下槽(小字) = 对局时钟, 如 "13:22" —— 逐帧递增
        三个判据, 缺一不可:
          1) 宽松解析(CLOCK_RE 接受冒号/点/无分隔) —— 严格 MM:SS 会漏掉
             被 OCR 读成 "14.03"/"1253" 的时钟帧;
          2) 框高最小 —— 时钟是小字, 比分是大字(实测框高 6 vs 25);
             不依赖 OCR 返回顺序(detect 模式的顺序并不总是自上而下);
          3) 大框拒绝 —— 若选中的框高超过区域高的 0.35, 说明它是比分不是
             时钟, 本帧判为「没有可读时钟」(否则会把击杀比分当成对局时间)。

        实测(2026-11-17, KIC2023 回放 720P 抽帧成 640x360, 414 帧):
          旧规则(严格正则): 160 帧, 末帧距 game_duration 13.0s, 21 帧读成击杀比分
          新规则:          169 帧, 末帧距 game_duration  5.0s, 0 帧越界
        """
        found = []
        for idx, b in enumerate(blocks or []):
            text = str(b.get("text") or "")
            m = CLOCK_RE.search(text)
            if not m:
                continue
            mm, ss = int(m.group(1)), int(m.group(2))
            # MM:SS 两段都必须落在 0..59。一场比赛最长也就半小时
            # (KingsInsight 自己的 config.json 里 match.max_minutes = 30),
            # 所以 "99:10" 只可能是 OCR 把 "09:10" 认歪了, 一律丢弃。
            if ss > 59 or mm > 59:
                continue
            found.append((mm * 60 + ss, _box_height(b), _box_bottom(b), idx))
        if not found:
            return None
        with_box = [f for f in found if f[1] < 1e8]
        if with_box:
            # 时钟是小字: 取框高最小的; 同高时取位置最靠下的(max y)
            with_box.sort(key=lambda x: (x[1], -x[2]))
            best = with_box[0]
        else:
            # 没有框信息: 退化为取最后一个(与测试名/原始语义一致)
            found.sort(key=lambda x: x[3])
            best = found[-1]
        # 大框 = 那是击杀比分(大字), 不是时钟
        if region_height > 0 and best[1] > region_height * 0.35:
            return None
        return best[0]

    # 并发读时钟的 worker 数。**固定 2, 不做成可调**:
    # 实测(2026-11-18, 同一批真实帧 60 帧, 真实 OCR 引擎, 16 核机器):
    #   串行      8.2s = 137 ms/帧
    #   并发 w=2  1.9s =  31 ms/帧  (4.38x)
    #   并发 w=3  2.7s =  46 ms/帧  (3.01x)
    #   并发 w=4  3.2s =  53 ms/帧  (2.59x)
    # worker 越多反而越慢 —— ONNX 推理线程互相抢。所以固定 2。
    CLOCK_WORKERS = 2

    def read_clocks(self, frames_dir: Path,
                    game_duration_ms: Optional[int] = None) -> Dict[str, int]:
        """批量读出 {帧名: 对局秒}。

        读不到的帧不出现在结果里(整局都是演播室时结果就是空 dict)。
        一个帧都没扫到时直接报错 —— 那说明目录给错了或抽帧格式不对
(比如全是 .png), 不能静默返回空 dict 让上层误以为"这一局没有样本"。

        键是相对 frames_dir 的路径(扁平目录时就是文件名), 这样
        不同子目录里的同名帧不会互相覆盖。

        game_duration_ms: 这一局的对局时长上界(毫秒, 与 battle JSON 的
        game_duration 同单位)。读到的时钟**超过**这个上界的帧直接丢弃。

        为什么是丢弃而不是纠正: 越界值是**误读**而不是真实对局时间
        (对局不可能超过 game_duration)。纠正它需要猜真值, 而回放插播帧
        本身就没有有效时钟, 猜不出唯一解。丢弃是零歧义的 —— 宁可少一帧,
        也不要一个错的样本进训练集。实测越界率 3/606 ≈ 0.5%。

        不传(None)/0/负数表示不做上界限制, 兼容旧行为。

        **并发读帧**: 帧用线程池并行读(CLOCK_WORKERS 个 worker)。
        用 executor.map 而不是 as_completed —— map 保序, 配合下面按帧序
        插入字典, 输出与串行逐帧读**完全一致**(键顺序也一致),
        clocks.json 每次跑出来字节相同, 可复现。
        """
        root = Path(frames_dir)
        frames = sorted(root.rglob("*.jpg"))
        if not frames:
            raise RuntimeError(
                f"{root} 下没扫到任何 .jpg 帧(抽成了 .png? 或目录给错了?)")
        limit_sec: Optional[float] = None
        if game_duration_ms and game_duration_ms > 0:
            limit_sec = game_duration_ms / 1000.0

        # 进度计数在 worker 线程里递增, 用锁保护(多线程打印会穿插)。
        done = 0
        lock = threading.Lock()

        def _read(fp: Path) -> Optional[int]:
            nonlocal done
            sec = self.read_clock(fp)
            with lock:
                done += 1
                if done % 50 == 0:
                    print(f"  已读时钟 {done}/{len(frames)}")
            return sec

        with ThreadPoolExecutor(max_workers=self.CLOCK_WORKERS,
                                thread_name_prefix="clock") as pool:
            # map 保序: 返回值与 frames 一一对应
            seconds = list(pool.map(_read, frames))

        dropped = 0
        out: Dict[str, int] = {}
        for fp, sec in zip(frames, seconds):
            if sec is None:
                continue
            if limit_sec is not None and sec > limit_sec:
                # 越界 = 误读(回放插播帧里的小字被当成了对局时钟), 直接丢
                dropped += 1
                continue
            out[fp.relative_to(root).as_posix()] = sec
        if dropped:
            print(f"  丢弃越界时钟 {dropped} 个(> {limit_sec:.0f}s)")
        return out


def _box_bottom(block: Dict) -> float:
    """取 OCR 框的下边缘 y; 没有框信息时返回大数。"""
    box = block.get("box")
    if box is None:
        return 1e9
    try:
        pts = [tuple(map(float, p)) for p in box]
        return max(p[1] for p in pts)
    except (TypeError, IndexError, ValueError):
        return 1e9


def _box_height(block: Dict) -> float:
    """取 OCR 框的高度; 没有框信息时返回大数(排到最后)。

    注意: KS 的 detect 模式返回的 box 是 **numpy 数组**, 不能用 "if not box"
    判空 —— numpy 数组的真值是歧义的, 会抛
    "ValueError: The truth value of an array with more than one element is ambiguous"。
    必须用 "is None" 判断, 并把取点放进 try 里。
    """
    box = block.get("box")
    if box is None:
        return 1e9
    try:
        pts = [tuple(map(float, p)) for p in box]
        ys = [p[1] for p in pts]
        return max(ys) - min(ys)
    except (TypeError, IndexError, ValueError):
        # 只兜格式问题, 不吞掉真正的异常 —— 原来 except Exception 会把
        # 任何失败都伪装成 1e9, 让"取框高最小"悄悄退化成"取时间最大"。
        return 1e9
