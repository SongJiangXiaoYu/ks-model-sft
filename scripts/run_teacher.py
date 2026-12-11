"""教师标注：断点续跑，逐条落盘。

3000 条串行约 100 小时，因此必须可中断、可恢复：
每标完一条就追加写进 data/qa_raw.jsonl, 重跑时按 sample_id 跳过已完成的,
中途 Ctrl-C 不会丢掉已经跑出来的标注。

失败是常态而非例外:
- 教师调用失败/输出被截断 -> hok.teacher.TeacherError, 记下来继续跑下一条;
- 教师输出无法解析 -> label_sample 返回 None, 跳过这条(它没有落盘,
  下次重跑还会再问一次)。
两种失败都不写坏行进 qa_raw.jsonl, 因为该文件追加写、从不重写。
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import Paths, ensure_dirs
from hok.prompts import CAPABILITIES
from hok.teacher import OllamaTeacher, TeacherError, label_sample

_lock = threading.Lock()


def load_done_ids() -> set:
    """读出 qa_raw.jsonl 里已经标注完的 sample_id。

    坏行(被 Ctrl-C 打断的半行、手工改坏的行)直接跳过 —— 续跑扫描不能因为
    一行垃圾就崩掉, 也不能因此把已完成的样本当成没做过再标一遍。
    """
    done = set()
    if not Paths.QA_RAW.exists():
        return done
    for line in Paths.QA_RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(json.loads(line)["sample_id"])
        except Exception:
            continue
    return done


def iter_samples(capabilities):
    """按能力类别遍历对齐后的样本。

    对齐文件是 scripts/build_aligned.py 产出的 JSON 列表, 每条样本带
    sample_id / capability / state。
    """
    for aligned_file in sorted(Paths.ALIGNED.glob("*.json")):
        try:
            samples = json.loads(aligned_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # 坏文件(比如 build_aligned 被 Ctrl-C 打断, 写了一半)不能让整轮
            # 标注在启动阶段就死掉 —— 跳过它, 其余局照标。
            print(f"  跳过对齐文件 {aligned_file.name}: {exc}", file=sys.stderr)
            continue
        for s in samples:
            cap = s.get("capability") or "D"
            if cap in capabilities:
                yield s


def _hero_of(sample: dict) -> str:
    """A 类样本所属英雄。缺字段时退回 sample_id, 宁可不去重也不要丢样本。"""
    return (sample.get("state") or {}).get("hero_name") or sample.get("sample_id")


def dedup_a(pending: list, done: set, per_hero: int) -> list:
    """A 类按英雄限流。

    A 类是英雄资料问答: 305 局 × 10 英雄 = 3050 条, 但只有 83 个唯一英雄,
    同一英雄最多重复 119 次。同英雄的输入只差各局的战绩数字, 全量标注是纯
    烧算力(教师是本机 CPU 推理), 还会让训练集被少数英雄灌满、过拟合到
    那 83 个英雄的战绩分布上。这里限制每个英雄最多 per_hero 条。

    已完成的条数也要算进配额 —— 否则续跑时会把同一个英雄再标一遍。
    """
    used: dict = {}
    for s in iter_samples({"A"}):
        if s.get("sample_id") in done:
            h = _hero_of(s)
            used[h] = used.get(h, 0) + 1
    kept = []
    for s in pending:
        if (s.get("capability") or "D") != "A":
            kept.append(s)
            continue
        h = _hero_of(s)
        if used.get(h, 0) >= per_hero:
            continue
        used[h] = used.get(h, 0) + 1
        kept.append(s)
    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description="教师标注(断点续跑)")
    ap.add_argument("--teacher", default="ollama", choices=["ollama"],
                    help="教师模型来源(目前只有本地 ollama)")
    ap.add_argument("--workers", type=int, default=3,
                    help="并发线程数")
    ap.add_argument("--capabilities", default="D,C,B,A",
                    help="只标这些能力, 逗号分隔")
    ap.add_argument("--limit", type=int, default=0,
                    help="本轮最多标多少条(0 = 不限), 续跑时只数还没标的")
    ap.add_argument("--a-per-hero", type=int, default=0,
                    help="A 类每个英雄最多标几条(0 = 不限)。A 类 3050 条只对应"
                         " 83 个英雄, 同英雄重复最多 119 次, 全量标是纯浪费。")
    args = ap.parse_args()

    ensure_dirs()
    caps = tuple(c.strip() for c in args.capabilities.split(",")
                 if c.strip() in CAPABILITIES)
    done = load_done_ids()
    pending = [s for s in iter_samples(set(caps))
               if s.get("sample_id") not in done]
    if args.a_per_hero > 0 and "A" in caps:
        before = len(pending)
        pending = dedup_a(pending, done, args.a_per_hero)
        print(f"A 类按英雄限流 {args.a_per_hero} 条/英雄: "
              f"{before} -> {len(pending)} 条")
    if args.limit:
        pending = pending[:args.limit]
    print(f"待标注 {len(pending)} 条（已跳过 {len(done)} 条已完成）")

    teacher = OllamaTeacher()
    ok = fail = 0

    def work(sample):
        nonlocal ok, fail
        cap = sample.get("capability") or "D"
        try:
            rec = label_sample(sample, cap, teacher)
        except TeacherError as exc:
            with _lock:
                fail += 1
            print(f"  失败 {sample.get('sample_id')}: {exc}", file=sys.stderr)
            return
        if rec is None:
            # 输出解析不了: 跳过, 不写坏行。这条没落盘, 下次重跑会再问一次。
            with _lock:
                fail += 1
            print(f"  跳过 {sample.get('sample_id')}: 输出无法解析",
                  file=sys.stderr)
            return
        with _lock:
            with Paths.QA_RAW.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok += 1
            if ok % 10 == 0:
                print(f"  已完成 {ok} 条")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, pending))

    print(f"完成: 成功 {ok}, 失败 {fail} -> {Paths.QA_RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
