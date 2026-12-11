"""把数字溯源闸门拦下的**真实**标注重标一遍, 通过的替换回 qa_raw.jsonl。

为什么需要: 教师偶尔会自己算一个数(实测把 71051-66412 算成 5039, 真值 4639),
闸门拦下它是对的 —— 但被拦的那条标注本身已经写进 qa_raw.jsonl 了。若不管它,
构建数据集时会把它整条丢掉(白白少一条), 而重标一条只要十几秒。

用法:
    python scripts/relabel_fix.py                # 只处理 B/C/D
    python scripts/relabel_fix.py --ids x__B --tries 3

策略:
- 只重标, 不改教师、不改提示词;
- 每条最多试 --tries 次, 取第一条通过闸门的输出;
- 全部失败时**保留原行**并把违规原因打进报告, 由人决定(不静默丢弃);
- 整个文件原子重写(先写 .tmp 再 replace), 避免断电写坏 283 条标注。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import Paths, ensure_dirs
from hok.dataset import answer_text, default_hero_lexicon, fact_violations
from hok.teacher import OllamaTeacher, TeacherError, label_sample


def load_records():
    records = []
    if not Paths.QA_RAW.exists():
        return records
    for line in Paths.QA_RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def iter_samples():
    for path in sorted(Paths.ALIGNED.glob("*.json")):
        try:
            for sample in json.loads(path.read_text(encoding="utf-8")):
                yield sample
        except (OSError, ValueError):
            continue


def main() -> int:
    ap = argparse.ArgumentParser(description="重标被闸门拦下的标注")
    ap.add_argument("--ids", default="", help="只处理这些 sample_id, 逗号分隔(空 = 全部违规行)")
    ap.add_argument("--tries", type=int, default=3, help="每条最多重标几次")
    ap.add_argument("--capabilities", default="B,C,D", help="处理哪些能力的违规行")
    args = ap.parse_args()

    ensure_dirs()
    lexicon = default_hero_lexicon()
    records = load_records()
    wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
    caps = {c.strip() for c in args.capabilities.split(",") if c.strip()}

    broken = []
    for record in records:
        if record.get("capability") not in caps:
            continue
        sid = record.get("sample_id")
        if wanted and sid not in wanted:
            continue
        state = (record.get("input") or {}).get("state") or {}
        violations = fact_violations(answer_text(record), state, lexicon)
        if violations:
            broken.append((sid, violations))

    if not broken:
        print("没有被闸门拦下的标注, 无需重标")
        return 0
    print(f"待重标 {len(broken)} 条")
    for sid, why in broken:
        print(f"  {sid}: {'; '.join(why)}")

    samples = {s.get("sample_id"): s for s in iter_samples()}
    teacher = OllamaTeacher()
    fixed = {}
    for sid, why in broken:
        sample = samples.get(sid)
        if sample is None:
            print(f"  跳过 {sid}: 对齐文件里找不到该样本")
            continue
        cap = sample.get("capability") or "B"
        got = None
        for attempt in range(1, args.tries + 1):
            try:
                rec = label_sample(sample, cap, teacher)
            except TeacherError as exc:
                print(f"  {sid} 第{attempt}次调用失败: {exc}")
                continue
            if rec is None:
                print(f"  {sid} 第{attempt}次输出无法解析")
                continue
            violations2 = fact_violations(answer_text(rec), sample.get("state") or {},
                                          lexicon)
            print(f"  {sid} 第{attempt}次 通过={not violations2}"
                  + ("" if not violations2 else f" 原因={'; '.join(violations2)}"))
            if not violations2:
                got = rec
                break
        if got is not None:
            fixed[sid] = got

    if not fixed:
        print("没有一条通过重标, 原文件保持不变")
        return 1

    n_fixed = len(fixed)
    out = []
    for record in records:
        out.append(fixed.pop(record.get("sample_id"), record))
    tmp = Paths.QA_RAW.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                   encoding="utf-8")
    tmp.replace(Paths.QA_RAW)
    print(f"已替换 {n_fixed} 条 -> {Paths.QA_RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
