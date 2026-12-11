"""从教师标注产出 LLaMA-Factory 数据集。

    data/qa_raw.jsonl -> 本脚本 -> data/dataset/{train.json, eval.json, dataset_info.json}

三道闸门, 顺序不能换:

1. 形状校验 —— D/B/C 的 target 是 JSON, 必须符合各自的 schema;
2. 接地检查 —— **按能力分流**, 两类能力用不同的指标:
   - A 类(英雄资料问答)是资料的改写, 用 n-gram 接地率, 门槛 GROUNDING_MIN_A;
   - B/C/D 是教师**合成**的散文/JSON, 与 state(JSON 序列化数据)几乎没有公共
     3-gram(实测真实样本 B=0.020 C=0.067 D=0.000~0.013), 用 n-gram 接地率
     当闸门会把 100% 的 B/C/D 样本筛光 —— 这三类改用**事实一致性检查**
     (数字可溯源 + 英雄接地, 见 hok.dataset.check_facts);
3. 能力配比 + 按 battle_id 整局隔离划分 —— 同一局的所有样本整进同一个集合,
   否则相邻帧近似重复, 等于拿自己的评测集训练。

每一步都打印分能力条数: 出问题时这一步就把数量说清楚, 不用再回头查。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import (FACT_CHECK_CAPABILITIES, GROUNDING_MIN_A,
                        GROUNDING_MIN_DEFAULT, Paths, ensure_dirs)
from hok.dataset import (answer_text, balance_by_capability,
                         check_b_sample, check_c_sample, check_d_sample,
                         check_facts, grounding_ratio, split_by_battle,
                         to_conversations)

# 退出码
EXIT_NO_INPUT = 2      # 没有标注数据
EXIT_EMPTY_DATASET = 3  # 构建出来的数据集是空的


def load_records():
    """读教师标注。坏行跳过, 不能让整批构建崩在一行脏数据上。"""
    records = []
    if not Paths.QA_RAW.exists():
        return records
    for line in Paths.QA_RAW.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except Exception:
            continue
    return records


def capability_counts(records):
    """分能力条数 —— 质检后/配比后/划分后各打一次。"""
    counts = {}
    for r in records:
        cap = r.get("capability", "?")
        counts[cap] = counts.get(cap, 0) + 1
    return counts


def format_counts(counts):
    if not counts:
        return "空"
    return " ".join(f"{cap}={n}" for cap, n in sorted(counts.items()))


def validate(record, min_grounding: float | None = None) -> bool:
    """一条记录能不能进训练集。

    闸门**按能力分流**:
    - A 类(英雄资料问答)是资料的改写, 用 n-gram 接地率, 门槛 GROUNDING_MIN_A;
    - B/C/D 是教师合成的散文/JSON, 用**事实一致性检查**(数字可溯源 + 英雄
      接地)。这三类用 n-gram 接地率卡会把 100% 的样本筛光(实测真实样本
      B=0.020 C=0.067 D=0.000~0.013, 两边几乎没有公共 3-gram)。

    min_grounding 是**覆盖项**: 给了就用它, 语义收窄成**只影响 A 类**
    (以及未知能力类别的兜底门槛) —— B/C/D 走的是另一套闸门, 不受影响。
    """
    cap = record.get("capability")
    target = record.get("target")
    if not isinstance(target, (dict, str)):
        return False
    payload = record.get("input") or {}
    if not isinstance(payload, dict):
        return False
    state = payload.get("state") or {}
    if cap == "D":
        ok, _ = check_d_sample(target, state)
        if not ok:
            return False
    elif cap == "C":
        ok, _ = check_c_sample(target)
        if not ok:
            return False
    elif cap == "B":
        ok, _ = check_b_sample(target)
        if not ok:
            return False
    # 答案文本必须按能力类别取: D/B/C 的 target 是 JSON(没有 "answer" 键),
    # 一律取 target["answer"] 会把它们全部丢掉。answer_text 统一处理。
    answer = answer_text(record)
    if not answer:
        return False
    # B/C/D: 事实一致性检查(数字可溯源 + 英雄接地)。
    if cap in FACT_CHECK_CAPABILITIES:
        ok, _ = check_facts(answer, state)
        return ok
    # A 类(以及未知能力类别的兜底): n-gram 接地率。
    threshold = GROUNDING_MIN_A if cap == "A" else GROUNDING_MIN_DEFAULT
    if min_grounding is not None:
        threshold = min_grounding
    source = json.dumps(payload, ensure_ascii=False)
    return grounding_ratio(answer, source) >= threshold


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-grounding", type=float, default=None,
                    help="覆盖 A 类的 n-gram 接地率门槛(只影响 A 类; "
                         "B/C/D 走事实一致性检查)")
    ap.add_argument("--exclude", default="",
                    help="排除的能力类别, 逗号分隔。D 类目前没有任何时刻的"
                         "历史状态(原始 battle JSON 只给整局终局统计), "
                         "同一局所有帧的 state 完全相同、且 prompt 里没有时间"
                         "信息 -> 输入一样而标签不同, 进训练集等于注入噪声。"
                         "实测单局 169 帧只对应 1 种 prompt。"
                         "扩标前请用 --exclude D 把它们挡在训练集之外。")
    args = ap.parse_args()

    ensure_dirs()
    records = load_records()
    if not records:
        print(f"没有标注数据: {Paths.QA_RAW}", file=sys.stderr)
        return EXIT_NO_INPUT

    excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
    if excluded:
        before = len(records)
        records = [r for r in records if r.get("capability") not in excluded]
        print(f"排除 {sorted(excluded)}: 丢弃 {before - len(records)} 条, "
              f"剩 {len(records)} 条")

    valid = [r for r in records if validate(r, args.min_grounding)]
    dropped = len(records) - len(valid)
    print(f"质检: {len(valid)} 通过 / {dropped} 丢弃  "
          f"[{format_counts(capability_counts(valid))}]")

    # 用 --exclude 排除某类后, 原 shares 里被排除类占的份额(这里 D 类 0.5)
    # 会变成谁都不许用的空缺: A/B/C 三类只能分到总量的一半, 实测 509 条被
    # 砍到 253 条。按剩余实际存在的类别重新归一化, 配额总和回到 1.0。
    from hok.dataset import CAPABILITY_SHARES
    present = {r.get("capability") for r in valid}
    base_w = {c: w for c, w in CAPABILITY_SHARES.items() if c in present}
    weight_sum = sum(base_w.values())
    shares = ({c: w / weight_sum for c, w in base_w.items()}
              if weight_sum > 0 else None)
    balanced = balance_by_capability(valid, shares)
    print(f"配比后: {len(balanced)} 条  "
          f"[{format_counts(capability_counts(balanced))}]")
    if valid and not balanced:
        # hok.dataset.balance_by_capability 用 int(total * share) 算每类配额,
        # 样本总数太小时会截断成 0, 于是整批被砍光。这种情况必须喊出来,
        # 不能默默产出一个空数据集让人拿去训练。
        print(f"错误: 能力配比把数据集清空了 —— 质检后还剩 {len(valid)} 条, "
              f"配比后 0 条。", file=sys.stderr)
        print(f"      样本量太小, 每类配额 int(total * share) 被截断成 0; "
              f"先补标注, 或跳过配比。", file=sys.stderr)
        print(f"      未写出 {Paths.TRAIN_JSON} / {Paths.EVAL_JSON}",
              file=sys.stderr)
        return EXIT_EMPTY_DATASET

    train, ev = split_by_battle(balanced)
    print(f"划分: train {len(train)} / eval {len(ev)} (按 battle_id 隔离)")
    print(f"  train [{format_counts(capability_counts(train))}]  "
          f"eval [{format_counts(capability_counts(ev))}]")

    Paths.TRAIN_JSON.write_text(
        json.dumps(to_conversations(train), ensure_ascii=False, indent=1),
        encoding="utf-8")
    Paths.EVAL_JSON.write_text(
        json.dumps(to_conversations(ev), ensure_ascii=False, indent=1),
        encoding="utf-8")

    # LLaMA-Factory 只给 columns 时会按源码里的默认标签(messages="messages",
    # 以及 alpaca 风格的 instruction/input/output)去找字段, 于是把
    # conversations 里的 human/gpt 全部当成空 -> "Cannot find valid samples",
    # 24 条样本一条都加载不进去。必须显式声明 sharegpt 格式与 role/content
    # 映射标签, 否则训练会在加载阶段无声失败。
    _SHAREGPT = {
        "formatting": "sharegpt",
        "columns": {"messages": "conversations"},
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
        },
    }
    info = {
        "hok_qa": {"file_name": "train.json", **_SHAREGPT},
        "hok_qa_eval": {"file_name": "eval.json", **_SHAREGPT},
    }
    Paths.DATASET_INFO.write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")

    if len(train) < 1000:
        print(f"警告: 训练样本仅 {len(train)} 条, 低于 1000 条建议下限, "
              f"样本过少会过拟合", file=sys.stderr)
    print(f"完成 -> {Paths.DATASET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
