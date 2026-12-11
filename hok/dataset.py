"""数据集构建：接地质检、能力配比、battle_id 级隔离划分、LLaMA-Factory 格式输出。

这里是教师原始输出与训练集之间的闸门：教师会编造源数据里没有的事实，所以
答案必须先过事实检查，再按 D/C/B 各自的 JSON 形状校验，然后按目标份额做
能力配比，最后按 battle_id 整局隔离划分 —— 同一局的所有帧必须整进同一个
集合，否则相邻帧近似重复，等于拿自己的评测集训练，分数没有意义。

⚠️ 两类能力用**不同的**接地闸门（见 scripts/build_dataset.py 的 validate）:
- A 类（英雄资料问答）是资料**改写**，用字符 3-gram 接地率卡（门槛
  config.GROUNDING_MIN_A）；
- B/C/D 是教师**合成**的散文/JSON，与 state（JSON 序列化数据）几乎没有公共
  3-gram —— 实测真实样本 B=0.020 C=0.067 D=0.000~0.013，用 n-gram 接地率
  当闸门会把 100% 的 B/C/D 样本筛光。这三类改用**事实一致性检查**
  （check_facts）：数字必须能从 state 推导出来，英雄必须在本局英雄表里。
"""
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from .config import (CAPABILITY_SHARES, Paths, SPLIT_RATIO, VALID_ACTIONS,
                     VALID_PRIORITIES)
from .prompts import build_user_prompt

_SEED = 20261117


def _ngrams(text: str, n: int = 3) -> set:
    if not text:
        return set()
    compact = "".join(ch for ch in text if not ch.isspace())
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i:i + n] for i in range(len(compact) - n + 1)}


def grounding_ratio(answer: str, source: str) -> float:
    """答案与原文的字符 3-gram 重合率(拷贝保真度)。

    它衡量的是"抄了多少", 不是语义层面的接地 —— 一个正确改写也可能只有
    0.3x, 而完全捏造的答案因为没有任何共同片段会得 0.0。
    A 类的门槛见 config.GROUNDING_MIN_A, 别在这里写死数字。
    B/C/D 不用这个指标 —— 见本模块底部的 check_facts。
    """
    a = _ngrams(answer)
    if not a:
        return 0.0
    s = _ngrams(source)
    if not s:
        return 0.0
    return len(a & s) / len(a)


def check_d_sample(target: Dict[str, Any],
                   state: Dict[str, Any]) -> Tuple[bool, str]:
    """校验 D 类（战术指令）样本。

    state 是接口约定的一部分（调用方按 KS advisor 的契约传进来），当前
    校验只依赖 target 本身，state 留作后续做状态一致性检查的入口。
    """
    actions = target.get("actions")
    if not isinstance(actions, list) or not actions:
        return False, "actions 必须是非空数组"
    for item in actions:
        if not isinstance(item, dict):
            return False, "actions 元素必须是对象"
        action = item.get("action")
        if action not in VALID_ACTIONS:
            return False, f"非法 action: {action!r}"
        priority = item.get("priority")
        if priority not in VALID_PRIORITIES:
            return False, f"非法 priority: {priority!r}"
        if not item.get("reason"):
            return False, "缺少 reason"
    return True, ""


def check_c_sample(target: Dict[str, Any]) -> Tuple[bool, str]:
    """校验 C 类（BP 选人禁用）样本。"""
    if not isinstance(target.get("picks"), list):
        return False, "缺少 picks"
    if not isinstance(target.get("bans"), list):
        return False, "缺少 bans"
    for group in ("picks", "bans"):
        for item in target[group]:
            if not isinstance(item, dict) or not item.get("hero"):
                return False, f"{group} 元素缺少 hero"
    return True, ""


def check_b_sample(target: Dict[str, Any]) -> Tuple[bool, str]:
    """校验 B 类（整局复盘）样本。"""
    for key in ("highlights", "mistakes", "turning_points", "suggestions"):
        if not isinstance(target.get(key), list):
            return False, f"缺少 {key}"
    return True, ""


def _battle_id_of(record: Dict[str, Any]) -> Optional[str]:
    """取一条记录所属的 battle_id。

    教师标注落盘的字段是 sample_id/capability/input/target/raw（见
    hok.teacher.label_sample），顶层并没有 battle_id，整条对齐样本被塞在
    input 里，battle_id 就在 input 里面。只认顶层的话整批记录会找不到任何
    局，全部进 train，eval 永远是空的 —— 整局隔离就等于没做。
    """
    battle_id = record.get("battle_id")
    if battle_id:
        return str(battle_id)
    payload = record.get("input")
    if isinstance(payload, dict):
        battle_id = payload.get("battle_id")
        if battle_id:
            return str(battle_id)
    return None


def split_by_battle(records: List[Dict[str, Any]],
                    ratio: float = SPLIT_RATIO) -> Tuple[List[Dict], List[Dict]]:
    """按 battle_id 划分，保证同一局的所有样本不跨集合。

    固定随机种子：划分必须可复现，否则每跑一次数据集都不一样，实验之间
   没法比。

    认不出 battle_id 的记录一律进 train，不进 eval：无法证明它和 train
    里的局不是同一局，放进 eval 就有污染评测集的风险。
    """
    battle_ids = [_battle_id_of(r) for r in records]
    battles = sorted({b for b in battle_ids if b})
    if not battles:
        return list(records), []
    rng = random.Random(_SEED)
    rng.shuffle(battles)
    cut = max(1, int(len(battles) * ratio)) if len(battles) > 1 else len(battles)
    train_ids = set(battles[:cut])
    train = [r for r, b in zip(records, battle_ids)
             if not b or b in train_ids]
    ev = [r for r, b in zip(records, battle_ids)
          if b and b not in train_ids]
    return train, ev


def balance_by_capability(records: List[Dict[str, Any]],
                         shares: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
    """按能力类别的目标占比限额, 稀有类别原样保留。

    为什么不是"用最少的类去卡所有类": 真实产出里 D 类样本最多
    (每帧一条, 一局几百条), B/C 每局各 1 条。若用 smallest*4 去卡,
    D 类会被砍到只剩几条 —— 实测会丢掉 91% 的记录, 而且评测集里
    每类只剩个位数, 算不出分能力的指标。

    正确做法: 每类最多占全量的 shares[cap] 份额, 超出的才抽样;
    样本本来就少的类保持原样。
    """
    shares = shares or CAPABILITY_SHARES
    buckets: Dict[str, List[Dict]] = {}
    for r in records:
        buckets.setdefault(r.get("capability", "?"), []).append(r)
    if not buckets:
        return []
    total = len(records)
    out: List[Dict[str, Any]] = []
    rng = random.Random(_SEED)
    for cap_name, items in buckets.items():
        share = shares.get(cap_name, 0.05)
        # max(1, ...) 很重要: int(total*share) 在 total<=4 时会截成 0,
        # 整批数据被清空(实测 1->0, 2->0, 4->0)。
        target = max(1, int(total * share))
        if target < len(items):
            rng.shuffle(items)
            items = items[:target]
        out.extend(items)
    return out


def _string_values(obj: Any) -> List[str]:
    """收集 JSON 结构里所有字符串值(键名和标点不算内容)。"""
    out: List[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_string_values(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_string_values(v))
    return out


def answer_text(record: Dict[str, Any]) -> str:
    """取一条记录的"答案文本", 供接地率检查用。

    A 类的教师输出是散文, 存在 target["answer"] 里; B/C/D 的 target 是 JSON。

    ⚠️ B/C/D **必须只取 JSON 里的字符串值**再拼起来, 不能直接拿 JSON 原文
    去比: 那样答案里一半的 3-gram 会是 ASCII 的 JSON 骨架(action/reason/引号/
    逗号), 永远不可能和中文原文重合, 接地率被系统性压低 —— 实测真实 D 样本
    只有 0.14~0.17, 阈值 0.5 会把 D 类样本 100% 筛光。
    """
    target = record.get("target")
    if isinstance(target, str):
        return target
    if isinstance(target, dict):
        if record.get("capability") == "A" and isinstance(target.get("answer"), str):
            return target["answer"]
        # 用分号而不是空格拼各字段: 空格不是分句符, 拼起来会让前一条的
        # "我方/某英雄"污染后一条的口径判定 —— 实测 "…并斩获MVP 我方整体经济
        # 领先约4600" 里, KDA 8.5 因为同句出现了"我方"被判成队伍口径,
        # 队伍 KDA 只有 6.8/1.6, 真实值被误杀。分号是分句符, 判定互不干扰。
        return "；".join(_string_values(target))
    return ""


def to_conversations(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """转成 LLaMA-Factory conversations 格式。

    A 类的 assistant 轮必须是**纯散文** —— PROMPT_A 要求直接给中文答案, 而
    教师的 A 类产出是 {"answer": "..."}。若序列化成 JSON, 模型会被训成
    "回答要带 JSON 外壳", 推理时给出 {"answer": ...} 而不是答案本身。
    """
    out = []
    for r in records:
        capability = r.get("capability")
        payload = r.get("input") or {}
        try:
            user = build_user_prompt(capability, payload)
        except ValueError:
            # capability 缺失/非法的记录直接跳过, 不要让整批构建中止
            continue
        target = r.get("target")
        if (capability == "A" and isinstance(target, dict)
                and isinstance(target.get("answer"), str)):
            gpt = target["answer"]
        elif isinstance(target, str):
            gpt = target
        else:
            gpt = json.dumps(target, ensure_ascii=False)
        out.append({
            "conversations": [
                {"from": "human", "value": user},
                {"from": "gpt", "value": gpt},
            ],
            "sample_id": r.get("sample_id"),
            "battle_id": _battle_id_of(r),
            "capability": capability,
        })
    return out

# ------------------------------------------------------------------ 事实一致性检查
#
# B/C/D 三类的闸门。两条规则:
#   1. 数字可溯源 —— 作为"数据陈述"出现的数字必须能从 state 推导出来;
#   2. 英雄接地 —— 答案提到的英雄必须在本局英雄表里。
#
# 修正轮 5 的三条关键改动(依据: 独立评审判定 Changes Requested, C1/C2/C3 全部
# 是在**真实 state 矩阵**上复现的, 不是在测试里的手写副本上):
#   C1 「万」路径容差从 2% 收紧到 0.5%(保底 1000), 且原始伤害累计值只与
#      "总伤害/输出"语义比对, 不与"承伤"混用;
#   C2 数据断言判定不再语序敏感 —— 计数语境分支改为**整个分句内**找数据语境词
#      ("我方已推掉17座防御塔"里"防御塔"在计数单位之后, 以前整条断言被跳过,
#      24 个真实 state 上 24/24 放行);
#   C3 推导集合按**量纲**分桶(计数/金额/百分比/KDA/伤害), 比对只在同量纲内
#      进行; 归因用分句级关键词, 归因失败时保守放行。
#
# 为什么归因之后不是等值匹配: 中文里一个分句常混着多个指标("参团率与输出效率
# 偏低 ES整体经济落后约5k"), 归因必然会出错。所以归因后的判定是**该量纲的
# 合理取值范围**(边界检查) + **同量纲近邻匹配** —— 归因错了通常仍然容得下
# 真实值, 同时拦得住离谱值。这是"量纲分桶"与"按语义类别限定数值域"的
# 关键区别(后者实测会误杀 8 条真实样本)。

# ---- 量纲(维度) ----
_DIM_COUNT = "count"       # 计数: 击杀/人头/助攻/死亡/推塔/各类龙
_DIM_MONEY = "money"       # 金额: 经济/金币
_DIM_PERCENT = "percent"   # 百分比与比率: 参团率/输出占比/评分/两营比值
_DIM_KDA = "kda"           # KDA
_DIM_DAMAGE = "damage"     # 伤害: 总伤害/承伤/血量

# state 里**对局数值字段**白名单。
#
# 改成白名单而不是黑名单(独立评审 I2): hero_id / position / is_ban_or_pick /
# is_mvp / camp / game_duration 都是**标识符**而不是对局数值, 混进推导集合
# 会让编造值命中英雄 ID —— C 类样本的 state 只有 bp_list, 于是"我方经济领先
# 500金币"命中 hero_id 508, 编造防线被打穿。
_VALUE_FIELDS = frozenset({
    # 计数
    "kill_num", "assist_num", "death_num", "push_tower_num",
    "kill_big_dragon_num", "kill_dark_tyrant_num", "kill_tyrant_num",
    "kill_prophet_dragon_num", "kill_shadow_dragon_num",
    "kill_storm_dragon_king_num",
    # 金额
    "gold",
    # 百分比
    "participation_rate", "hurt_total_rate", "be_hurt_total_rate",
    "hurt_to_hero_total_rate", "be_hurt_by_hero_total_rate", "mvp_score",
    # KDA
    "kda",
    # 伤害(只对「万」写法开放, 见 _damage_bucket)
    "hurt_total", "be_hurt_total", "hurt_to_hero_total", "be_hurt_by_hero_total",
})

# 计数子组: 归因到**具体字段**, 免得"人头数"去跟"助攻数"比。
_COUNT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "kill": ("kill_num",),
    "assist": ("assist_num",),
    "death": ("death_num",),
    "tower": ("push_tower_num",),
    "dragon": ("kill_big_dragon_num", "kill_dark_tyrant_num", "kill_tyrant_num",
               "kill_prophet_dragon_num", "kill_shadow_dragon_num",
               "kill_storm_dragon_king_num"),
}

_PERCENT_FIELDS = ("participation_rate", "hurt_total_rate", "be_hurt_total_rate",
                    "hurt_to_hero_total_rate", "be_hurt_by_hero_total_rate",
                    "mvp_score")
_MONEY_FIELDS = ("gold",)
_KDA_FIELDS = ("kda",)
_DAMAGE_DEALT_FIELDS = ("hurt_total", "hurt_to_hero_total")
_DAMAGE_TAKEN_FIELDS = ("be_hurt_total", "be_hurt_by_hero_total")

# "数据陈述"语境词: 数字出现在这些词附近时, 它是在陈述一个数据, 必须能溯源。
_DATA_CONTEXT_WORDS = (
    "击杀", "人头", "助攻", "死亡", "阵亡", "经济", "金币", "推塔", "防御塔",
    "伤害", "输出", "承伤", "参团", "KDA", "等级", "血量", "暴君",
    "主宰", "比分", "塔",
)
# 计数语境词: 数字带这些单位只是"个数"(35秒/4座/27个), 不是数据陈述。
_COUNT_CONTEXT_WORDS = ("分钟", "秒", "条", "个", "名", "人", "路", "波", "座", "次")
# 语境词的搜索窗口: 数字前后各多少字。
_CONTEXT_WINDOW = 14
# 分句符: 用来切出"数字所在的那半句"。跨分句的语境词不算数 ——
# "暴君剩余9200血量,龙坑刷新倒计时35秒" 里的 35 不能因为上一句有"血量"
# 就被当成数据陈述(秒是计数语境)。
_CLAUSE_BREAKS = "，。；、！？!?;\n\r\t"
# 时间单位: 数字后面紧跟这些单位时是"时长", 不是数据断言(见 _is_data_assertion)。
_TIME_UNITS = ("分钟", "小时", "秒")

# 数字 token: 整数与小数。
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
# 溯源容差的**保底值**: 精确值仍然要严(小数不能因为量级小就放宽)。
_TRACE_TOLERANCE = 0.5

# 混合容差的分界: 推导值不超过这个量级算"小数值"(击杀数、KDA、参团率),
# 用精确容差; 超过就是"大数值"(经济等), 用相对容差。
_EXACT_TOLERANCE_LIMIT = 100
# 大数值的相对容差(2%)。
_RELATIVE_TOLERANCE = 0.02

# 「万」是**倍率**不是计数单位: 数字紧跟「万」时按 ×10000 换算后照常校验。
#
# 与「条/个/名/人/路/分钟」不同 —— 那些是计数语境(直接跳过, 不是数据陈述),
# 「万」必须换算后校验: 教师写"总伤害达16.7万"= 167000, 不换算就永远查无此值。
_WAN_UNIT = "万"
_WAN_MULTIPLIER = 10000
# 「k」是英文千(k): "经济落后约5k" = 5000。
_K_UNIT = "k"
_K_MULTIPLIER = 1000

# 「万」/「k」写法的容差: ±0.5%, 保底 1000。
#
# 为什么收紧到 0.5%(修正轮 5 的 C1): 修正轮 4 用的是通用 2% 容差, 于是
# "总伤害达99.9万"(999000)命中 hurt_total 979769(差 19231 <= 2% 容差 19595)
# 被放行 —— 24 个真实 state 里 14 个放行。收紧后差 19231 > 容差 4995, 拦下;
# 而真实写法"总伤害达16.7万"(167000 vs 167810, 差 810)仍在保底容差 1000 内。
_SCALED_RELATIVE_TOLERANCE = 0.005
_SCALED_MIN_TOLERANCE = 1000.0

# 近似限定词: 数字本身带着"大概"的意思时, 容差按它自身的精度放宽。
# "近5000"允许 ±500, "约1万"允许 ±5000。
_APPROX_WORDS = ("近", "约", "接近", "将近", "大概", "左右", "上下")
# 近似限定词的搜索窗口(数字往前看多少字)。
_APPROX_WINDOW = 8

# 归因规则: 分句里出现哪些词, 就把该分句里的数字归到哪些量纲。
#
# 一个分句里可以同时出现多个指标("参团率与输出效率偏低 ES整体经济落后约5k"),
# 此时**任意一个量纲能溯源就算通过** —— 归因必然会有误差, 判定必须容忍它。
# 归因失败(分句里没有任何量纲词)时保守放行, 不拿它去跟所有量纲的候选值比。
_ATTR_RULES: Tuple[Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]], ...] = (
    (("KDA",), ((_DIM_KDA, "kda"),)),
    (("参团", "参与度", "占比", "百分比", "评分", "高分", "得分", "%"),
     ((_DIM_PERCENT, "percent"),)),
    (("经济", "金币", "金钱"), ((_DIM_MONEY, "money_team"),
                              (_DIM_MONEY, "money_player"),
                              (_DIM_MONEY, "money_diff"))),
    (("人头比", "人头", "击杀", "斩获", "比分"), ((_DIM_COUNT, "kill"),)),
    (("助攻",), ((_DIM_COUNT, "assist"),)),
    (("死亡", "阵亡"), ((_DIM_COUNT, "death"),)),
    (("防御塔", "推塔", "塔数"), ((_DIM_COUNT, "tower"),)),
    (("暴君", "主宰", "暗影龙", "暗影先锋", "风暴龙王", "大龙", "小龙", "控龙"),
     ((_DIM_COUNT, "dragon"),)),
    (("承伤",), ((_DIM_DAMAGE, "damage_taken"),)),
    (("总伤害", "伤害", "输出", "血量"), ((_DIM_DAMAGE, "damage_dealt"),)),
)

# 单字英雄(曜/澜/铠/镜)的"成词字"黑名单。
#
# 为什么需要(独立评审 I1): 子串匹配会让"守护者之铠"命中英雄"铠"、"镜头"命中
# 英雄"镜"、"曜龙烛兆"命中英雄"曜" —— 装备名/皮肤名里含英雄名是必然的, 而
# 英雄接地规则会把这类**合法**输出整条判成编造。真实教师输出里已经出现过
# "守护者之铠"(A 类样本的装备清单)。
#
# 规则: 单字英雄的**相邻汉字**不能是成词字。默认放行、只拦确定的复合词 ——
# 反过来用"安全字符白名单"会把"敌方澜在草丛埋伏"这种正常句子也判掉
# (实测: 白名单方案下"方"不在表里, 英雄"澜"根本命中不了)。
#
# 黑名单来源: 全量对局数据里的装备名/皮肤名/技能名(实测 362 个)与英雄名
# 做子串匹配, 取紧邻英雄名的那个字 —— 守护者之铠(之)、曜龙烛兆(龙)、
# 铸镜(铸); 再补几个通用词: 镜头(头)、铠甲(甲)、镜子(子)、眼镜(眼)。
#
# 漏判(本该命中却没命中)的代价只是少拦一条编造; 误判(把装备名当英雄)的
# 代价是**误杀合法输出** —— 所以宁可漏判。
_HERO_COMPOUND_CHARS = frozenset("之头龙铸甲子眼")

# 队伍口径词: 句子里出现这些词, 说明这个数字说的是**队伍**而不是某个玩家。
_TEAM_WORDS = ("我方", "全队", "团队", "整体", "全员", "我军", "咱们")

# state 里可能出现的装备名/技能名键(用于英雄名的豁免集合)。
_EQUIP_KEYS = ("BriefEquipList", "equip_list", "BriefHeroSkillList", "skills",
               "SummonerAbilityInfo", "summoner_ability")

# 全局英雄名词表缓存: 对局目录有几百个文件, 每条样本重读一遍太慢。
_LEXICON_CACHE: Dict[str, Set[str]] = {}


class _Claim(NamedTuple):
    """一条被判定的数字断言。"""
    value: float          # 换算成真值之后的大小(万/k 已乘过倍率)
    approximate: bool     # 是不是"大概"的说法(近似限定词或倍率写法)
    scaled: bool          # 是不是「万」/「k」倍率写法
    window: float         # 近似写法自身的精度窗口
    suffix: str           # 文案里的单位(万/k/空)
    unit_precision: float = 0.0  # 倍率写法的最小精度单位("113万"=10000)


def _is_number(value: Any) -> bool:
    """是不是一个数(布尔不算数)。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _collect_numbers(obj: Any, out: Optional[List[float]] = None) -> List[float]:
    """收集 state 里**对局数值字段**的全部数值(布尔不算数)。

    白名单而不是黑名单(独立评审 I2): 见 _VALUE_FIELDS 的说明。
    """
    if out is None:
        out = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in _VALUE_FIELDS:
                if _is_number(value):
                    out.append(float(value))
            else:
                _collect_numbers(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _collect_numbers(value, out)
    return out


def _field_values(state: Dict[str, Any], fields: Tuple[str, ...],
                   players_only: bool = False) -> List[float]:
    """state 的 camp1/camp2/players 里指定字段的全部数值。

    players_only=True 时只取玩家身上的值 —— 玩家的"经济"与队伍的总经济
    是**不同的量**, 混在一个桶里会让编造值在玩家总经济上找到近邻。
    """
    wanted = set(fields)
    out: List[float] = []
    if not players_only:
        for holder in (state.get("camp1") or {}, state.get("camp2") or {}):
            if not isinstance(holder, dict):
                continue
            for key, value in holder.items():
                if key in wanted and _is_number(value):
                    out.append(float(value))
    for player in state.get("players") or []:
        if not isinstance(player, dict):
            continue
        for key, value in player.items():
            if key in wanted and _is_number(value):
                out.append(float(value))
    return out


def _camp_pair(state: Dict[str, Any], field: str) -> Optional[Tuple[float, float]]:
    """取两阵营同名字段的数值对。"""
    camp1 = state.get("camp1")
    camp2 = state.get("camp2")
    if not isinstance(camp1, dict) or not isinstance(camp2, dict):
        return None
    v1, v2 = camp1.get(field), camp2.get(field)
    if _is_number(v1) and _is_number(v2):
        return float(v1), float(v2)
    return None


def _count_bucket(state: Dict[str, Any], group: str,
                  team_only: bool = False) -> Tuple[List[float], List[float]]:
    """计数桶: (原始值, 候选值)。

    候选值 = 该子组字段的全部值(camp 的值本身就是**该阵营的合计**, 所以
    不再额外加两营之和 —— 加了只会让桶变松, 编造的小数值更容易蒙混过关)
    + 两营之差("人头数领先27个"说的是差值)。
    """
    fields = _COUNT_GROUPS[group]
    if team_only:
        # 说的是队伍口径("我方拿下3个人头") -> 只认两阵营的值, 玩家的击杀数
        # 不是同一个量。
        values: List[float] = []
        for holder in (state.get("camp1") or {}, state.get("camp2") or {}):
            if not isinstance(holder, dict):
                continue
            for field in fields:
                value = holder.get(field)
                if _is_number(value):
                    values.append(float(value))
    else:
        values = _field_values(state, fields)
    candidates = list(values)
    for field in fields:
        pair = _camp_pair(state, field)
        if pair is None:
            continue
        candidates.append(abs(pair[0] - pair[1]))
    return values, candidates


def _money_bucket(state: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """金额桶(队伍层): (原始值, 候选值)。

    候选值只有两营的**金币总额**。玩家的个人经济与两营之差另算 ——
    见 _money_bucket_player / _money_difference。
    """
    values: List[float] = []
    for holder in (state.get("camp1") or {}, state.get("camp2") or {}):
        if not isinstance(holder, dict):
            continue
        value = holder.get("gold")
        if _is_number(value):
            values.append(float(value))
    return values, list(values)


def _money_bucket_player(state: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """金额桶(玩家层): 玩家自己的经济。

    真实样本 "SGP李元芳发育路经济仅6501" 说的就是玩家的 6501 —— 队伍层
    的桶里没有它。但玩家经济必须**精确匹配**(紧凑容差): 它的量级小, 放宽
    容差会让编造的"12000金币"在玩家总经济 11869 上找到近邻。
    """
    values = _field_values(state, ("gold",), players_only=True)
    return values, list(values)


def _money_difference(state: Dict[str, Any]) -> Optional[float]:
    """两营金币之差(教师说的"经济落后近5000"说的是它)。"""
    pair = _camp_pair(state, "gold")
    if pair is None:
        return None
    return abs(pair[0] - pair[1])


def _percent_bucket(state: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """百分比/比率桶: (原始值, 候选值)。

    候选值 = 已是百分制的字段(参团率/评分) + ≤1 字段的百分比形式
    (hurt_total_rate 0.4413 -> 44.13, kda 0.7 -> 70) + 两营同名字段的比值 ×100
    ("总经济仅为AG的84%"说的是 camp2.gold/camp1.gold = 83.94)。
    """
    values = list(_field_values(state, _PERCENT_FIELDS))
    candidates = list(values)
    for v in list(_field_values(state, _PERCENT_FIELDS)) + list(
            _field_values(state, _KDA_FIELDS)):
        if abs(v) <= 1:
            candidates.append(v * 100)
    camp1 = state.get("camp1")
    camp2 = state.get("camp2")
    if isinstance(camp1, dict) and isinstance(camp2, dict):
        for field in set(camp1) & set(camp2):
            if field not in _VALUE_FIELDS:
                continue
            v1, v2 = camp1[field], camp2[field]
            if not (_is_number(v1) and _is_number(v2)):
                continue
            if v2:
                candidates.append(abs(v1 / v2) * 100)
            if v1:
                candidates.append(abs(v2 / v1) * 100)
    return values, candidates


def _kda_bucket(state: Dict[str, Any],
                team_only: bool = False) -> Tuple[List[float], List[float]]:
    """KDA 桶: (原始值, 候选值)。

    team_only=True 时只取两阵营的 KDA —— 句子里说的是"我方/全队 KDA"时,
    玩家的 KDA 不是同一个量。
    """
    if team_only:
        values: List[float] = []
        for holder in (state.get("camp1") or {}, state.get("camp2") or {}):
            if not isinstance(holder, dict):
                continue
            value = holder.get("kda")
            if _is_number(value):
                values.append(float(value))
        return values, list(values)
    values = _field_values(state, _KDA_FIELDS)
    return values, list(values)


def _damage_bucket(state: Dict[str, Any], group: str,
                   scaled: bool) -> Tuple[List[float], List[float]]:
    """伤害桶: (原始值, 候选值)。

    普通写法的原始累计伤害**不进桶**(修正轮 3 的决定: 留着它, 任何六位数
    声明都能在伤害值里找到近邻, "累计伤害达到92078点"会被放行)。
    只有带「万」的写法才开放 —— 教师只可能用"总伤害达16.7万"这种写法。
    """
    fields = _DAMAGE_TAKEN_FIELDS if group == "damage_taken" else _DAMAGE_DEALT_FIELDS
    if not scaled:
        return [], []
    values = _field_values(state, fields)
    return values, list(values)


def _clause_of(text: str, start: int, end: int) -> str:
    """取数字所在的**整个分句**(前后各到分句符为止)。"""
    left = 0
    for i in range(start - 1, -1, -1):
        if text[i] in _CLAUSE_BREAKS:
            left = i + 1
            break
    right = len(text)
    for i in range(end, len(text)):
        if text[i] in _CLAUSE_BREAKS:
            right = i
            break
    return text[left:right]


def _is_data_assertion(text: str, start: int, end: int) -> bool:
    """这个数字是不是在对数据做陈述。

    判定顺序:
    1. 数字紧跟计数单位(秒/个/座/条...) -> 计数语境。只要**整个分句**里出现
       数据语境词, 这条数字仍然是数据断言 —— "我方已推掉17座防御塔"里的
       "防御塔"在计数单位**之后**, 以前只看数字前面, 整条断言被跳过
       (独立评审 C2: 24 个真实 state 上 24/24 放行);
    2. 否则看数字前后 14 字内有没有数据语境词;
    3. 都没有 -> 不是数据陈述, 跳过。
    """
    before = text[max(0, start - _CONTEXT_WINDOW):start]
    after = text[end:end + _CONTEXT_WINDOW]
    # 时长不算数据陈述: "在13分钟内建立起巨大的经济差" 里的 13 是分钟数,
    # 分句含"经济"会被归到金额桶, 拿 13 去比 4 万级经济永远失败 ——
    # 实测真实 B 类输出被误杀(该局 game_duration=13:35, 13 完全正确)。
    # 时长另有 game_duration 字段承载, 复盘里说"打了多久"属描述, 不做溯源。
    if any(after.startswith(unit) for unit in _TIME_UNITS):
        return False
    if any(after.startswith(w) for w in _COUNT_CONTEXT_WORDS):
        return any(w in _clause_of(text, start, end) for w in _DATA_CONTEXT_WORDS)
    return any(w in before or w in after for w in _DATA_CONTEXT_WORDS)


def _is_priority_digit(text: str, start: int, token: str) -> bool:
    """P1/P2/P3 的优先级数字不是事实陈述, 跳过。

    D 类答案里每个动作都带 priority 字段, 不跳过的话"P1"里的 1 会被当成
    数据断言 —— 而 state 里未必有 1, 会把整类 D 样本误杀。
    """
    if token not in ("1", "2", "3"):
        return False
    prefix = text[:start].rstrip()
    return bool(prefix) and prefix[-1] in "Pp"


def precision_tolerance(derived_value: float) -> float:
    """混合容差: 由**推导值**的量级决定。

        |S| <= 100 (KDA/击杀数/参团率等小数值) -> 0.5, 精确匹配
        |S| >  100 (经济等大数值)             -> max(0.5, |S| * 2%)

    ⚠️ 参数是**推导值 S**, 不是被断言的数字 N —— 容差由"它要匹配的那个真实值
    有多大"决定, 而不是"声明的数字有多大"。(修正轮 2 按 N 的量级给容差,
    88000 因此命中了 hurt_total 92078, 编造防线被打穿; 修正轮 3 改掉。)

    为什么分段:
    - 纯相对容差: "KDA高达99"会命中参团率 100(差 1% < 2%);
    - 纯固定容差: "经济落后近5000"(实际差 5360)会被误杀。
    按量级分段才能同时满足两头。
    """
    magnitude = abs(derived_value)
    if magnitude <= _EXACT_TOLERANCE_LIMIT:
        return _TRACE_TOLERANCE
    return max(_TRACE_TOLERANCE, magnitude * _RELATIVE_TOLERANCE)


def _approximation_window(value: float) -> float:
    """近似写法自身的精度窗口: 5000 -> 500, 10000 -> 5000, 0.3 -> 0.5。

    "近5000"允许 ±500, "约1万"允许 ±5000 —— 这是教师写约数时的自洽精度。
    """
    magnitude = abs(value)
    if magnitude <= 0:
        return _TRACE_TOLERANCE
    exponent = int(math.floor(math.log10(magnitude)))
    # 浮点边界修正: math.log10(1000) 可能算出 2.9999999999999996,
    # 直接 floor 会少一个量级(1000 的窗口会变成 50 而不是 500)。
    while exponent > -12 and 10 ** exponent > magnitude:
        exponent -= 1
    while 10 ** (exponent + 1) <= magnitude:
        exponent += 1
    return max(_TRACE_TOLERANCE, (10 ** exponent) / 2)


def _has_wan_unit(text: str, end: int) -> bool:
    """数字后面紧跟「万」吗(倍率单位, 需要 ×10000 换算)。"""
    return text[end:end + 1] == _WAN_UNIT


def _has_k_unit(text: str, end: int) -> bool:
    """数字后面紧跟「k」吗(千, 需要 ×1000 换算)。"""
    return text[end:end + 1] in (_K_UNIT, _K_UNIT.upper())


def _has_approx_word(text: str, start: int) -> bool:
    """数字前面有没有近似限定词(近/约/接近...)。"""
    window = text[max(0, start - _APPROX_WINDOW):start]
    return any(word in window for word in _APPROX_WORDS)


def _unit_precision(token: str, multiplier: int) -> float:
    """倍率写法的最小精度单位(教师写「万」时被截断掉的那几位)。

    "113万"  -> 1 x 10000 = 10000  (只精确到万位)
    "16.7万" -> 0.1 x 10000 = 1000 (精确到千位)
    "1.5k"   -> 0.1 x 1000 = 100

    为什么需要: 教师看到 hurt_total=1135971 会写"113万"(万位截断, 不是四舍五入),
    差 5971 —— 超过 0.5% 的 5650 被误杀。倍率写法的容差必须覆盖它自身丢掉的那一位。
    """
    decimals = len(token.split(".", 1)[1]) if "." in token else 0
    return (10.0 ** -decimals) * multiplier


def _make_claim(text: str, start: int, end: int, token: str) -> _Claim:
    """把答案里的一个数字 token 变成一条断言。"""
    value = float(token)
    scaled = False
    suffix = ""
    precision = 0.0
    if _has_wan_unit(text, end):
        value *= _WAN_MULTIPLIER
        scaled = True
        suffix = _WAN_UNIT
        precision = _unit_precision(token, _WAN_MULTIPLIER)
    elif _has_k_unit(text, end):
        value *= _K_MULTIPLIER
        scaled = True
        suffix = _K_UNIT
        precision = _unit_precision(token, _K_MULTIPLIER)
    window = _approximation_window(value)
    approximate = scaled or _has_approx_word(text, start)
    return _Claim(value=value, approximate=approximate, scaled=scaled,
                  window=window, suffix=suffix, unit_precision=precision)


def _clause_mentions_hero(clause: str, lexicon: Set[str],
                           exempt: Set[str]) -> bool:
    """这个分句里有没有提到某个英雄(按词边界判定)。"""
    for hero in sorted(lexicon or ()):
        for pos in _find_all(clause, hero):
            if _is_hero_mention(clause, pos, hero, lexicon, exempt):
                return True
    return False


def _claim_scope(clause: str, lexicon: Set[str], exempt: Set[str]) -> Optional[str]:
    """这条数字说的是队伍还是某个玩家。

    - 分句里提到某个英雄名 -> "player"(说的是那个玩家);
    - 分句里有队伍口径词(我方/全队/团队/整体/全员)且没提英雄 -> "team";
    - 都不是 -> None(两种口径都认)。

    为什么需要: "我方KDA高达15"说的是**队伍**的 KDA, 拿某个玩家的 KDA
    去兜它就是量纲混用 —— 独立评审 C3 的老毛病。
    """
    if _clause_mentions_hero(clause, lexicon, exempt):
        return "player"
    if any(word in clause for word in _TEAM_WORDS):
        return "team"
    return None


def _attribute(clause: str) -> Tuple[Tuple[str, str], ...]:
    """把一个分句里的数字归到量纲。

    一个分句可能同时出现多个指标("参团率与输出效率偏低 ES整体经济落后约5k"),
    所以返回的是**一组**目标 —— 任意一个量纲能溯源就算通过。归因失败(分句里
    没有任何量纲词)时返回空组, 调用方保守放行。
    """
    targets: List[Tuple[str, str]] = []
    for words, dims in _ATTR_RULES:
        if any(word in clause for word in words):
            for target in dims:
                if target not in targets:
                    targets.append(target)
    return tuple(targets)


def _claim_tolerance(derived_value: float, claim: _Claim,
                      tight: bool = False) -> float:
    """一条断言与某个候选值之间的容差。"""
    if claim.scaled:
        # 「万」/「k」是倍率写法: 容差收紧到 0.5%(保底 1000), 见 C1。
        # 但必须再兜一层**写法自身丢掉的精度位**: 教师写"113万"是对 1135971 的
        # 万位截断(差 5971 > 0.5% 的 5650), 不给精度位就会误杀合法输出;
        # 而"99.9万"(精度位 1000)对 979769 的 19231 差值照样拦得住 ——
        # 放开的是精度, 不是比例。
        return max(_SCALED_MIN_TOLERANCE,
                   claim.value * _SCALED_RELATIVE_TOLERANCE,
                   claim.unit_precision)
    tol = _TRACE_TOLERANCE if tight else precision_tolerance(derived_value)
    if claim.approximate:
        tol = max(tol, claim.window)
    return tol


def _range_ok(value: float, dimension: str, values: List[float]) -> bool:
    """这个数字落在该量纲的**合理取值范围**里吗。

    范围由 state 推导(规格给的公式):
      计数/KDA: 0 .. max(该字段两营值) × 1.5 + 5
      金额:     0 .. max(camp.gold) × 1.05 + 1
      百分比:   0 .. 100
      伤害:     0 .. max(hurt_total) × 1.05 + 1
    """
    if value < 0:
        return False
    if dimension == _DIM_PERCENT:
        return value <= 100
    if dimension in (_DIM_MONEY, _DIM_DAMAGE):
        ceiling = max(values) * 1.05 + 1 if values else 0
        return value <= ceiling
    ceiling = max(values) * 1.5 + 5 if values else 0
    return value <= ceiling


def _bucket_for(state: Dict[str, Any], dimension: str, group: str,
                claim: _Claim,
                scope: Optional[str] = None) -> Tuple[List[float], List[float], bool]:
    """取某个量纲的 (范围基准值, 候选值, 是否用紧凑容差)。

    金额分三层: 队伍总额 / 玩家个人经济 / 两营之差。
    - 两营之差只在**近似写法**时才参与比对: "经济落后近5000"说的是差值,
      而精确写法"经济领先12000金币"必须对上**总额**;
    - 玩家个人经济用**紧凑容差**: 它的量级小, 放宽容差会让编造的
      "12000金币"在玩家总经济 11869 上找到近邻。
    """
    if dimension == _DIM_COUNT:
        values, candidates = _count_bucket(state, group, scope == "team")
        return values, candidates, False
    if dimension == _DIM_MONEY:
        if group == "money_player":
            # 玩家个人经济用**紧凑容差**(见上面的说明)。
            # 队伍口径("我方经济领先X金币")时不看玩家经济: 玩家的经济量级
            # 与队伍总额挨得很近(实测玩家经济 3k~17k), 放进去会让编造的
            # "12000金币"在某个玩家的 11869 上找到近邻。
            # 玩家级声明(真实样本"李元芳发育路经济仅6501")分句里带英雄名,
            # 口径是 player, 不受这条限制。
            if scope == "team":
                return [], [], True
            values, candidates = _money_bucket_player(state)
            return values, candidates, True
        if group == "money_diff":
            # 两营之差始终参与比对, 但用**紧凑容差**: "两营经济差为5360"
            # 必须放行(精确差值), 而编造的"经济领先12000金币"与差值 11827
            # 差 173, 紧凑容差(±0.5)拦得住; "近5000"这类近似写法另有
            # 自身的精度窗口兜底。
            diff = _money_difference(state)
            team, _ = _money_bucket(state)
            if diff is None:
                return team, [], False
            return team, [diff], True
        values, candidates = _money_bucket(state)
        return values, candidates, False
    if dimension == _DIM_PERCENT:
        values, candidates = _percent_bucket(state)
        return values, candidates, False
    if dimension == _DIM_KDA:
        values, candidates = _kda_bucket(state, scope == "team")
        return values, candidates, False
    if dimension == _DIM_DAMAGE:
        values, candidates = _damage_bucket(state, group, claim.scaled)
        return values, candidates, False
    return [], [], False


def _traceable_claim(state: Dict[str, Any], claim: _Claim,
                     dimension: str, group: str,
                     scope: Optional[str] = None) -> bool:
    """这条断言能不能从该量纲的候选值里溯源。

    判定 = **范围检查** + **同量纲近邻匹配**:
    - 范围检查拦掉"88000金币而总经济只有6万"这种明显离谱的值;
    - 近邻匹配拦掉"17座塔而实际只推了8座"这种量纲对但数值不对的值。
    归因错了通常仍然容得下真实值(范围宽松), 同时离谱值仍然被拦。
    """
    values, candidates, tight = _bucket_for(state, dimension, group, claim, scope)
    if not candidates:
        return False
    if not _range_ok(claim.value, dimension, values):
        return False
    for candidate in candidates:
        tol = _claim_tolerance(candidate, claim, tight)
        if abs(candidate - claim.value) <= tol:
            return True
    return False


def _collect_hero_names(obj: Any, out: Set[str]) -> None:
    """递归收集结构里的所有 hero_name。"""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "hero_name" and isinstance(value, str) and value:
                out.add(value)
            else:
                _collect_hero_names(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _collect_hero_names(value, out)


def build_hero_lexicon(battles_dir: Path) -> Set[str]:
    """从整季对局 JSON 里构建全局英雄名词表。

    只收 hero_name —— 英雄名是专有名词, 不能从别的字段猜。
    实测 305 局共 83 个英雄。坏文件跳过, 不能让整批构建崩掉。
    """
    heroes: Set[str] = set()
    directory = Path(battles_dir)
    if not directory.is_dir():
        return heroes
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        _collect_hero_names(data, heroes)
    return heroes


def default_hero_lexicon() -> Set[str]:
    """全局英雄名词表(带缓存)。

    对局目录有几百个文件, 每条样本都重读一遍太慢。路径来自 config.Paths,
    别在别处硬编码。
    """
    key = str(Paths.BATTLES)
    cached = _LEXICON_CACHE.get(key)
    if cached is None:
        cached = build_hero_lexicon(Paths.BATTLES)
        _LEXICON_CACHE[key] = cached
    return cached


def state_hero_set(state: Dict[str, Any]) -> Set[str]:
    """本局英雄表 = state.players + state.bp_list 的 hero_name。"""
    heroes: Set[str] = set()
    for key in ("players", "bp_list"):
        for item in state.get(key) or []:
            if isinstance(item, dict):
                name = item.get("hero_name")
                if isinstance(name, str) and name:
                    heroes.add(name)
    return heroes


def _state_exempt_tokens(state: Dict[str, Any]) -> Set[str]:
    """state 里的装备名/技能名/召唤师技能名(英雄名的豁免集合)。

    装备名里含英雄名("守护者之铠")是必然的, 命中就豁免。
    """
    tokens: Set[str] = set()
    for key in _EQUIP_KEYS:
        if key in state:
            tokens.update(s for s in _string_values(state[key]) if s)
    return tokens


def _find_all(text: str, needle: str) -> List[int]:
    """needle 在 text 里的所有出现位置。"""
    out: List[int] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            break
        out.append(idx)
        start = idx + 1
    return out


def _is_cjk(ch: str) -> bool:
    """是不是汉字。"""
    return "\u4e00" <= ch <= "\u9fff"


def _is_hero_boundary(ch: str) -> bool:
    """这个字符能不能作为单字英雄的词边界。

    非汉字总可以; 汉字只要**不是成词字**就可以 —— 见 _HERO_COMPOUND_CHARS。
    """
    if not ch:
        return True
    if _is_cjk(ch):
        return ch not in _HERO_COMPOUND_CHARS
    return True


def _is_hero_mention(answer: str, pos: int, hero: str,
                     lexicon: Set[str], exempt: Set[str]) -> bool:
    """这次出现算不算"提到了这个英雄"。"""
    end = pos + len(hero)
    for token in exempt:
        for idx in _find_all(answer, token):
            if idx <= pos and end <= idx + len(token):
                return False
    if len(hero) >= 2:
        # 多字英雄: 不能是另一个更长英雄名的一部分
        for other in lexicon:
            if len(other) <= len(hero):
                continue
            for idx in _find_all(answer, other):
                if idx <= pos and end <= idx + len(other):
                    return False
        return True
    # 单字英雄(曜/澜/铠/镜): 必须是独立的词
    before = answer[pos - 1] if pos > 0 else ""
    after = answer[end] if end < len(answer) else ""
    return _is_hero_boundary(before) and _is_hero_boundary(after)


def fact_violations(answer: str, state: Dict[str, Any],
                    lexicon: Set[str]) -> List[str]:
    """列出答案里所有与 state 冲突的事实, 空列表=通过。

    规则1(数字可溯源): 作为数据陈述出现的数字必须能从 state 推导出来。
      推导集合按**量纲**分桶, 数字先归到量纲(分句级关键词), 再只跟同量纲的
      候选值比; 归因失败时保守放行。
    规则2(英雄接地): 答案提到的英雄必须在本局英雄表里。
      单字英雄按**词边界**匹配, 装备名/技能名里的出现一律豁免。
    """
    violations: List[str] = []
    if not answer:
        return violations
    state = state or {}
    exempt = _state_exempt_tokens(state)
    for match in _NUMBER_RE.finditer(answer):
        token = match.group()
        start, end = match.span()
        if _is_priority_digit(answer, start, token):
            continue
        if not _is_data_assertion(answer, start, end):
            continue
        claim = _make_claim(answer, start, end, token)
        clause = _clause_of(answer, start, end)
        targets = _attribute(clause)
        if not targets:
            # 归因失败: 保守放行(不拿它去跟所有量纲的候选值比)
            continue
        scope = _claim_scope(clause, lexicon or set(), exempt)
        if not any(_traceable_claim(state, claim, dim, group, scope)
                   for dim, group in targets):
            violations.append(f"数字 {token}{claim.suffix} 无法从 state 推导")
    violations.extend(_hero_violations(answer, state, lexicon))
    return violations


def _hero_violations(answer: str, state: Dict[str, Any],
                     lexicon: Set[str]) -> List[str]:
    """英雄接地规则的违例清单。"""
    local = state_hero_set(state)
    if not local:
        # 本局没有英雄表(state 里没带 players/bp_list)时无从对照, 保守做法
        # 是不查 —— 否则 state 一旦没带英雄信息, 整类样本会被误杀。
        return []
    exempt = _state_exempt_tokens(state)
    violations: List[str] = []
    for hero in sorted(lexicon or ()):
        for pos in _find_all(answer, hero):
            if not _is_hero_mention(answer, pos, hero, lexicon, exempt):
                continue
            if hero not in local:
                violations.append(f"英雄 {hero} 不在本局英雄表")
                break
    return violations


def check_facts(answer: str, state: Dict[str, Any],
                lexicon: Optional[Set[str]] = None) -> Tuple[bool, str]:
    """事实一致性检查: (是否通过, 违例说明)。

    lexicon 省略时用全局英雄名词表(data/raw/battles 全量构建, 见
    config.Paths.BATTLES)。
    """
    lex = default_hero_lexicon() if lexicon is None else lexicon
    violations = fact_violations(answer, state or {}, lex)
    if violations:
        return False, "; ".join(violations)
    return True, ""
