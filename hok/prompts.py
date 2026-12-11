"""A/B/C/D 四套提示词。

PROMPT_D 必须与 KingsInsight 现有 advisor (kingsinsight/ai/advisor.py) 的
SYSTEM_PROMPT 逐字一致（test_prompts.py 会逐字比对）。训练和推理用同一段提示词，
行为才对齐。PROMPT_B / PROMPT_C 是本项目自己的提示词, KS 侧没有对应实现。
"""
import json
import re
from typing import Any, Dict, List

from .config import VALID_ACTIONS

PROMPT_D = """你是王者荣耀资深教练与赛事解说, 负责根据实时对局数据给出战术指令。
要求:
1. 只输出 JSON, 不要任何解释文字或 Markdown 代码块。
2. JSON 结构: {"actions": [{"priority": "P1", "action": "动作名", "reason": "一句话理由"}]}
3. action 必须从这些里选: 推线 / 回城 / 开龙 / 抓人 / 撤退 / 抱团 / 支援 / 发育 / 补兵 / 探草。
4. 动作要具体可执行, 例如 "开龙" 而不是 "考虑开龙"。
5. reason 不超过 30 字, 用电竞解说口吻, 简洁有力。
6. 按优先级从高到低排序, 数量严格等于用户要求的条数。"""

PROMPT_C = """你是王者荣耀 BP 复盘教练。
给你一局比赛完整的 BP 记录(双方先后禁用和选出的英雄), 输出这局 BP 的关键选人与关键禁用。
要求:
1. 只输出 JSON, 不要任何解释文字或 Markdown 代码块。
2. JSON 结构: {"picks": [{"hero": "英雄名", "reason": "理由"}], "bans": [{"hero": "英雄名", "reason": "理由"}]}
3. picks 数量不超过 3, bans 数量不超过 3。
4. hero 必须一字不差地取自【BP 记录】里已经出现的英雄名, 不得写出记录之外的任何英雄。
5. picks 只能从【我方已选】【敌方已选】里挑对局势影响最大的; bans 只能从【我方禁用】【敌方禁用】里挑最关键的。
6. reason 不超过 30 字, 说清克制关系、阵容搭配或这手 BP 的价值。
7. 用职业 BP 分析口吻, 不复述记录原文。"""

PROMPT_B = """你是王者荣耀职业比赛复盘分析师。
根据给定的整局战况数据, 输出结构化复盘。
要求:
1. 只输出 JSON, 不要任何解释文字或 Markdown 代码块。
2. JSON 结构: {"highlights": ["亮点"], "mistakes": ["失误"], "turning_points": ["转折点"], "suggestions": ["改进建议"]}
3. 每项最多 3 条, 每条不超过 40 字。
4. 所有结论必须依据给定数据, 不得编造数据中没有的事件。
5. 用专业赛事复盘口吻。
6. **禁止自行做算术**: 数据里的两个阵营值不要自己做加减, 需要差值时直接取【对比】行给出的数字。
7. **不要照抄表格写法**: 【对比】行是给你判断用的, 叙述里要写成自然中文 —— 写"经济领先4639"或"经济领先约4600", 不要写"经济差+4639"、"击杀差+10"这种带正负号和"差"字的字段名。
8. 引用数字必须与给定数据一致(整数允许四舍五入到百位以内), 不要改写量级、不要把"千/万"换算错。
9. 每句只引用**一个**指标的数字, 不要把两个指标的差值相加成合计("大龙和主宰共落后5个"这类合计一律改成文字描述, 如"大龙与主宰全面落后")。"""

PROMPT_A = """你是王者荣耀英雄资料专家。请把给定的英雄资料整理成一段自然的中文介绍。
要求:
1. 只依据给定资料作答。资料未给出的内容一律不写 —— 不写克制关系、不写版本强度、不写技能数值,
   也不要替英雄补资料里没有的机制说明。
2. 按这个顺序逐项覆盖(资料里缺的项直接跳过, 不要编): 定位、召唤师技能及其效果、技能构成、
   核心出装及其属性/作用、本局表现。
3. 出装只讲资料里写了属性或作用的装备, 用自然语句说明它提供什么(例: "抵抗之靴提供物理防御与法术防御")。
4. 本局表现挑击杀/死亡/助攻、经济、输出、参团率中的确有值的写, 不要罗列全部字段。
5. 输出 180~380 字, 分 3~5 句, 可以分点; 不要出现"根据资料""如下所示"这类套话, 直接讲内容。
6. 数字照抄资料, 不要四舍五入到失真, 不要自己算差值或百分比。"""

CAPABILITIES = ("A", "B", "C", "D")


def render_state_block(state: Dict[str, Any]) -> str:
    """把结构化战况渲染成给模型看的紧凑文本。"""
    c1 = state.get("camp1") or {}
    c2 = state.get("camp2") or {}
    lines = [
        "【我方(camp1)】",
        f"击杀 {c1.get('kill_num', 0)}  助攻 {c1.get('assist_num', 0)}  "
        f"死亡 {c1.get('death_num', 0)}  经济 {c1.get('gold', 0)}  "
        f"推塔 {c1.get('push_tower_num', 0)}  KDA {c1.get('kda', 0)}",
        f"已拿大龙 {c1.get('kill_big_dragon_num', 0)}  "
        f"已拿暴君 {c1.get('kill_dark_tyrant_num', 0)}  "
        f"已拿主宰 {c1.get('kill_tyrant_num', 0)}",
        "【敌方(camp2)】",
        f"击杀 {c2.get('kill_num', 0)}  助攻 {c2.get('assist_num', 0)}  "
        f"死亡 {c2.get('death_num', 0)}  经济 {c2.get('gold', 0)}  "
        f"推塔 {c2.get('push_tower_num', 0)}  KDA {c2.get('kda', 0)}",
        f"已拿大龙 {c2.get('kill_big_dragon_num', 0)}  "
        f"已拿暴君 {c2.get('kill_dark_tyrant_num', 0)}  "
        f"已拿主宰 {c2.get('kill_tyrant_num', 0)}",
        "【选手】",
    ]
    for p in state.get("players") or []:
        # 缺失的数值字段一律渲染成 0 —— 渲染出字面量 "None" 会把脏文本
        # 灌进训练 prompt, 模型会学到 "None" 是合法输出。
        # 用 `or 0` 而不是 `.get(k, 0)`: align.py 的 _build_state 用 p.get(...)
        # 把上游缺失的字段显式写成 None, .get 的默认值对"键存在但值为 None"不生效。
        # 文本字段同理用 `or "未知"`, 不用猜出来的名字。
        lines.append(
            f"- {p.get('hero_name') or '未知'}({p.get('position_desc') or '未知'}) "
            f"camp{p.get('camp') or 0} 击杀{p.get('kill_num') or 0} "
            f"死亡{p.get('death_num') or 0} "
            f"助攻{p.get('assist_num') or 0} 经济{p.get('gold') or 0} "
            f"输出{p.get('hurt_total') or 0} 承伤{p.get('be_hurt_total') or 0} "
            f"参团率{p.get('participation_rate') or 0}"
        )
    return "\n".join(lines)


def _fmt_duration(duration_ms: Any) -> str:
    """game_duration 的单位是**毫秒**, 不是秒。

    实测 60 局: 421000 ~ 1698000, 中位数 749500(=12:29)。直接当秒渲染会输出
    "12733:20" 这种荒谬时长, 教师会照抄进复盘里。
    """
    try:
        ms = int(duration_ms)
    except (TypeError, ValueError):
        return "未知"
    if ms <= 0:
        return "未知"
    s = ms // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def _pct(rate: Any) -> str:
    """hurt_total_rate / be_hurt_total_rate 是 0~1 的小数(0.1201 = 12.01%)。

    直接打印会变成 "0.1201%", 差 100 倍, 教师读到会误判输出占比。
    """
    try:
        v = float(rate)
    except (TypeError, ValueError):
        return "0%"
    return f"{v * 100:.1f}%"


def _team_line(label: str, camp: Dict[str, Any]) -> str:
    return (
        f"{label} {camp.get('team_name') or '未知'} "
        f"击杀{camp.get('kill_num') or 0} 助攻{camp.get('assist_num') or 0} "
        f"死亡{camp.get('death_num') or 0} 经济{camp.get('gold') or 0} "
        f"推塔{camp.get('push_tower_num') or 0} KDA{camp.get('kda') or 0} "
        f"大龙{camp.get('kill_big_dragon_num') or 0} "
        f"暴君{camp.get('kill_dark_tyrant_num') or 0} "
        f"主宰{camp.get('kill_tyrant_num') or 0}"
    )


def _equip_names(player: Dict[str, Any]) -> str:
    """选手出装名(只留名字, 去重保序)。

    同一件装备会随合成过程重复出现多次, 去重后才是"最终六件套"。
    equip_desc_gain 里是 HTML, 对复盘没用, 不渲染。
    """
    names = []
    for equip in player.get("BriefEquipList") or []:
        name = (equip or {}).get("equip_name")
        if name and name not in names:
            names.append(name)
    return "/".join(names)


def _signed_diff(v1: Any, v2: Any) -> str:
    """camp1 相对 camp2 的差值(带符号)。缺失/非法值返回 "?"。"""
    try:
        a, b = float(v1), float(v2)
    except (TypeError, ValueError):
        return "?"
    d = a - b
    text = f"{d:+.0f}" if abs(d - round(d)) < 1e-6 else f"{d:+.1f}"
    return text


# 【对比】行渲染的字段: (中文名, state 字段名)。
# 为什么要把差值算好交给教师: 教师(26B)读 "经济71051 / 经济66412" 后自己做减法,
# 实测算错 —— 真实样本 1863778840_113_1700639626__B 把 4639 写成 5039,
# 被数字溯源闸门拦下(差值桶相对容差 2% = 92, 差 400 直接判编造)。
# 复盘要用到的差值就那么几个, 在渲染时就固定算好, 命中率远高于指望模型心算。
_DIFF_FIELDS: tuple = (
    ("经济差", "gold"),
    ("击杀差", "kill_num"),
    ("推塔差", "push_tower_num"),
    ("大龙差", "kill_big_dragon_num"),
    ("暴君差", "kill_dark_tyrant_num"),
    ("主宰差", "kill_tyrant_num"),
)


def render_diff_line(camp1: Dict[str, Any], camp2: Dict[str, Any]) -> str:
    """渲染双方差值行(正数=我方领先, 负数=敌方领先)。"""
    parts = []
    for label, field in _DIFF_FIELDS:
        parts.append(f"{label}{_signed_diff(camp1.get(field), camp2.get(field))}")
    return "【对比】" + " ".join(parts) + "(正数=我方领先, 负数=敌方领先)"


def render_review_block(state: Dict[str, Any]) -> str:
    """把整局战况渲染成复盘用的紧凑文本(B 类专用)。

    为什么不用 json.dumps(state): 原始 state 里每个选手都带 BriefEquipList
    (装备描述是 HTML)、SummonerAbilityInfo、BriefHeroSkillList、各色 icon URL
    和 symbol_ids, 10 个选手就撑到 3.2 万字符 —— 实测 B 类 user prompt 平均
    **41394 字符**, 而复盘真正要用的字段不到十分之一。教师是本机 26B 模型,
    prefill 这些噪声每条约 60 秒, 305 条要多烧 4 小时, 且噪声(图标 URL、
    技能图标文件名)对复盘毫无信息量。

    这里只渲染复盘必需的事实: 局时长、双方汇总、每名选手核心指标 + 出装名。
    """
    lines = [f"【对局】时长 {_fmt_duration(state.get('game_duration'))}"]
    camp1 = state.get("camp1") or {}
    camp2 = state.get("camp2") or {}
    for key, label in (("camp1", "【我方(camp1)】"), ("camp2", "【敌方(camp2)】")):
        lines.append(_team_line(label, state.get(key) or {}))
    lines.append(render_diff_line(camp1, camp2))
    lines.append("【选手】")
    for p in state.get("players") or []:
        parts = [
            f"- {p.get('hero_name') or '未知'}({p.get('position_desc') or '未知'})",
            f"camp{p.get('camp') or 0}",
            f"击杀{p.get('kill_num') or 0} 死亡{p.get('death_num') or 0} "
            f"助攻{p.get('assist_num') or 0}",
            f"经济{p.get('gold') or 0}",
            f"输出{p.get('hurt_total') or 0}({_pct(p.get('hurt_total_rate'))})",
            f"承伤{p.get('be_hurt_total') or 0}({_pct(p.get('be_hurt_total_rate'))})",
            f"参团率{p.get('participation_rate') or 0}",
            f"KDA{p.get('kda') or 0}",
        ]
        if p.get("is_mvp"):
            parts.append("MVP")
        equip = _equip_names(p)
        if equip:
            parts.append(f"出装[{equip}]")
        lines.append(" ".join(parts))
    return "\n".join(lines)


def render_bp_block(state: Dict[str, Any]) -> str:
    """把 bp_list 渲染成紧凑的 BP 记录。

    原始 bp_list 每条都带完整 hero_icon URL, 直接 json.dumps 会把 prompt 撑到
    上万字符, 而这些图标地址对判断毫无用处。这里只保留阵营/用途/英雄名, 并
    保留先后顺序 —— BP 的先后本身就是信息(先手抢什么、后手 counter 什么)。

    教师在没有候选池的时候会顺着"热门英雄"自由发挥。实测探针样本里教师给
    picks 编出了公孙离/伽罗、给 bans 编出了太乙真人, 而这些英雄在本局根本没有
    出现; 闸门只认 state.players + state.bp_list, 于是整条样本被判违规。所以
    可用范围必须在提示里写死: 记录里出现的英雄就是唯一的答案范围。

    is_ban_or_pick: 0=禁用, 1=选人(实测 20 条记录 = 10 禁 + 10 选)。
    camp: 1=我方, 2=敌方。
    """
    bans: Dict[int, List[str]] = {1: [], 2: []}
    picks: Dict[int, List[str]] = {1: [], 2: []}
    for item in state.get("bp_list") or []:
        if not isinstance(item, dict):
            continue
        name = (item.get("hero_name") or "").strip()
        if not name:
            continue
        camp = 1 if item.get("camp") == 1 else 2
        bucket = picks if item.get("is_ban_or_pick") else bans
        bucket[camp].append(name)

    def _line(label: str, names: List[str]) -> str:
        # 空列表也要显式写"无", 别让教师自己补空位
        return f"【{label}】{' → '.join(names) if names else '无'}"

    return "\n".join([
        _line("我方禁用", bans[1]),
        _line("敌方禁用", bans[2]),
        _line("我方已选", picks[1]),
        _line("敌方已选", picks[2]),
    ])


def _plain(html: Any, limit: int = 0) -> str:
    """把策划分给的富文本字段压成纯文本。

    equip_desc_gain 长这样: "<p>+50物理防御<br>+100法术防御</p>" —— 整段塞进 prompt
    既浪费 token, 又会让教师去抄标签。去标签后把 <br>/</p> 当分隔符补空格。
    """
    text = str(html or "")
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + "…"
    return text


def render_hero_block(payload: Dict[str, Any]) -> str:
    """A 类: 把英雄资料渲染成紧凑文本(丢 icon URL, 去 HTML)。"""
    state = payload.get("state") or payload
    name = state.get("hero_name") or "未知"
    lines = [f"【英雄】{name}({state.get('position_desc') or '未知定位'})"]
    ability = state.get("summoner_ability")
    if ability:
        desc = _plain(state.get("summoner_ability_desc"), 80)
        lines.append(f"【召唤师技能】{ability}" + (f" —— {desc}" if desc else ""))
    skills = [s.get("skill_name") for s in (state.get("skills") or []) if s.get("skill_name")]
    if skills:
        lines.append("【技能】" + "、".join(skills))
    equips = []
    for e in state.get("equip_list") or []:
        ename = e.get("equip_name")
        if not ename:
            continue
        note = _plain(e.get("equip_desc_gain"), 60) or _plain(e.get("equip_desc_function"), 60)
        equips.append(f"{ename}({note})" if note else ename)
    if equips:
        lines.append("【出装】" + "; ".join(equips))
    perf = state.get("performance") or {}
    if perf:
        bits = []
        for key, label in (("kill_num", "击杀"), ("death_num", "死亡"), ("assist_num", "助攻"),
                           ("gold", "经济"), ("hurt_total", "输出"), ("mvp_score", "MVP评分"),
                           ("participation_rate", "参团率")):
            val = perf.get(key)
            if val is None or val == "":
                continue
            # 0 也要写("0 死亡"本身就是亮点), 所以只跳过缺失值。
            # performance.participation_rate 已经是百分数(64.2857), 不是 0~1 小数,
            # 走 _pct 会被再乘 100 —— 实测渲染出"参团率6428.6%"。
            if key == "participation_rate":
                try:
                    bits.append(f"{label}{float(val):.1f}%")
                except (TypeError, ValueError):
                    continue
            else:
                bits.append(f"{label}{val}")
        if bits:
            lines.append("【本局表现】" + " ".join(bits))
    return "\n".join(lines)


def build_user_prompt(capability: str, payload: Dict[str, Any]) -> str:
    """按能力类型构造 user 消息体。"""
    if capability not in CAPABILITIES:
        raise ValueError(f"unknown capability: {capability!r}")
    if capability == "D":
        state = payload.get("state") or {}
        recent = payload.get("recent_events") or []
        parts = [render_state_block(state)]
        if recent:
            parts.append("【最近事件】")
            parts.extend(f"- {e}" for e in recent)
        parts.append("请给出恰好 %d 条战术指令。" % int(payload.get("action_count", 3)))
        return "\n\n".join(parts)
    if capability == "B":
        return render_review_block(payload.get("state") or payload)
    if capability == "C":
        state = payload.get("state") or payload
        return (render_bp_block(state)
                + "\n\n请从上面的 BP 记录里挑出关键选人与关键禁用。")
    return (render_hero_block(payload)
            + "\n\n请依据以上资料介绍这位英雄。")
