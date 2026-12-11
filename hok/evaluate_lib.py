"""评测指标计算。

各指标的**口径按能力分流**(与 scripts/build_dataset.py 的质检闸门一致):

| 能力 | 输出形态 | JSON 合法率 | 格式正确率 | 接地率 | 指令跟随率 |
|---|---|---|---|---|---|
| A 英雄资料问答 | 散文 | 不适用 | 非空且不带 JSON 外壳 | 字符 3-gram 接地率 >= GROUNDING_MIN_A | 不适用 |
| B 整局复盘 | JSON | 能抽出 JSON | check_b_sample | 事实一致性 check_facts | 不适用 |
| C BP 选人 | JSON | 能抽出 JSON | check_c_sample | 事实一致性 check_facts | 不适用 |
| D 战术指令 | JSON | 能抽出 JSON | check_d_sample | 事实一致性 check_facts | check_instruction_follow |
| 未知类别 | JSON | 能抽出 JSON | 能抽出 JSON | 3-gram >= GROUNDING_MIN_DEFAULT | 不适用 |

⚠️ 接地率必须**按能力分流**: n-gram 接地率对 B/C/D **结构上失效** ——
教师输出的是合成散文/JSON, state 是 JSON 序列化数据, 两边几乎没有公共
3-gram(实测真实样本 B=0.020 C=0.067 D=0.000~0.013)。拿它当指标会让这三类
得分恒为 0, 失去区分度。这三类改用事实一致性检查(见 hok.dataset.check_facts),
也就是 config.FACT_CHECK_CAPABILITIES 的口径。

⚠️ 评测集(data/dataset/eval.json)是 LLaMA-Factory conversations 格式,
**不保留原始 input**, 所以 state 只能从 user prompt 反解: A/B/C 的 prompt
就是 json.dumps(payload), D 的 prompt 是渲染好的状态文本块。见 state_from_prompt。
"""
import json
import re
from typing import Any, Dict, List, Optional, Set

from .config import GROUNDING_MIN_A, GROUNDING_MIN_DEFAULT, Paths
from .dataset import (answer_text, build_hero_lexicon, check_b_sample,
                      check_c_sample, check_d_sample, check_facts,
                      grounding_ratio)
from .teacher import extract_json

METRIC_KEYS = ("json_valid_rate", "format_ok_rate", "grounding_rate",
               "instruction_follow_rate")

# 要求输出 JSON 的能力类别(A 类按提示词输出散文, 不在其中)
JSON_CAPABILITIES = ("B", "C", "D")

_LEXICON_CACHE: Dict[str, Set[str]] = {}


def hero_lexicon() -> Set[str]:
    """全局英雄名词表(带缓存)。

    来源是 config.Paths.BATTLES(整季对局 JSON), 里面只收 hero_name。
    对局目录不存在时返回空表 —— 英雄接地检查会因此跳过, 不会误杀样本。
    """
    key = str(Paths.BATTLES)
    lexicon = _LEXICON_CACHE.get(key)
    if lexicon is None:
        lexicon = build_hero_lexicon(Paths.BATTLES)
        _LEXICON_CACHE[key] = lexicon
    return lexicon


def check_instruction_follow(action: str, state: Dict[str, Any]) -> bool:
    """规则校验建议是否与当前态势矛盾。

    例: 敌方几乎全在 + 我方有人阵亡时, 不应建议开龙; 我方大优时不该建议撤退。
    """
    camp1 = state.get("camp1") or {}
    camp2 = state.get("camp2") or {}
    players = state.get("players") or []
    my_dead = sum(1 for p in players
                  if p.get("camp") == 1 and (p.get("death_num") or 0) > 0)
    enemy_alive = 5 - (camp2.get("death_num") or 0)
    if action == "开龙" and enemy_alive >= 4 and my_dead > 0:
        return False
    if action == "撤退" and (camp1.get("kill_num") or 0) >= (camp2.get("kill_num") or 0) + 3:
        return False
    return True


# ------------------------------------------------------------------ 从 prompt 反解 state

# hok.prompts.render_state_block 渲染出来的标签 -> state 字段名
_CAMP_FIELDS = {
    "击杀": "kill_num", "助攻": "assist_num", "死亡": "death_num",
    "经济": "gold", "推塔": "push_tower_num", "KDA": "kda",
    "已拿大龙": "kill_big_dragon_num", "已拿暴君": "kill_dark_tyrant_num",
    "已拿主宰": "kill_tyrant_num",
}
_CAMP_VALUE_RE = re.compile(
    r"(击杀|助攻|死亡|经济|推塔|KDA|已拿大龙|已拿暴君|已拿主宰)"
    r"\s+([0-9]+(?:\.[0-9]+)?|None)")
_PLAYER_FIELD_NAMES = {
    "kill": "kill_num", "death": "death_num", "assist": "assist_num",
    "gold": "gold", "hurt": "hurt_total", "be_hurt": "be_hurt_total",
    "rate": "participation_rate",
}
_PLAYER_RE = re.compile(
    r"^-\s*(?P<hero>[^(]+)\((?P<pos>[^)]*)\)\s+camp(?P<camp>[0-9]+)"
    r"\s+击杀(?P<kill>[0-9.]+|None)\s+死亡(?P<death>[0-9.]+|None)"
    r"\s+助攻(?P<assist>[0-9.]+|None)\s+经济(?P<gold>[0-9.]+|None)"
    r"\s+输出(?P<hurt>[0-9.]+|None)\s+承伤(?P<be_hurt>[0-9.]+|None)"
    r"\s+参团率(?P<rate>[0-9.]+|None)")


def _to_number(token: Optional[str]) -> Optional[Any]:
    """渲染出来的数值 token -> 数字; "None"(上游缺字段)当作缺失。"""
    if token is None:
        return None
    text = str(token).strip()
    if not text or text == "None":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if "." not in text and value.is_integer():
        return int(value)
    return value


def parse_state_block(prompt: str) -> Dict[str, Any]:
    """从 D 类 prompt 的渲染文本块反解出 state。

    渲染格式见 hok.prompts.render_state_block:
        【我方(camp1)】/【敌方(camp2)】 各两行统计, 【选手】下面每行一个选手。
    解析不出来返回空 dict —— 上层据此知道"这条没有可比对的态势"。
    """
    state: Dict[str, Any] = {"camp1": {}, "camp2": {}, "players": []}
    camp: Optional[str] = None
    in_players = False
    for raw_line in (prompt or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("【我方"):
            camp, in_players = "camp1", False
            continue
        if line.startswith("【敌方"):
            camp, in_players = "camp2", False
            continue
        if line.startswith("【选手】"):
            camp, in_players = None, True
            continue
        if line.startswith("【最近事件】"):
            camp, in_players = None, False
            continue
        if in_players:
            matched = _PLAYER_RE.match(line)
            if not matched:
                continue
            player: Dict[str, Any] = {
                "hero_name": matched.group("hero").strip(),
                "position_desc": matched.group("pos").strip(),
                "camp": int(matched.group("camp")),
            }
            for key, name in _PLAYER_FIELD_NAMES.items():
                value = _to_number(matched.group(key))
                if value is not None:
                    player[name] = value
            state["players"].append(player)
            continue
        if camp:
            for label, token in _CAMP_VALUE_RE.findall(line):
                value = _to_number(token)
                if value is not None:
                    state[camp][_CAMP_FIELDS[label]] = value
    return state


def state_from_prompt(prompt: str, capability: str = "") -> Dict[str, Any]:
    """从 user prompt 反解出 state。

    A/B/C 的 prompt 就是 json.dumps(payload)(见 hok.prompts.build_user_prompt),
    json.loads 回去就能拿 payload["state"]; D 的 prompt 是渲染好的状态文本块,
    走 parse_state_block。解析不出来返回空 dict。
    """
    text = prompt or ""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            state = payload.get("state")
            return state if isinstance(state, dict) else {}
    return parse_state_block(text)


# ------------------------------------------------------------------ 打分

def _instruction_follow_ok(parsed: Any, state: Dict[str, Any]) -> bool:
    """D 类的建议是否全部与态势相容。

    动作列表为空(模型什么都没给)算**不跟随** —— 没有建议可跟随。
    """
    if not isinstance(parsed, dict):
        return False
    actions = parsed.get("actions")
    if not isinstance(actions, list) or not actions:
        return False
    for item in actions:
        if not isinstance(item, dict):
            return False
        if not check_instruction_follow(str(item.get("action") or ""), state):
            return False
    return True


def _rate(numerator: int, denominator: int) -> float:
    """比率; 分母为 0 时记 0.0(没有适用样本, 不是"全对"也不是"全错")。"""
    if not denominator:
        return 0.0
    return round(numerator / denominator, 4)


def score_one(sample: Dict[str, Any], raw: str,
              lexicon: Optional[Set[str]] = None) -> Dict[str, Any]:
    """给单条样本打分, 返回各指标的判定与理由。

    json_valid / instruction_follow_ok 为 None 表示"该能力不适用这个指标"。
    """
    cap = str(sample.get("capability") or "").strip() or "?"
    text = (raw or "").strip()
    payload_in = sample.get("input")
    inp: Dict[str, Any] = payload_in if isinstance(payload_in, dict) else {}
    state = inp.get("state") if isinstance(inp.get("state"), dict) else {}
    # 空壳 state({"camp1": {}, "camp2": {}, "players": []}) 也算"没有态势" ——
    # 解析失败时正是这个形状, 不能让它冒充"可核对"。
    state_available = bool(state.get("camp1") or state.get("camp2")
                           or state.get("players"))
    source = inp.get("prompt")
    if not isinstance(source, str) or not source.strip():
        source = json.dumps(inp, ensure_ascii=False)
    lex = hero_lexicon() if lexicon is None else lexicon
    parsed = extract_json(text)

    json_valid: Optional[bool] = None
    format_ok = False
    grounding_ok = False
    follow_ok: Optional[bool] = None
    format_reason = ""
    grounding_reason = ""

    if cap == "A":
        # A 类按提示词输出**散文**, 不要求 JSON —— JSON 合法率不适用。
        format_ok = bool(text) and parsed is None
        if not format_ok:
            format_reason = ("输出为空" if not text
                             else "A 类要求直接给中文答案, 不应带 JSON 外壳")
        ratio = grounding_ratio(text, source)
        grounding_ok = ratio >= GROUNDING_MIN_A
        grounding_reason = f"3-gram 接地率 {ratio:.3f} (门槛 {GROUNDING_MIN_A})"
    else:
        json_valid = parsed is not None
        if parsed is None:
            format_reason = "输出不是合法 JSON"
            grounding_reason = "输出不是合法 JSON"
        else:
            if cap == "D":
                ok, reason = check_d_sample(parsed, state)
            elif cap == "C":
                ok, reason = check_c_sample(parsed)
            elif cap == "B":
                ok, reason = check_b_sample(parsed)
            else:
                ok, reason = True, ""
            format_ok = bool(ok)
            format_reason = reason
            # 答案文本只取 JSON 里的字符串值: JSON 骨架(action/reason/引号/逗号)
            # 永远不可能和中文原文重合, 混进去会系统性压低接地率。
            answer = answer_text({"capability": cap, "target": parsed})
            if cap in JSON_CAPABILITIES:
                # ⚠️ 已知问题(只报告不改, hok/dataset.py 属他人所有): check_facts 的
                # "英雄必须在本局英雄表里"这条规则对 **C 类(BP 选人)不适用** ——
                # 实测真实 C 类样本的 state 只有 bp_list(已选/已禁的英雄),
                # 而模型推荐的 picks/bans 按定义就不在 bp_list 里, 于是每条 C 样本
                # 都会以"英雄 X 不在本局英雄表"被判成没接地 -> C 类接地率恒为 0。
                # 这里保留规格要求的行为(check_facts), 不自行改口径;
                # 修法要么给 C 的 state 补上候选英雄池, 要么让 check_facts 知道
                # BP 的合法英雄域是全量英雄表。
                grounded, why = check_facts(answer, state, lex)
                grounding_ok = bool(grounded)
                grounding_reason = why
            else:
                # 未知能力类别: 回落成 n-gram 门槛(见 config.GROUNDING_MIN_DEFAULT)
                ratio = grounding_ratio(answer, source)
                grounding_ok = ratio >= GROUNDING_MIN_DEFAULT
                grounding_reason = (f"3-gram 接地率 {ratio:.3f} "
                                    f"(门槛 {GROUNDING_MIN_DEFAULT})")
            if cap == "D":
                follow_ok = _instruction_follow_ok(parsed, state)

    return {
        "capability": cap,
        "json_valid": json_valid,
        "format_ok": format_ok,
        "grounding_ok": grounding_ok,
        "instruction_follow_ok": follow_ok,
        "format_reason": format_reason,
        "grounding_reason": grounding_reason,
        "state_available": state_available,
    }


def score_samples(samples: List[Dict[str, Any]],
                  preds: List[str]) -> Dict[str, Any]:
    """算总体指标 + 分能力明细。

    总体指标的**分母是"该指标适用的样本数"**, 不是全体样本数:
    - JSON 合法率只对 B/C/D(及未知类别)有意义 —— A 类按提示词输出散文;
    - 指令跟随率只对 D 类有意义(战术指令是否与态势矛盾)。
    分能力明细里不适用的指标记 None(报告里显示成 "-")。
    """
    total = len(samples)
    if total == 0:
        return {"total": 0, "json_valid_rate": 0.0, "format_ok_rate": 0.0,
                "grounding_rate": 0.0, "instruction_follow_rate": 0.0,
                "by_capability": {}}

    lexicon = hero_lexicon()
    totals: Dict[str, int] = {}
    for sample in samples:
        cap = str(sample.get("capability") or "").strip() or "?"
        totals[cap] = totals.get(cap, 0) + 1

    counters: Dict[str, Dict[str, int]] = {}
    for sample, raw in zip(samples, preds):
        cap = str(sample.get("capability") or "").strip() or "?"
        row = counters.setdefault(cap, {
            "json_ok": 0, "json_n": 0, "format_ok": 0, "grounding_ok": 0,
            "follow_ok": 0, "follow_n": 0, "state_available": 0})
        result = score_one(sample, raw, lexicon=lexicon)
        if result["json_valid"] is not None:
            row["json_n"] += 1
            row["json_ok"] += 1 if result["json_valid"] else 0
        row["format_ok"] += 1 if result["format_ok"] else 0
        row["grounding_ok"] += 1 if result["grounding_ok"] else 0
        if result["instruction_follow_ok"] is not None:
            row["follow_n"] += 1
            row["follow_ok"] += 1 if result["instruction_follow_ok"] else 0
        if result["state_available"]:
            row["state_available"] += 1

    by_capability: Dict[str, Dict[str, Any]] = {}
    agg = {"json_ok": 0, "json_n": 0, "format_ok": 0, "grounding_ok": 0,
           "follow_ok": 0, "follow_n": 0}
    for cap in sorted(totals):
        row = counters.get(cap, {})
        count = totals[cap]
        by_capability[cap] = {
            "total": count,
            "json_valid_rate": (_rate(row.get("json_ok", 0), row["json_n"])
                                if row.get("json_n") else None),
            "format_ok_rate": _rate(row.get("format_ok", 0), count),
            "grounding_rate": _rate(row.get("grounding_ok", 0), count),
            "instruction_follow_rate": (_rate(row.get("follow_ok", 0), row["follow_n"])
                                        if row.get("follow_n") else None),
            "state_available": row.get("state_available", 0),
        }
        agg["json_ok"] += row.get("json_ok", 0)
        agg["json_n"] += row.get("json_n", 0)
        agg["format_ok"] += row.get("format_ok", 0)
        agg["grounding_ok"] += row.get("grounding_ok", 0)
        agg["follow_ok"] += row.get("follow_ok", 0)
        agg["follow_n"] += row.get("follow_n", 0)

    return {
        "total": total,
        "json_valid_rate": _rate(agg["json_ok"], agg["json_n"]),
        "format_ok_rate": _rate(agg["format_ok"], total),
        "grounding_rate": _rate(agg["grounding_ok"], total),
        "instruction_follow_rate": _rate(agg["follow_ok"], agg["follow_n"]),
        "by_capability": by_capability,
    }
