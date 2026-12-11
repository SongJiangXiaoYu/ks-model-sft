import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import CAPABILITY_SHARES, Paths
from hok.dataset import (answer_text, balance_by_capability,
                         build_hero_lexicon, check_b_sample, check_c_sample,
                         check_d_sample, check_facts, default_hero_lexicon,
                         fact_violations, grounding_ratio, precision_tolerance,
                         split_by_battle, state_hero_set, to_conversations)

# 在**真实 state** 上必须被拦的编造值(修正轮 5 的 Minor 5)。
#
# 挑法: 数值在任何真实局里都不可能合法。⚠️ "27人头""15KDA"刻意不在其中 ——
# 真实局里确实出现过 27 次击杀与 KDA 15 的玩家, 拦下它们反而是误杀。
_REAL_STATE_FABRICATED = [
    ("我方经济落后88000金币", "88000"),
    ("我方经济领先99000金币", "99000"),
    ("暴君剩余9200血量", "9200"),
    ("我方经济领先4500金币", "4500"),
    ("我方经济领先12000金币", "12000"),
    ("我方经济领先500金币", "500"),
    ("我方参团率达到99%", "99"),
    ("我方KDA高达99", "99"),
    ("击杀数达到40，助攻数99", "99"),
    ("我方已推掉17座防御塔", "17"),
]

_STATE = {"camp1": {}, "camp2": {}, "players": []}

# brief 里那对"改写"句子。实测重合率 0.545 —— 插入一个"并"和一个"敌方"
# 各断掉若干 3-gram。所以断言按实测值写, 不要写成 0.6。
_GROUNDED_ANSWER = "我方经济领先并推掉了防御塔"
_GROUNDED_SOURCE = "我方经济领先，推掉了敌方防御塔"


def _records(n_battles=20, per_battle=5, capability="D"):
    return [{"sample_id": f"b{i}_s{j}", "battle_id": f"b{i}",
             "capability": capability, "input": {}, "target": {}}
            for i in range(n_battles) for j in range(per_battle)]


def _realistic_records(battles=10, d_per_battle=100, a_per_battle=10):
    """真实产出形状 (见 scripts/build_aligned.py):

    每局 D 每帧一条(多)、A 每个出场英雄一条(约 10)、B 与 C 每局各一条。
    默认参数下是 D 1000 / A 100 / B 10 / C 10, 共 1120 条。
    """
    records = []
    for i in range(battles):
        bid = f"b{i}"
        for j in range(d_per_battle):
            records.append({"sample_id": f"{bid}__f_{j}", "battle_id": bid,
                            "capability": "D", "input": {}, "target": {}})
        for j in range(a_per_battle):
            records.append({"sample_id": f"{bid}__A_{j}", "battle_id": bid,
                            "capability": "A", "input": {}, "target": {}})
        for cap in ("B", "C"):
            records.append({"sample_id": f"{bid}__{cap}", "battle_id": bid,
                            "capability": cap, "input": {}, "target": {}})
    return records


def _counts(records):
    counts = {}
    for r in records:
        counts[r["capability"]] = counts.get(r["capability"], 0) + 1
    return counts


def test_grounding_ratio_high_for_grounded_text():
    ratio = grounding_ratio(_GROUNDED_ANSWER, _GROUNDED_SOURCE)
    assert ratio >= 0.5
    assert ratio > grounding_ratio("敌方打野在红区蹲草丛", _GROUNDED_SOURCE)


def test_grounding_ratio_near_copy_is_high():
    """几乎逐字照抄时重合率必须很高。"""
    assert grounding_ratio("我方经济领先推掉了防御塔",
                           "我方经济领先推掉了防御塔") >= 0.9


def test_grounding_ratio_low_for_unrelated_text():
    assert grounding_ratio("敌方打野在红区蹲草丛",
                           "我方经济领先并推掉了防御塔") < 0.6


def test_grounding_ratio_empty_answer_is_zero():
    assert grounding_ratio("", "任意内容") == 0.0


def test_grounding_ratio_empty_source_is_zero():
    assert grounding_ratio("任意内容", "") == 0.0


def test_check_d_sample_rejects_unknown_action():
    ok, reason = check_d_sample(
        {"actions": [{"priority": "P1", "action": "跳舞", "reason": "x"}]}, _STATE)
    assert not ok
    assert "跳舞" in reason


def test_check_d_sample_rejects_unknown_priority():
    """priority 必须落在 {P1, P2, P3} 闭集里, 不能放行 "P0" / "高"。"""
    for bad in ("P0", "高", "p1", None):
        ok, reason = check_d_sample(
            {"actions": [{"priority": bad, "action": "开龙", "reason": "优势"}]},
            _STATE)
        assert not ok, bad
        assert "priority" in reason


def test_check_d_sample_accepts_valid_action():
    ok, _ = check_d_sample(
        {"actions": [{"priority": "P1", "action": "开龙", "reason": "优势"}]}, _STATE)
    assert ok


def test_check_d_sample_requires_actions_list():
    ok, reason = check_d_sample({"foo": 1}, _STATE)
    assert not ok
    assert "actions" in reason


def test_check_d_sample_requires_reason():
    ok, reason = check_d_sample(
        {"actions": [{"priority": "P1", "action": "开龙"}]}, _STATE)
    assert not ok
    assert "reason" in reason


def test_check_c_sample_requires_picks_and_bans():
    ok, reason = check_c_sample({"picks": []})
    assert not ok
    assert "bans" in reason


def test_check_b_sample_requires_all_sections():
    ok, reason = check_b_sample({"highlights": []})
    assert not ok
    assert "mistakes" in reason


def test_split_by_battle_never_leaks_battle_id():
    records = _records()
    train, ev = split_by_battle(records, 0.8)
    train_b = {r["battle_id"] for r in train}
    ev_b = {r["battle_id"] for r in ev}
    assert not (train_b & ev_b)
    assert len(train) + len(ev) == len(records)


def test_split_by_battle_is_deterministic():
    """同一份输入必须分出同一个集合 —— 否则每次跑出来的数据集都不一样。"""
    records = _records()
    train_a, ev_a = split_by_battle(records, 0.8)
    train_b, ev_b = split_by_battle(list(records), 0.8)
    assert [r["sample_id"] for r in train_a] == [r["sample_id"] for r in train_b]
    assert [r["sample_id"] for r in ev_a] == [r["sample_id"] for r in ev_b]


def test_split_by_battle_assignment_does_not_depend_on_record_order():
    """哪一局进 train 只跟 battle_id 有关, 跟记录顺序无关。"""
    records = _records()
    train_a, ev_a = split_by_battle(records, 0.8)
    train_b, ev_b = split_by_battle(list(reversed(records)), 0.8)
    assert {r["battle_id"] for r in train_a} == {r["battle_id"] for r in train_b}
    assert {r["battle_id"] for r in ev_a} == {r["battle_id"] for r in ev_b}


def test_split_by_battle_single_battle_goes_all_to_train():
    """只有一局时不能崩, 也不能硬塞一半给 eval —— 那会把同一局的两半拆开。"""
    records = [{"sample_id": "b1_s1", "battle_id": "b1", "capability": "D",
                "input": {}, "target": {}}]
    train, ev = split_by_battle(records, 0.8)
    assert len(train) == 1
    assert ev == []


def test_split_by_battle_resolves_battle_id_from_input():
    """教师标注记录把整条对齐样本塞在 input 里, battle_id 也在里面。

    上游 label_sample 落盘的字段是 sample_id/capability/input/target/raw,
    顶层没有 battle_id。只认顶层的话整批记录会全进 train, eval 永远是空的。
    """
    records = [{"sample_id": f"b{i}_s1", "capability": "D",
                "input": {"battle_id": f"b{i}", "state": {}}, "target": {}}
               for i in range(10)]
    train, ev = split_by_battle(records, 0.8)
    train_b = {r["input"]["battle_id"] for r in train}
    ev_b = {r["input"]["battle_id"] for r in ev}
    assert not (train_b & ev_b)
    assert train_b and ev_b


def test_split_by_battle_keeps_unidentifiable_records_out_of_eval():
    """认不出 battle_id 的记录不能进 eval —— 无法证明它和 train 不同局。"""
    records = [{"sample_id": "b1_s1", "battle_id": "b1", "capability": "D",
                "input": {}, "target": {}},
               {"sample_id": "x1", "capability": "D", "input": {}, "target": {}}]
    train, ev = split_by_battle(records, 0.8)
    assert all(r["sample_id"] != "x1" for r in ev)
    assert any(r["sample_id"] == "x1" for r in train)


def test_to_conversations_shape():
    records = [{"sample_id": "b1_s1", "capability": "D", "input": {"state": {}},
                "target": {"actions": []}}]
    out = to_conversations(records)
    assert len(out) == 1
    conv = out[0]["conversations"]
    assert conv[0]["from"] == "human"
    assert conv[1]["from"] == "gpt"


def test_to_conversations_builds_prompt_for_capability():
    """human 那一轮必须真的是 D 的提示词, 不能是空串。"""
    records = [{"sample_id": "b1_s1", "capability": "D",
                "input": {"state": {"camp1": {"gold": 12000}}}, "target": {}}]
    human = to_conversations(records)[0]["conversations"][0]["value"]
    assert "12000" in human
    assert "战术指令" in human


def test_to_conversations_serialises_dict_target_as_json_string():
    """LLaMA-Factory 的 assistant 轮必须是字符串, dict 要转 JSON。"""
    records = [{"sample_id": "b1_s1", "capability": "D", "input": {"state": {}},
                "target": {"actions": [{"priority": "P1", "action": "开龙"}]}}]
    gpt = to_conversations(records)[0]["conversations"][1]["value"]
    assert isinstance(gpt, str)
    assert json.loads(gpt)["actions"][0]["action"] == "开龙"


def test_to_conversations_keeps_string_target_as_is():
    records = [{"sample_id": "b1_s1", "capability": "A", "input": {"state": {}},
                "target": "澜是一名打野英雄"}]
    gpt = to_conversations(records)[0]["conversations"][1]["value"]
    assert gpt == "澜是一名打野英雄"


def test_to_conversations_emits_prose_for_capability_a():
    """A 类的 assistant 轮必须是纯散文, 不能是 {"answer": ...} 的 JSON 外壳。

    PROMPT_A 要求直接给中文答案; 序列化成 JSON 等于教模型"回答要带 JSON
    外壳", 推理时会输出 {"answer": ...} 而不是答案本身。
    """
    prose = "澜是一名打野英雄，优先级强。"
    records = [{"sample_id": "b1__A_澜", "capability": "A",
                "input": {"state": {"hero_name": "澜"}},
                "target": {"answer": prose}}]
    gpt = to_conversations(records)[0]["conversations"][1]["value"]
    assert gpt == prose
    assert not gpt.startswith("{")


def test_to_conversations_keeps_json_for_other_capabilities():
    """只有 A 类拆外壳, B/C/D 的 target 本来就是 JSON, 照旧序列化。"""
    records = [{"sample_id": "b1__B", "capability": "B",
                "input": {"state": {}},
                "target": {"highlights": ["推进"], "mistakes": [], "raw": "x"}}]
    gpt = to_conversations(records)[0]["conversations"][1]["value"]
    assert json.loads(gpt)["highlights"] == ["推进"]


def test_to_conversations_skips_record_with_bad_capability():
    """capability 缺失/非法的记录不能把整批构建带崩 —— 跳过它, 其余照常。"""
    records = [
        {"sample_id": "no_cap", "input": {}, "target": {}},
        {"sample_id": "bad_cap", "capability": "X", "input": {}, "target": {}},
        {"sample_id": "b1_s1", "capability": "D", "input": {"state": {}},
         "target": {"actions": []}},
    ]
    out = to_conversations(records)
    assert len(out) == 1
    assert out[0]["sample_id"] == "b1_s1"


def test_answer_text_for_each_capability():
    """A 类取 target["answer"], B/C/D 取 JSON 里所有字符串值(不含骨架)。"""
    assert answer_text({"capability": "A",
                        "target": {"answer": "澜很强"}}) == "澜很强"
    d = answer_text({"capability": "D",
                     "target": {"actions": [{"action": "开龙"}]}})
    assert d == "开龙"
    b = answer_text({"capability": "B", "target": {"highlights": ["推进"]}})
    assert b == "推进"
    c = answer_text({"capability": "C",
                     "target": {"picks": [{"hero": "澜"}], "bans": []}})
    assert c == "澜"


def test_answer_text_excludes_json_skeleton():
    """D 类的答案是 JSON: 骨架(键名/引号/逗号)永远不可能和中文原文重合,
    混进去会把接地率系统性压低 —— 实测真实 D 样本只有 0.14~0.17,
    阈值 0.5 会把 D 类样本全筛光。answer_text 必须只留字符串值。
    """
    target = {"actions": [{"priority": "P1", "action": "开龙", "reason": "经济领先"}]}
    text = answer_text({"capability": "D", "target": target})
    assert "经济领先" in text
    assert "开龙" in text
    for ch in "{}[]\":,":
        assert ch not in text, ch
    assert "priority" not in text


def test_answer_text_is_not_empty_for_non_a_capabilities():
    """D/B/C 的 target 里没有 "answer" 键。

    Task 9 之前一律取 target["answer"], 这三类会全被判成空答案丢掉,
    分能力阈值形同虚设。
    """
    for cap, target in (("D", {"actions": [{"action": "开龙"}]}),
                        ("B", {"highlights": ["推进"]}),
                        ("C", {"picks": [{"hero": "澜"}], "bans": []})):
        assert answer_text({"capability": cap, "target": target}), cap


def test_balance_by_capability_keeps_small_dataset_non_empty():
    """小样本集不能被清空。

    配额是 int(total * share): total<=4 时会截成 0, 整批数据被砍光
    (实测 1->0, 2->0, 3->0, 4->0), 构建脚本会产出一个空数据集且不报错。
    每类至少留 1 条。
    """
    records = [{"sample_id": f"D{i}", "capability": "D", "input": {}, "target": {}}
               for i in range(3)]
    out = balance_by_capability(records)
    assert out, "3 条样本被配比清空了"
    assert 1 <= len(out) <= 3
    single = [{"sample_id": "D0", "capability": "D", "input": {}, "target": {}}]
    assert balance_by_capability(single), "1 条样本被配比清空了"


def test_balance_by_capability_keeps_rare_classes_intact():
    """稀有类一条都不能丢 —— B/C 每局才 1 条, 丢了就没法评测这两类。"""
    records = _realistic_records()
    counts = _counts(balance_by_capability(records))
    assert counts["B"] == 10
    assert counts["C"] == 10
    assert counts["A"] == 100


def test_balance_by_capability_trims_abundant_class_to_target_share():
    """大量类(D 每帧一条)砍到目标份额, 不是砍到"最少的类 × 4"。"""
    records = _realistic_records()
    total = len(records)
    counts = _counts(balance_by_capability(records))
    assert counts["D"] == int(total * CAPABILITY_SHARES["D"]) == 560
    assert counts["D"] < 1000


def test_balance_by_capability_keeps_much_more_than_old_cap_rule():
    """旧的 smallest*4 在这个形状上只剩 100 条(D 40/A 40/B 10/C 10),
    丢掉 91% 的记录, 评测集里每类只剩个位数。新做法必须留住绝大部分。"""
    records = _realistic_records()
    out = balance_by_capability(records)
    assert len(out) == 680
    assert len(out) > 100


def test_balance_by_capability_accepts_custom_shares():
    records = _realistic_records(battles=2, d_per_battle=10, a_per_battle=2)
    out = balance_by_capability(records, shares={"D": 0.25, "A": 0.25,
                                                 "B": 0.25, "C": 0.25})
    counts = _counts(out)
    assert counts["D"] == 7          # int(28 * 0.25)
    assert counts["A"] == 4          # 本来就少, 原样保留
    assert counts["B"] == 2
    assert counts["C"] == 2


def test_balance_by_capability_is_deterministic():
    """配比必须可复现, 否则每次跑出来的数据集都不一样, 实验没法比。"""
    records = _realistic_records(battles=3, d_per_battle=20, a_per_battle=5)
    first = [r["sample_id"] for r in balance_by_capability(records)]
    second = [r["sample_id"] for r in balance_by_capability(list(records))]
    assert first == second

# ------------------------------------------------------------------ 事实一致性检查

# 这份 state 是照着真实 B 类样本的结构写的(见 data/qa_raw.jsonl):
# 两个阵营同名字段 + 玩家列表(带 KDA/参团率)。答案里的每个数字都必须
# 能从它推导出来 —— 推导不出就是教师编的。
_FACT_STATE = {
    "battle_id": "b1",
    "camp1": {"kill_num": 16, "gold": 43844, "kda": 15.75,
              "kill_big_dragon_num": 1, "push_tower_num": 7},
    "camp2": {"kill_num": 4, "gold": 36801, "kda": 0.5625,
              "kill_big_dragon_num": 0, "push_tower_num": 1},
    # 玩家的 kda 字段是**真实样本里就有的**(镜 kda 13 / 不知火舞 kda 0.6)。
    # 之前的内联副本漏了这两个字段, 于是"KDA高达13"在 KDA 量纲里找不到任何
    # 候选 —— 闸门按量纲分桶之后(修正轮 5)这条真实声明会被误杀。
    "players": [
        {"hero_name": "镜", "kill_num": 13, "participation_rate": 44.13,
         "kda": 13},
        {"hero_name": "不知火舞", "kill_num": 3, "participation_rate": 12.0,
         "kda": 0.6},
    ],
}
_FACT_LEXICON = {"镜", "不知火舞", "澜", "后羿"}

# 真实 B 类样本的答案(逐句照抄 data/qa_raw.jsonl 里那条):
# 16/4 是双方击杀数, 84 是 36801/43844 的百分比, 44.13/12 是玩家参团率,
# 13 是玩家击杀数, 1/0.3 是玩家 KDA —— 全部能从 state 推导, 不能误杀。
_REAL_FACT_ANSWER = (
    "AG打野镜表现极其出色，KDA高达13，且输出占比达44.13%。"
    "AG全员参团率极高，通过高频击杀与助攻建立巨大经济优势。"
    "WB全队经济落后严重，总经济仅为AG的84%，缺乏发育支撑。"
    "WB打野与辅助位KDA极低，分别为1与0.3，未能有效应对节奏。"
    "WB中路不知火舞输出占比仅12%，在团战中缺乏有效威胁。"
    "AG在击杀数上以16:4的比分形成压制，导致WB无法进行有效反击。"
)


def test_build_hero_lexicon_collects_heroes_from_all_battles(tmp_path):
    """全局英雄名词表要覆盖所有对局文件, 坏文件跳过不能整批崩掉。"""
    (tmp_path / "b1.json").write_text(
        json.dumps({"battle_player_list": [{"hero_name": "澜"}]}), encoding="utf-8")
    (tmp_path / "b2.json").write_text(
        json.dumps({"bp_list": [{"hero_name": "后羿"}]}), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{ 不是 json", encoding="utf-8")
    assert build_hero_lexicon(tmp_path) == {"澜", "后羿"}


def test_build_hero_lexicon_on_missing_dir_is_empty(tmp_path):
    """对局目录不存在时返回空表, 不能抛异常把整批构建带崩。"""
    assert build_hero_lexicon(tmp_path / "nope") == set()


def test_state_hero_set_collects_players_and_bp_list():
    """本局英雄表 = state.players + state.bp_list 的 hero_name。"""
    state = {"players": [{"hero_name": "镜"}, {"hero_name": "澜"}],
             "bp_list": [{"hero_name": "后羿"}]}
    assert state_hero_set(state) == {"镜", "澜", "后羿"}


def test_state_hero_set_on_state_without_hero_info_is_empty():
    assert state_hero_set({"camp1": {}, "camp2": {}}) == set()


def test_fact_violations_accepts_real_grounded_answer():
    """真实样本必须零误杀 —— 这是闸门换指标的全部意义。

    旧闸门(n-gram 接地率)会把这条的接地率压到 0.02, 100% 筛光;
    事实一致性检查放行它。
    """
    assert fact_violations(_REAL_FACT_ANSWER, _FACT_STATE, _FACT_LEXICON) == []


def test_fact_violations_rejects_fabricated_gold():
    """编造的经济数字必须被拦下。"""
    violations = fact_violations("敌方五人全在，我方经济落后88000金币",
                                 _FACT_STATE, _FACT_LEXICON)
    assert any("88000" in v for v in violations), violations


def test_fact_violations_rejects_fabricated_boss_hp_but_not_countdown():
    """编造的暴君血量要拦下; "倒计时35秒"是计数语境, 不算数据断言。"""
    violations = fact_violations("暴君剩余9200血量，龙坑刷新倒计时35秒",
                                 _FACT_STATE, _FACT_LEXICON)
    assert any("9200" in v for v in violations), violations
    assert not any("35" in v for v in violations), violations


def test_fact_violations_rejects_fabricated_kill_gap():
    """编造的人头数要拦下; 真实存在的"3"不能被误杀。

    修正轮 2 起容差按量级放大(27 -> ±5), 所以这里用一个"没有任何推导值落在
    27±5 内"的 state。
    """
    state = {"camp1": {"kill_num": 16, "gold": 43844, "kda": 15.75},
             "camp2": {"kill_num": 2, "gold": 36801, "kda": 0.5625},
             "players": [{"hero_name": "镜", "kill_num": 13,
                          "participation_rate": 44.13},
                         {"hero_name": "不知火舞", "kill_num": 3}]}
    # "我方击杀数为3"是**队伍口径**: 我方(阵营)杀了 16 个, 说 3 个是编造 ——
    # 量纲分桶 + 口径判定之后(修正轮 5)它必须被拦。
    violations = fact_violations("我方击杀数为3，人头数领先27个", state, set())
    assert any("27" in v for v in violations), violations
    assert any("3" in v for v in violations), violations
    # 但**玩家口径**的"3"是 state 里真实存在的数(不知火舞 kill_num=3), 放行。
    player = fact_violations("不知火舞击杀数为3", state, set())
    assert not any("3" in v for v in player), player


def test_fact_violations_rejects_fabricated_tower_and_gold():
    """编造的经济/防御塔数字要拦下。"""
    violations = fact_violations("我方经济领先4500金币，防御塔已推掉4座",
                                 _FACT_STATE, _FACT_LEXICON)
    assert any("4500" in v for v in violations), violations


def test_fact_violations_accepts_camp_ratio_percentage():
    """两阵营同名字段的比值也要算可推导值 —— "84%"就是这么来的。"""
    violations = fact_violations("WB总经济仅为AG的84%", _FACT_STATE, set())
    assert violations == []


def test_fact_violations_accepts_ratio_of_small_value_as_percent():
    """<=1 的值按百分比形式也算可推导值(0.5625 -> 56.25)。"""
    state = {"camp1": {"kda": 0.5625}, "camp2": {}}
    assert fact_violations("总经济仅为AG的56.25%", state, set()) == []


def test_fact_violations_ignores_counting_context_numbers():
    """纯计数语境(几分钟/几秒/几个人)不是数据断言, 不能拦。"""
    violations = fact_violations("这场团战持续3分钟，双方各5人参与",
                                 _FACT_STATE, _FACT_LEXICON)
    assert violations == []


def test_fact_violations_skips_priority_digits():
    """P1/P2/P3 的优先级数字不是事实陈述。

    ⚠️ 这个 state 里**故意不含 1/2/3** —— 旧 fixture 里有个
    kill_big_dragon_num=1, "P1"里的 1 恰好可溯源, 于是这条断言**无论如何
    都成立**: 变异测试把 hok.dataset._is_priority_digit 改成永远返回 False
    时, 整个测试文件仍然全绿(独立评审 I3)。现在它真的有区分力了。
    """
    state = {"camp1": {"gold": 5000}, "camp2": {}}
    violations = fact_violations("P1 抱团 经济领先5000金币，必须开龙拿优势",
                                 state, _FACT_LEXICON)
    assert violations == []


def test_fact_violations_rejects_hero_not_in_this_battle():
    """全局词表里有、但本局没有的英雄 -> 编造。"""
    violations = fact_violations("敌方澜在草丛埋伏", _FACT_STATE, _FACT_LEXICON)
    assert any("澜" in v for v in violations), violations


def test_fact_violations_accepts_heroes_of_this_battle():
    violations = fact_violations("镜的输出占比很高", _FACT_STATE, _FACT_LEXICON)
    assert violations == []


def test_fact_violations_skips_hero_check_without_local_hero_table():
    """state 里没有英雄表时无从对照 —— 不能把答案里的英雄全判成编造。

    保守做法: 没有对照表就不查英雄接地(否则 B/C/D 的 state 一旦没带
    英雄信息, 样本会被整类误杀)。
    """
    violations = fact_violations("敌方澜在草丛埋伏",
                                 {"camp1": {}, "camp2": {}}, _FACT_LEXICON)
    assert violations == []


def test_check_facts_reports_reason():
    ok, reason = check_facts("我方经济落后88000金币", _FACT_STATE, _FACT_LEXICON)
    assert not ok
    assert "88000" in reason
    ok, reason = check_facts("镜的输出占比很高", _FACT_STATE, _FACT_LEXICON)
    assert ok
    assert reason == ""

# ------------------------------------------- 混合容差与推导集合净化(修正轮 3)
#
# 修正轮 2 引入的两个问题:
#   1. 容差按**被断言数字**的量级放大 -> 编造的 88000 命中了 hurt_total 92078
#      (差 4.6%), 编造防线被打穿;
#   2. 推导集合塞着大原始计数值 -> 任何六位数声明都能在伤害累计值里找到近邻。
#
# 修正轮 3 定案:
#   1. 推导集合剔除 hurt_total / be_hurt_total / hurt_to_hero_total /
#      be_hurt_by_hero_total(教师说的是占比, 不是原始伤害累计值);
#   2. 推导集合补上两营差值 |c1[k]-c2[k]|(教师说的"经济落后近5000"是差值);
#   3. 混合容差: 推导值 |S| <= 100 -> 0.5 精确匹配; |S| > 100 -> max(0.5, 2%)。

# 照抄真实对局的形状: 玩家总经济与被断言数字落在同一量级。
_ROUNDING_STATE = {
    "camp1": {"gold": 34031, "kill_num": 3, "kda": 0.7273},
    "camp2": {"gold": 39391, "kill_num": 11, "kda": 13.3333},
    "players": [
        {"hero_name": "李元芳", "kill_num": 2, "assist_num": 9, "gold": 5044,
         "mvp_score": 12.2, "participation_rate": 66.6667},
        {"hero_name": "澜", "kill_num": 1, "assist_num": 5, "gold": 5932,
         "mvp_score": 9.4, "participation_rate": 78.57},
        {"hero_name": "后羿", "kill_num": 3, "assist_num": 8, "gold": 9990,
         "mvp_score": 10.6, "participation_rate": 68.75},
    ],
}

# 真实 D 样本的 state(逐字段照抄 data/qa_raw.jsonl 里那条)。它的
# be_hurt_total 正好有 92078 —— 修正轮 2 的 88000 就是漏在它身上的。
_FAB_STATE = {
    "camp1": {"kill_num": 13, "assist_num": 40, "death_num": 11, "gold": 61642,
              "kill_big_dragon_num": 1, "push_tower_num": 8,
              "kill_dark_tyrant_num": 2, "kill_tyrant_num": 1, "kda": 4.8182,
              "kill_prophet_dragon_num": 0, "kill_shadow_dragon_num": 1,
              "kill_storm_dragon_king_num": 0},
    "camp2": {"kill_num": 11, "assist_num": 26, "death_num": 13, "gold": 57737,
              "kill_big_dragon_num": 1, "push_tower_num": 6,
              "kill_dark_tyrant_num": 0, "kill_tyrant_num": 1, "kda": 2.8462,
              "kill_prophet_dragon_num": 0, "kill_shadow_dragon_num": 1,
              "kill_storm_dragon_king_num": 0},
    "players": [
        {"hero_name": "洛里昂", "kill_num": 1, "death_num": 2, "assist_num": 7,
         "gold": 8899, "hurt_total": 236814, "be_hurt_total": 68605,
         "mvp_score": 8, "participation_rate": 72.7},
        {"hero_name": "不知火舞", "kill_num": 2, "death_num": 3, "assist_num": 6,
         "gold": 9877, "hurt_total": 191240, "be_hurt_total": 61606,
         "mvp_score": 7.5, "participation_rate": 61.5},
        {"hero_name": "卡芬妮", "kill_num": 3, "death_num": 4, "assist_num": 5,
         "gold": 15642, "hurt_total": 812256, "be_hurt_total": 82717,
         "mvp_score": 10.4, "participation_rate": 72.7},
        {"hero_name": "祖卡", "kill_num": 6, "death_num": 1, "assist_num": 6,
         "gold": 15832, "hurt_total": 771194, "be_hurt_total": 107143,
         "mvp_score": 11, "participation_rate": 92.3},
        {"hero_name": "缇莉", "kill_num": 2, "death_num": 2, "assist_num": 8,
         "gold": 16525, "hurt_total": 979769, "be_hurt_total": 84856,
         "mvp_score": 13, "participation_rate": 76.9},
        {"hero_name": "赞尼尔", "kill_num": 2, "death_num": 2, "assist_num": 9,
         "gold": 9659, "hurt_total": 147686, "be_hurt_total": 97167,
         "mvp_score": 9.9, "participation_rate": 84.6},
        {"hero_name": "莫拉", "kill_num": 7, "death_num": 2, "assist_num": 2,
         "gold": 15211, "hurt_total": 792825, "be_hurt_total": 70974,
         "mvp_score": 13.1, "participation_rate": 81.8},
        {"hero_name": "绯泪", "kill_num": 0, "death_num": 3, "assist_num": 6,
         "gold": 8394, "hurt_total": 118102, "be_hurt_total": 92078,
         "mvp_score": 5.9, "participation_rate": 54.5},
        {"hero_name": "芽芽", "kill_num": 1, "death_num": 3, "assist_num": 11,
         "gold": 9749, "hurt_total": 129198, "be_hurt_total": 63309,
         "mvp_score": 10.4, "participation_rate": 92.3},
        {"hero_name": "明世隐", "kill_num": 0, "death_num": 2, "assist_num": 6,
         "gold": 9591, "hurt_total": 62349, "be_hurt_total": 87903,
         "mvp_score": 8.5, "participation_rate": 54.5},
    ],
}

# 11 个注入的编造值 -> 期望被拦的数字。
_FABRICATED = [
    ("我方经济落后88000金币", "88000"),
    ("敌方五人全在，我方经济领先99000金币", "99000"),
    ("暴君剩余9200血量", "9200"),
    ("我方经济领先4500金币，防御塔已推掉4座", "4500"),
    ("我方击杀数为3，人头数领先27个", "27"),
    ("我方防御塔已推掉17座", "17"),
    ("我方参团率达到99%，KDA高达15", "99"),
    ("我方经济领先12000金币", "12000"),
    ("我方KDA高达99", "99"),
    ("击杀数达到40，助攻数99", "99"),
    ("我方经济领先500金币", "500"),
]


def test_precision_tolerance_is_exact_for_small_derived_values():
    """小数值(|S| <= 100)是精确容差 0.5。"""
    assert precision_tolerance(0) == 0.5
    assert precision_tolerance(0.3) == 0.5
    assert precision_tolerance(27) == 0.5
    assert precision_tolerance(99) == 0.5
    assert precision_tolerance(100) == 0.5


def test_precision_tolerance_is_relative_for_large_derived_values():
    """大数值(|S| > 100)按 2% 给容差。"""
    assert abs(precision_tolerance(101) - 2.02) < 1e-9
    assert abs(precision_tolerance(5000) - 100) < 1e-9
    assert abs(precision_tolerance(10000) - 200) < 1e-9
    assert abs(precision_tolerance(100000) - 2000) < 1e-9


def test_fact_violations_blocks_all_fabricated_values():
    """11 个编造值必须全部被拦下(修正轮 3 的核心验收)。"""
    for text, token in _FABRICATED:
        violations = fact_violations(text, _FAB_STATE, set())
        assert any(token in v for v in violations), (text, violations)


def test_fact_violations_ignores_counting_context_in_fabricated_text():
    """"已拿大龙5条, 暗龙3条"不拦 —— "条"是计数语境, 不是数据断言。"""
    assert fact_violations("我方已拿大龙5条，暗龙3条", _FAB_STATE, set()) == []


def test_fact_violations_ignores_raw_damage_totals():
    """大原始计数值不参与溯源。

    修正轮 2 的根因就在这: 推导集合里有 be_hurt_total 92078, 编造的 88000
    命中了它(差 4.6% < 当时的 5% 容差), 编造防线被打穿。这类字段现在被剔除,
    原始累计值本身也不再算可溯源值(教师不会原样引用它们)。
    """
    assert any(p["be_hurt_total"] == 92078 for p in _FAB_STATE["players"])
    violations = fact_violations("我方经济落后88000金币", _FAB_STATE, set())
    assert any("88000" in v for v in violations), violations
    raw = fact_violations("累计伤害达到92078点", _FAB_STATE, set())
    assert any("92078" in v for v in raw), raw


def test_fact_violations_accepts_camp_difference():
    """两营差值进推导集合 —— 教师说的"经济落后近5000"说的是差值, 不是某一方总额。

    注意边界: 四舍五入的写法("近5000")在 2% 容差下**不能**由差值 5360 直接
    兜住(差 360 > 容差 107); 真实样本是靠玩家总经济 5044 命中的。
    """
    state = {"camp1": {"gold": 34031}, "camp2": {"gold": 39391}}   # 差 5360
    assert fact_violations("两营经济差为5360金币", state, set()) == []


def test_fact_violations_accepts_rounded_economy_gap():
    """"经济落后近5000"是四舍五入后的近似值, 必须放行。"""
    assert fact_violations("WB经济落后近5000", _ROUNDING_STATE, set()) == []


def test_fact_violations_accepts_rounded_economy_lead():
    assert fact_violations("AG经济领先近6000", _ROUNDING_STATE, set()) == []


def test_fact_violations_accepts_rounded_ten_thousand():
    """"约1万"(中文写法)与"约10000"(数字写法)都要放行。"""
    assert fact_violations("AG超玩会经济落后约1万", _ROUNDING_STATE, set()) == []
    assert fact_violations("AG超玩会经济落后约10000", _ROUNDING_STATE, set()) == []


def test_fact_violations_uses_exact_tolerance_for_small_values():
    """小数值(|S| <= 100)精确匹配: 30 与 28 相差 2, 判成编造。

    修正轮 2 用的是"按被断言数字的量级给容差", 30 会被放到 ±5; 混合容差
    按**推导值**分段, 28 属于小数值 -> 回到 ±0.5。
    """
    state = {"camp1": {"gold": 28}, "camp2": {}}
    violations = fact_violations("我方经济领先30金币", state, set())
    assert any("30" in v for v in violations), violations


def test_fact_violations_uses_relative_tolerance_for_large_values():
    """大数值(|S| > 100)按 2% 给容差: 4950 与 5000 差 50, 放行。"""
    state = {"camp1": {"gold": 5000}, "camp2": {}}
    assert fact_violations("我方经济领先4950金币", state, set()) == []
    violations = fact_violations("我方经济领先4800金币", state, set())
    assert any("4800" in v for v in violations), violations


def test_fact_violations_does_not_match_nearby_participation_rate():
    """小数值精确匹配: "KDA高达99"不能命中参团率 100(差 1 > 0.5)。

    纯相对容差会让它漏过(1% < 2%), 这正是混合容差要分段的第二个原因。
    """
    state = {"camp1": {"participation_rate": 100}, "camp2": {}}
    violations = fact_violations("我方KDA高达99", state, set())
    assert any("99" in v for v in violations), violations


def test_fact_violations_blocks_small_number_near_a_ratio():
    """修正轮 3 修掉了修正轮 2 的放宽: 两营击杀比 25 不再能兜住"人头数领先27"。"""
    state = {"camp1": {"kill_num": 16}, "camp2": {"kill_num": 4}}
    violations = fact_violations("人头数领先27个", state, set())
    assert any("27" in v for v in violations), violations


def test_fact_violations_keeps_small_values_strict_at_half():
    """小数同样是 0.5 精确容差。

    "KDA仅0.31"在 KDA=0.3 的数据上**放行**是有意的(教师写 0.31 是合理的
    四舍五入); 与 0.9(差 0.59 > 0.5)才判成编造。
    """
    close = {"camp1": {"kda": 0.3}, "camp2": {}}
    assert fact_violations("总KDA仅0.31", close, set()) == []
    far = {"camp1": {"kda": 0.9}, "camp2": {}}
    violations = fact_violations("总KDA仅0.31", far, set())
    assert any("0.31" in v for v in violations), violations

# ------------------------------------------------------ 「万」单位换算(修正轮 4)
#
# 教师会用「万」报数: "总伤害达16.7万" = 167000。闸门解析出的数字是 16.7,
# 直接去 state 里查无此值 —— 这是**单位表述**问题, 不是编造。
#
# 「万」是**倍率**不是计数单位(与「条/个/名/人/路/分钟」不同), 所以必须
# ×10000 换算后照常校验, 不能像计数语境那样跳过。
#
# 下面的 state 照抄真实样本 1863778840_100_1701938142__B 的形状:
# 黄忠总伤害 167810(教师写 16.7万), 队伍经济 17126 / 25324(教师写 1.7万/2.5万)。
_WAN_STATE = {
    "camp1": {"kill_num": 4, "assist_num": 5, "death_num": 15, "gold": 17126,
              "push_tower_num": 0, "kda": 0.6},
    "camp2": {"kill_num": 15, "assist_num": 18, "death_num": 4, "gold": 25324,
              "push_tower_num": 3, "kda": 8.25},
    "players": [
        {"hero_name": "黄忠", "camp": 2, "kill_num": 1, "gold": 11726,
         "hurt_total": 167810, "be_hurt_total": 23365,
         "participation_rate": 85.4, "kda": 8.5},
        {"hero_name": "孙策", "camp": 2, "kill_num": 6, "gold": 15211,
         "hurt_total": 244458, "be_hurt_total": 31675,
         "participation_rate": 81.8, "kda": 13.1},
    ],
}


def test_fact_violations_accepts_wan_unit_damage():
    """"总伤害达16.7万" = 167000, 命中黄忠的原始总伤害 167810(2% 容差内)。"""
    assert fact_violations(
        "RW侠黄忠在发育路提供极高爆发，总伤害达16.7万，输出核心地位稳固。",
        _WAN_STATE, set()) == []


def test_fact_violations_still_blocks_unmatched_wan_value():
    """换算后与任何真实值都对不上的「万」声明仍然要拦。"""
    violations = fact_violations("总伤害达99.9万", _WAN_STATE, set())
    assert any("99.9" in v for v in violations), violations


def test_fact_violations_accepts_wan_unit_for_economy():
    """"总经济仅1.7万" = 17000, 命中队伍经济 17126。"""
    assert fact_violations(
        "泰国HD全员经济落后，总经济仅1.7万，与RW侠2.5万差距巨大。",
        _WAN_STATE, set()) == []


def test_fact_violations_keeps_raw_damage_totals_out_of_plain_claims():
    """原始伤害累计值只对「万」断言开放 —— 普通数字够不着它。

    这是拦下编造 88000 的关键(修正轮 3): hurt_total / be_hurt_total 一旦
    回到主推导集合, 六位数声明就能在伤害值里找到近邻。
    """
    violations = fact_violations("累计伤害达到167810点", _WAN_STATE, set())
    assert any("167810" in v for v in violations), violations


def test_fact_violations_wan_unit_does_not_reopen_fabricated_values():
    """加了「万」换算之后, 11 个编造值仍然全部被拦。"""
    for text, token in _FABRICATED:
        violations = fact_violations(text, _FAB_STATE, set())
        assert any(token in v for v in violations), (text, violations)


# ---------------------------------------------------- 修正轮 5（2026-11-18）
#
# 独立评审判定 Changes Requested: 前四轮的验收全部建立在**单一手写内联 state
# 副本**上, 真实数据上有 5 个编造值能放行 —— 测试 311 个用例全绿, 验收却不
# 成立。本轮把验收改成"在全部真实 state 上"跑矩阵, 并补上真实数据回归。


def test_clause_split_keeps_countdown_out_of_data_context():
    """分句必须真的切开 —— 否则"倒计时35秒"会被上一句的"血量"带偏。

    变异测试把 hok.dataset._CLAUSE_BREAKS 置空(等于禁用分句)时, 整个测试
    文件仍然全绿(独立评审 I4: 分句逻辑零覆盖)。现在这条测试真的有区分力:
    分句失效时"35"会跟着"血量"变成数据断言, 断言随即失败。
    """
    state = {"camp1": {"gold": 5000}, "camp2": {}}
    violations = fact_violations("暴君剩余9200血量，龙坑刷新倒计时35秒",
                                 state, set())
    assert any("9200" in v for v in violations), violations
    assert not any("35" in v for v in violations), violations


def test_wan_path_uses_tight_tolerance():
    """「万」写法的容差收紧到 0.5%(保底 1000) —— 修正轮 5 的 C1。

    真实写法"总伤害达16.7万"(167000 vs 167810, 差 810)必须放行;
    "总伤害达99.9万"(999000 vs 979769, 差 19231)必须拦下 ——
    旧的 2% 容差(19595)会让它溜过去(真实 state 上 14/23 放行)。
    """
    state = {"camp1": {"gold": 5000}, "camp2": {},
             "players": [{"hero_name": "黄忠", "hurt_total": 167810},
                         {"hero_name": "缇莉", "hurt_total": 979769}]}
    assert fact_violations("总伤害达16.7万", state, set()) == []
    violations = fact_violations("总伤害达99.9万", state, set())
    assert any("99.9" in v for v in violations), violations


def test_data_assertion_checks_the_whole_clause():
    """数据语境词在计数单位**之后**也算数据断言 —— 修正轮 5 的 C2。

    "我方已推掉17座防御塔"里"防御塔"在"17座"后面, 旧实现只查数字**前面**,
    整条断言被跳过 —— 24 个真实 state 上 24/24 放行。
    """
    state = {"camp1": {"push_tower_num": 8, "gold": 5000},
             "camp2": {"push_tower_num": 6}}
    for text in ("我方已推掉17座防御塔", "我方防御塔已推掉17座",
                 "我方拿下17个人头"):
        violations = fact_violations(text, state, set())
        assert any("17" in v for v in violations), (text, violations)


def test_fabricated_count_does_not_match_percentage_values():
    """编造的人头数不能命中参团率 —— 量纲分桶(修正轮 5 的 C3)。

    旧实现把"人头数"(计数)和"参团率"(百分比)放进同一个推导集合, 于是编造的
    27 命中参团率 26.79 被放行(真实 state 上 12/12 放行)。
    """
    state = {"camp1": {"kill_num": 13, "gold": 5000},
             "camp2": {"kill_num": 11},
             "players": [{"hero_name": "镜", "participation_rate": 26.79,
                          "kill_num": 3}]}
    violations = fact_violations("我方拿下27个人头", state, set())
    assert any("27" in v for v in violations), violations
    # 真实的那条参团率仍然放行
    assert fact_violations("镜参团率达26.79%", state, set()) == []


def test_hero_names_need_word_boundary():
    """装备名/普通词不能被当成提到英雄 —— 修正轮 5 的 I1。

    "守护者之铠"命中英雄"铠"、"镜头"命中英雄"镜"、"曜龙烛兆"命中英雄"曜"
    —— 装备名/皮肤名里含英雄名是必然的, 而真实教师输出里已经出现过
    "守护者之铠"(A 类样本的装备清单)。
    """
    state = {"camp1": {"gold": 5000}, "camp2": {},
             "players": [{"hero_name": "后羿", "kill_num": 1}]}
    lexicon = {"铠", "镜", "曜", "澜"}
    for text in ("对方打野出了守护者之铠，团战前先做视野",
                 "镜头拉远后可以看到对方打野在绕后",
                 "曜龙烛兆的特效很好看"):
        violations = fact_violations(text, state, lexicon)
        assert not any(v.startswith("英雄") for v in violations), (text, violations)
    # 但正常提到英雄仍然必须命中(否则这条规则形同虚设)
    violations = fact_violations("敌方澜在草丛埋伏", state, lexicon)
    assert any("澜" in v for v in violations), violations


def test_identifiers_are_not_traceable_values():
    """hero_id / position 不是对局数值 —— 修正轮 5 的 I2。

    C 类样本的 state 只有 bp_list, 旧实现把 hero_id(153~656)收进推导集合,
    于是"我方经济领先500金币"命中 hero_id 508 被放行。
    """
    state = {"bp_list": [{"camp": 1, "is_ban_or_pick": 0, "hero_id": 508,
                          "hero_name": "后羿", "position": 0}]}
    violations = fact_violations("我方经济领先500金币", state, set())
    assert any("500" in v for v in violations), violations


def test_team_scope_uses_camp_values_for_team_wording():
    """"我方/全队"说的是**队伍**的量, 不能拿玩家的值去兜。

    "我方KDA高达15"在队伍 KDA 最高只有 4.9 的局里必须被拦 —— 拿某个玩家的
    KDA 15 去兜它就是量纲混用。
    """
    state = {"camp1": {"kda": 4.9, "gold": 5000}, "camp2": {"kda": 2.2},
             "players": [{"hero_name": "镜", "kda": 15, "kill_num": 3}]}
    violations = fact_violations("我方KDA高达15", state, set())
    assert any("15" in v for v in violations), violations
    # 提到英雄名 -> 玩家口径 -> 放行
    assert fact_violations("镜KDA高达15", state, set()) == []


def test_duration_number_is_not_a_data_claim():
    """「13分钟」是时长, 不是金额断言(修正轮 6)。

    真实 B 类输出"在13分钟内建立起巨大的经济差"被误杀: 分句里有"经济",
    13 被归到金额桶, 拿 13 去比 4 万级经济永远失败。该局 game_duration
    正是 13:35, 老师的数字完全正确。
    """
    state = {"camp1": {"gold": 47833, "kda": 4.2},
             "camp2": {"gold": 34341, "kda": 2.1},
             "players": [{"hero_name": "缇莉", "gold": 14315, "kda": 6}]}
    assert fact_violations("在13分钟内建立起巨大的经济差", state, {"缇莉"}) == []
    assert fact_violations("我方在13分钟内建立起巨大的经济差", state, {"缇莉"}) == []


def test_answer_text_join_keeps_clause_scopes_separate():
    """拼接 B/C/D 字段时不能让前一条的口径词污染后一条(修正轮 6)。

    曾经用空格拼: "…并斩获MVP 我方整体经济领先约4600" 里 KDA 8.5 因为同句
    出现了"我方", 被判成队伍口径, 而队伍 KDA 只有 6.8/1.6 —— 真实值被误杀。
    改用分号拼接后, 两条 highlight 各按自己的口径判定。
    """
    state = {"camp1": {"kda": 6.8, "gold": 71051},
             "camp2": {"kda": 1.6, "gold": 66412},
             "players": [{"hero_name": "卡芬妮", "kda": 8.5, "gold": 15000}]}
    record = {"capability": "B",
              "target": {"highlights": ["发育路卡芬妮表现极其出色，KDA高达8.5并斩获MVP",
                                        "我方整体经济领先约4600"]}}
    text = answer_text(record)
    assert "；" in text
    assert fact_violations(text, state, {"卡芬妮"}) == []


# ---- 真实数据回归（修正轮 5 的 Minor 5） ----
#
# 前四轮的验收全在手写内联副本上, 真实数据的行为一条测试都没有 ——
# 这正是 C1~C3 能"测试全绿但验收不成立"的根因。


def _real_bcd_records():
    """读 data/qa_raw.jsonl 里的真实 B/C/D 记录。

    文件不存在(或者还没有 B/C/D 记录)时返回空列表, 由调用方 skip ——
    教师标注进程会持续往这个文件里追加, 测试不能因为数据缺失而红。
    """
    path = Paths.QA_RAW
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("capability") in ("B", "C", "D"):
            out.append(record)
    return out


def _real_states():
    """真实 B/C/D 记录里的**不同** state 列表。"""
    states = []
    seen = set()
    for record in _real_bcd_records():
        state = (record.get("input") or {}).get("state") or {}
        key = json.dumps(state, sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        states.append(state)
    return states


def test_real_bcd_samples_have_zero_false_positives():
    """真实 B/C/D 样本 0 误杀(修正轮 5 的 Minor 5)。

    闸门的主要风险是**误杀合法输出**, 真实语料必须一条都不能被筛掉。
    """
    records = _real_bcd_records()
    if not records:
        pytest.skip("没有真实 B/C/D 标注数据")
    lexicon = default_hero_lexicon()
    for record in records:
        state = (record.get("input") or {}).get("state") or {}
        violations = fact_violations(answer_text(record), state, lexicon)
        assert violations == [], (record.get("sample_id"), violations)


def test_real_states_block_fabricated_values():
    """在**多个真实 state** 上, 编造值必须全部被拦(修正轮 5 的 Minor 5)。

    至少 5 个不同的真实 state。矩阵里挑的都是"任何真实局都不可能合法"的
    值: 88000/99000 金币远超队伍经济, 9200 血量在 state 里根本没有血量
    字段, 4500/12000/500 经济与真实经济量级不符, 99 参团率/KDA/助攻超出
    任何真实值, 17 座防御塔超过一局的推塔数上限。

    ⚠️ "27人头""15KDA"**不在这份矩阵里**: 真实局里确实出现过 27 次击杀与
    KDA 15 的玩家, 拦下它们反而是误杀 —— 它们的实际拦截率写在报告里。
    """
    states = _real_states()
    if not states:
        pytest.skip("没有真实 B/C/D 标注数据")
    assert len(states) >= 5, f"真实 state 太少({len(states)}), 矩阵没有意义"
    lexicon = default_hero_lexicon()
    for text, token in _REAL_STATE_FABRICATED:
        for state in states:
            violations = fact_violations(text, state, lexicon)
            assert any(token in v for v in violations), (text, token, violations)


def test_real_states_block_wan_fabrications():
    """「万」写法的编造值在真实 state 上必须被拦, 真实值必须放行。

    "总伤害达16.7万"只在**它确实是真实值**的那一局放行 —— 别的局里
    16.7 万同样对不上, 必须拦下。
    """
    states = _real_states()
    if not states:
        pytest.skip("没有真实 B/C/D 标注数据")
    lexicon = default_hero_lexicon()
    for state in states:
        violations = fact_violations("总伤害达99.9万", state, lexicon)
        assert any("99.9" in v for v in violations), violations
    # 真实值: 命中真实 hurt_total 的那一局必须放行
    allowed = [s for s in states
               if not fact_violations("总伤害达16.7万", s, lexicon)]
    assert allowed, "没有任何一局能放行真实写法'总伤害达16.7万'"
