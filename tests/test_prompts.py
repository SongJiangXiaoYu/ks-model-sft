import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok import config, prompts


def test_prompt_d_matches_ks_advisor_system_prompt():
    """D 的提示词必须与 KS 现有 advisor 完全一致，否则实时建议与训练分布错位。"""
    ks = config.KS_ROOT / "kingsinsight" / "ai" / "advisor.py"
    src = ks.read_text(encoding="utf-8")
    start = src.index('SYSTEM_PROMPT = """') + len('SYSTEM_PROMPT = """')
    end = src.index('"""', start)
    ks_prompt = src[start:end]
    assert prompts.PROMPT_D.strip() == ks_prompt.strip()


def test_prompt_d_lists_all_valid_actions():
    for action in config.VALID_ACTIONS:
        assert action in prompts.PROMPT_D


def test_prompt_d_specifies_exact_json_shape():
    assert '{"actions": [{"priority": "P1", "action": "动作名", "reason": "一句话理由"}]}' in prompts.PROMPT_D


def test_build_user_prompt_rejects_unknown_capability():
    import pytest
    with pytest.raises(ValueError):
        prompts.build_user_prompt("Z", {})


def test_render_state_block_contains_key_facts():
    state = {
        "camp1": {"kill_num": 3, "gold": 12000},
        "camp2": {"kill_num": 2, "gold": 11000},
        "players": [{"hero_name": "澜", "kill_num": 3, "gold": 9000, "camp": 1}],
    }
    block = prompts.render_state_block(state)
    assert "12000" in block
    assert "澜" in block


def test_capabilities_tuple():
    assert prompts.CAPABILITIES == ("A", "B", "C", "D")


def test_build_user_prompt_d_includes_recent_events():
    payload = {"state": {"camp1": {}, "camp2": {}, "players": []},
               "recent_events": ["12:00 击杀敌方英雄"],
               "action_count": 3}
    user = prompts.build_user_prompt("D", payload)
    assert "12:00" in user
    assert "3" in user


def test_render_state_block_never_renders_literal_none():
    """缺失的字段必须渲染成 0/占位, 绝不能把字面量 "None" 灌进训练 prompt。

    模型会学到 "None" 是合法输出值, 脏文本一旦进数据集就很难洗掉。
    两种真实形状都要覆盖:
      1) 字段直接缺失;
      2) 字段存在但值为 None —— align.py 的 _build_state 就是这个形状
         (它用 p.get(...) 把上游缺失的字段显式写成 None)。
    """
    state = {
        "camp1": {},
        "camp2": {},
        "players": [
            {"hero_name": "澜", "position_desc": "打野", "camp": 1},
            {"hero_name": "澜", "position_desc": "打野", "camp": 1,
             "kill_num": None, "death_num": None, "assist_num": None,
             "gold": None, "hurt_total": None, "be_hurt_total": None,
             "participation_rate": None},
            {"camp": 1},
        ],
    }
    block = prompts.render_state_block(state)
    assert "None" not in block
    assert "输出0 承伤0" in block
    assert "参团率0" in block
    assert "经济0" in block


def test_config_valid_priorities_and_repo_ids():
    """Task 6 用 priority 闭集, Task 10 用带 org 前缀的 ModelScope 仓库 id。"""
    assert config.VALID_PRIORITIES == frozenset({"P1", "P2", "P3"})
    for repo in (config.TEXT_BASE_REPO, config.VISION_BASE_REPO):
        assert repo.startswith("Qwen/")
        assert repo.count("/") == 1
    # 裸名在 ModelScope 会 404, 仓库 id 必须是 org + 模型名
    assert config.TEXT_BASE_REPO == "Qwen/" + config.TEXT_BASE_MODEL
    assert config.VISION_BASE_REPO == "Qwen/" + config.VISION_BASE_MODEL



def test_render_bp_block_splits_camps_and_drops_icons():
    """bp_list 必须按 禁用/选人 x 我方/敌方 拆成四行, 且丢掉 icon URL。

    原始 bp_list 每条都带完整 hero_icon(https://...), 直接 json.dumps 会把 C 类
    prompt 撑到上万字符; 图标地址对判断也没有任何用处。
    """
    state = {"bp_list": [
        {"camp": 1, "is_ban_or_pick": 0, "hero_name": "兰陵王",
         "hero_icon": "https://example.invalid/a.png"},
        {"camp": 2, "is_ban_or_pick": 0, "hero_name": "刀锋宝贝",
         "hero_icon": "https://example.invalid/b.png"},
        {"camp": 1, "is_ban_or_pick": 1, "hero_name": "镜",
         "hero_icon": "https://example.invalid/c.png"},
        {"camp": 2, "is_ban_or_pick": 1, "hero_name": "不知火舞",
         "hero_icon": "https://example.invalid/d.png"},
    ]}
    block = prompts.render_bp_block(state)
    assert "【我方禁用】兰陵王" in block
    assert "【敌方禁用】刀锋宝贝" in block
    assert "【我方已选】镜" in block
    assert "【敌方已选】不知火舞" in block
    assert "http" not in block
    assert "hero_icon" not in block


def test_render_bp_block_keeps_ban_order_and_marks_empty_side():
    """顺序是信息(先手抢谁), 空位要显式写"无"而不是留空让模型自己补。"""
    state = {"bp_list": [
        {"camp": 1, "is_ban_or_pick": 0, "hero_name": "姬小满"},
        {"camp": 1, "is_ban_or_pick": 0, "hero_name": "安奈特"},
    ]}
    block = prompts.render_bp_block(state)
    assert "姬小满 → 安奈特" in block
    assert "【敌方禁用】无" in block
    assert "【我方已选】无" in block


def test_build_user_prompt_c_is_compact_bp_record():
    """C 类 user prompt 必须是紧凑 BP 记录, 不再是整个 payload 的 json.dumps。

    实测: 旧写法下教师会编出本局没有的英雄(公孙离/伽罗), 闸门只认
    state.players + state.bp_list, 整条样本被判"英雄不在本局英雄表"。
    紧凑记录 + PROMPT_C 的范围约束把答案框在本局 BP 之内。
    """
    state = {"bp_list": [
        {"camp": 1, "is_ban_or_pick": 1, "hero_name": "镜",
         "hero_icon": "https://example.invalid/c.png"},
        {"camp": 2, "is_ban_or_pick": 1, "hero_name": "不知火舞",
         "hero_icon": "https://example.invalid/d.png"},
    ]}
    user = prompts.build_user_prompt("C", {"state": state})
    assert "【我方已选】镜" in user
    assert "【敌方已选】不知火舞" in user
    assert "http" not in user
    # 20 条记录的整局 BP 渲染出来也就一百多字符, 不能再回到上万字符
    assert len(user) < 500


def test_prompt_c_forbids_heroes_outside_bp_record():
    """PROMPT_C 必须把答案范围钉死在本局 BP 记录里, 否则幻觉英雄会整条废掉样本。"""
    assert "BP 记录" in prompts.PROMPT_C
    assert "不得写出记录之外的任何英雄" in prompts.PROMPT_C

# --- A 类渲染(2026-11-22): 之前 A 直接 json.dumps 整包, prompt 里塞满 icon URL
# 和 equip_desc_gain 的 <p>/<br> 标签; 教师读不懂就只回一句"定位是打野, 战绩1/0/5",
# 接地率中位数 0.218 被 0.25 的阈值挡掉 70%(211 条只剩 63 条进训练集)。

def _hero_payload():
    return {"state": {
        "hero_name": "王昭君", "position_desc": "中路",
        "summoner_ability": "闪现",
        "summoner_ability_desc": "120秒CD：向指定方向位移一段距离",
        "skills": [{"skill_name": "冰封之心", "skill_icon": "https://x/15200.png"},
                   {"skill_name": "凋零冰晶", "skill_icon": "https://x/15210.png"}],
        "equip_list": [
            {"equip_name": "抵抗之靴", "equip_icon": "https://x/1422.jpg",
             "equip_desc_gain": "<p>+50物理防御<br>+100法术防御</p>"},
            {"equip_name": "咒术典籍", "equip_icon": "https://x/1133.jpg",
             "equip_desc_gain": "<p>+35法术攻击</p>"}],
        "performance": {"kill_num": 0, "death_num": 0, "assist_num": 9, "gold": 6306,
                        "hurt_total": 152719, "mvp_score": 8.7, "participation_rate": 64.2857},
    }}


def test_render_hero_block_strips_html_and_icons():
    from hok.prompts import render_hero_block
    out = render_hero_block(_hero_payload())
    assert "https://" not in out          # icon URL 一律不出现
    assert "<p>" not in out and "<br>" not in out
    assert "抵抗之靴(+50物理防御 +100法术防御)" in out
    assert "冰封之心" in out


def test_render_hero_block_keeps_zero_and_formats_rate_once():
    from hok.prompts import render_hero_block
    out = render_hero_block(_hero_payload())
    assert "击杀0" in out and "死亡0" in out   # 0 也是有效信息, 不能当缺失跳过
    assert "参团率64.3%" in out
    assert "6428.6%" not in out               # 百分数不能再乘一次 100


def test_build_user_prompt_a_is_compact_and_asks_for_intro():
    from hok.prompts import build_user_prompt
    out = build_user_prompt("A", _hero_payload())
    assert out.startswith("【英雄】王昭君")
    assert "请依据以上资料介绍这位英雄" in out
    assert len(out) < 600                      # 旧实现整包 json 是 1956 字符
