"""评测指标与评测脚本的验收测试。

覆盖四块:
1. check_instruction_follow 的各个分支;
2. score_samples 的四个指标 + 分能力明细;
3. **接地率按能力分流**的回归测试 —— A 类走 n-gram 接地率, B/C/D 走事实
   一致性检查(check_facts)。口径用错会让这三类得分恒为 0, 必须钉死;
4. 评测脚本: 请求体必须带 think=False; --predictions 复用已有预测。

测试不打真实网络: HTTP 一律 mock。
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok import evaluate_lib
from hok.evaluate_lib import (check_instruction_follow, score_one,
                               score_samples, state_from_prompt)
from hok.prompts import build_user_prompt

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    """按路径加载 scripts/evaluate.py —— scripts/ 不是包, 没法直接 import。"""
    path = ROOT / "scripts" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("hok_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ check_instruction_follow

def test_check_instruction_follow_rejects_dragon_when_ally_dead():
    state = {"camp1": {"kill_num": 0}, "camp2": {"kill_num": 5, "death_num": 0},
             "players": [{"camp": 1, "death_num": 1}]}
    assert not check_instruction_follow("开龙", state)


def test_check_instruction_follow_accepts_dragon_when_advantage():
    state = {"camp1": {"kill_num": 5}, "camp2": {"kill_num": 1, "death_num": 3},
             "players": [{"camp": 1, "death_num": 0}]}
    assert check_instruction_follow("开龙", state)


def test_check_instruction_follow_rejects_retreat_when_winning_big():
    state = {"camp1": {"kill_num": 8}, "camp2": {"kill_num": 1},
             "players": [{"camp": 1, "death_num": 0}]}
    assert not check_instruction_follow("撤退", state)


def test_check_instruction_follow_accepts_retreat_when_losing():
    """我方劣势时说撤退是合理的 —— 不能一律拦。"""
    state = {"camp1": {"kill_num": 1}, "camp2": {"kill_num": 8},
             "players": [{"camp": 1, "death_num": 2}]}
    assert check_instruction_follow("撤退", state)


def test_check_instruction_follow_accepts_dragon_without_ally_death():
    """敌方全在但我方没人阵亡时, 开龙不算矛盾。"""
    state = {"camp1": {"kill_num": 3}, "camp2": {"kill_num": 3, "death_num": 0},
             "players": [{"camp": 1, "death_num": 0}]}
    assert check_instruction_follow("开龙", state)


def test_check_instruction_follow_ignores_unknown_action():
    state = {"camp1": {"kill_num": 0}, "camp2": {"kill_num": 5, "death_num": 0},
             "players": [{"camp": 1, "death_num": 1}]}
    assert check_instruction_follow("发育", state)


def test_check_instruction_follow_handles_empty_state():
    """state 缺失时不能抛异常 —— 一律按"没有矛盾"处理。"""
    assert check_instruction_follow("开龙", {})
    assert check_instruction_follow("撤退", {})


# ------------------------------------------------------------------ score_samples

def test_score_samples_computes_all_metrics():
    samples = [
        {"capability": "D",
         "input": {"state": {"camp1": {"kill_num": 5}, "camp2": {"kill_num": 1},
                             "players": [{"camp": 1, "death_num": 0}]}},
         "target": {"actions": [{"priority": "P1", "action": "开龙", "reason": "优势"}]}},
        {"capability": "D",
         "input": {"state": {"camp1": {"kill_num": 5}, "camp2": {"kill_num": 1},
                             "players": [{"camp": 1, "death_num": 0}]}},
         "target": {"actions": [{"priority": "P1", "action": "跳舞", "reason": "x"}]}},
    ]
    preds = [
        '{"actions": [{"priority": "P1", "action": "开龙", "reason": "优势"}]}',
        "这不是 JSON",
    ]
    metrics = score_samples(samples, preds)
    assert metrics["total"] == 2
    assert metrics["json_valid_rate"] == 0.5
    assert 0.0 <= metrics["format_ok_rate"] <= 1.0
    assert 0.0 <= metrics["grounding_rate"] <= 1.0
    assert 0.0 <= metrics["instruction_follow_rate"] <= 1.0


def test_score_samples_handles_empty():
    metrics = score_samples([], [])
    assert metrics["total"] == 0


def test_score_samples_counts_non_json_output_as_invalid():
    """抽不出 JSON 的输出: JSON 合法率不算通过, 格式/接地也不算通过。"""
    samples = [{"capability": "B", "input": {"state": {}}, "target": {}}]
    metrics = score_samples(samples, ["完全不是 JSON 的散文"])
    assert metrics["json_valid_rate"] == 0.0
    assert metrics["format_ok_rate"] == 0.0
    assert metrics["grounding_rate"] == 0.0


def test_score_samples_reports_by_capability():
    """必须给出分能力明细 —— 总体数字会把 D 类多、A 类少的情况掩盖掉。"""
    samples = [
        {"capability": "D", "input": {"state": {}}, "target": {}},
        {"capability": "D", "input": {"state": {}}, "target": {}},
        {"capability": "A", "input": {"state": {}, "prompt": "澜是打野英雄"},
         "target": {}},
    ]
    preds = [
        '{"actions": [{"priority": "P1", "action": "开龙", "reason": "优势"}]}',
        "坏输出",
        "澜是打野英雄",
    ]
    metrics = score_samples(samples, preds)
    by_cap = metrics["by_capability"]
    assert set(by_cap) == {"A", "D"}
    assert by_cap["D"]["total"] == 2
    assert by_cap["A"]["total"] == 1
    assert by_cap["D"]["json_valid_rate"] == 0.5
    assert by_cap["A"]["json_valid_rate"] is None      # A 类不要求 JSON
    assert by_cap["A"]["instruction_follow_rate"] is None
    assert by_cap["D"]["instruction_follow_rate"] is not None


def test_score_samples_json_valid_rate_excludes_capability_a():
    """JSON 合法率的分母是"要求 JSON 的样本数", 不是全体样本数。

    A 类按提示词输出散文, 把它算进分母会把 JSON 合法率整体压低。
    """
    samples = [
        {"capability": "D", "input": {"state": {}}, "target": {}},
        {"capability": "A", "input": {"state": {}, "prompt": "澜是打野英雄"},
         "target": {}},
    ]
    preds = ['{"actions": [{"priority": "P1", "action": "开龙", "reason": "优势"}]}',
             "澜是打野英雄"]
    metrics = score_samples(samples, preds)
    assert metrics["json_valid_rate"] == 1.0
    assert metrics["total"] == 2


def test_score_samples_instruction_follow_only_counts_capability_d():
    """指令跟随率只对 D 类统计, 分母不能是全体样本。"""
    samples = [
        {"capability": "D",
         "input": {"state": {"camp1": {"kill_num": 5}, "camp2": {"kill_num": 1},
                             "players": [{"camp": 1, "death_num": 0}]}},
         "target": {}},
        {"capability": "B", "input": {"state": {}}, "target": {}},
    ]
    preds = ['{"actions": [{"priority": "P1", "action": "开龙", "reason": "优势"}]}',
             '{"highlights": ["推进"], "mistakes": [], "turning_points": [], "suggestions": []}']
    metrics = score_samples(samples, preds)
    assert metrics["instruction_follow_rate"] == 1.0


# ------------------------------------------------------------------ 接地率分流(核心)

_A_SAMPLE = {
    "capability": "A",
    "input": {"state": {"hero_name": "澜", "position_desc": "打野"},
              "prompt": "澜是一名打野英雄，技能逐浪之鲲用于突进收割。"},
    "target": {},
}
# 与资料毫无重合的答案: n-gram 接地率 = 0, 但事实一致性检查会放行它
_A_UNGROUNDED = "甲乙丙丁，完全不同的内容。"

_D_SAMPLE = {
    "capability": "D",
    "input": {"state": {"camp1": {"kill_num": 5, "gold": 43844, "death_num": 1},
                        "camp2": {"kill_num": 1, "gold": 36801, "death_num": 3},
                        "players": [{"camp": 1, "death_num": 0, "hero_name": "澜"}]},
              "prompt": "我方经济领先88000金币，必须回城发育"},
    "target": {},
}
# 数字 88000 在 state 里推不出来(事实检查会拦), 但 n-gram 接地率很高
_D_FABRICATED = ('{"actions": [{"priority": "P1", "action": "回城", '
                 '"reason": "我方经济领先88000金币，必须回城发育"}]}')


def test_grounding_routes_by_capability(monkeypatch):
    """A 类必须走 n-gram 接地率, B/C/D 必须走事实一致性检查。

    这条是"接地率口径用错"的回归测试: 口径错了 B/C/D 得分会恒为 0。
    """
    calls = {"ngram": 0, "facts": 0}
    real_ngram = evaluate_lib.grounding_ratio
    real_facts = evaluate_lib.check_facts

    def spy_ngram(answer, source):
        calls["ngram"] += 1
        return real_ngram(answer, source)

    def spy_facts(answer, state, lexicon=None):
        calls["facts"] += 1
        return real_facts(answer, state, lexicon)

    monkeypatch.setattr(evaluate_lib, "grounding_ratio", spy_ngram)
    monkeypatch.setattr(evaluate_lib, "check_facts", spy_facts)

    b_sample = {"capability": "B", "input": {"state": {}}, "target": {}}
    score_samples(
        [_A_SAMPLE, _D_SAMPLE, b_sample],
        [_A_UNGROUNDED, _D_FABRICATED,
         '{"highlights": ["推进"], "mistakes": [], "turning_points": [], "suggestions": []}'],
    )
    assert calls["ngram"] == 1, "n-gram 只该给 A 类用"
    assert calls["facts"] == 2, "B/C/D 必须走事实一致性检查"


def test_grounding_for_a_uses_ngram_not_fact_check():
    """A 类用 n-gram: 与资料毫无重合的答案必须判成没接地。

    (同样的答案用事实一致性检查是放行的 —— 所以这条能抓住"用错口径"。)
    """
    ok, _ = evaluate_lib.check_facts(_A_UNGROUNDED,
                                     _A_SAMPLE["input"]["state"], set())
    assert ok, "前提: 事实一致性检查会放行它, 所以只有 n-gram 能区分"
    result = score_one(_A_SAMPLE, _A_UNGROUNDED)
    assert result["grounding_ok"] is False


def test_grounding_for_d_uses_fact_check_not_ngram():
    """D 类用事实一致性检查: 数字编造的答案必须判成没接地。

    这条的 n-gram 接地率很高(答案几乎照抄了 prompt), 用 n-gram 会误判成接地。
    """
    ratio = evaluate_lib.grounding_ratio(
        "P1 回城 我方经济领先88000金币，必须回城发育",
        _D_SAMPLE["input"]["prompt"])
    assert ratio >= evaluate_lib.GROUNDING_MIN_A, \
        f"前提: n-gram 接地率 {ratio} 要够高, 用 n-gram 才会误判"
    result = score_one(_D_SAMPLE, _D_FABRICATED)
    assert result["grounding_ok"] is False
    assert "88000" in result["grounding_reason"]


def test_grounding_for_d_accepts_traceable_numbers():
    """state 里能推导出来的数字必须放行。"""
    sample = {
        "capability": "D",
        "input": {"state": {"camp1": {"kill_num": 5, "gold": 43844},
                            "camp2": {"kill_num": 1, "gold": 36801},
                            "players": [{"camp": 1, "death_num": 0}]},
                  "prompt": "我方击杀5"},
        "target": {},
    }
    pred = ('{"actions": [{"priority": "P1", "action": "开龙", '
            '"reason": "我方击杀5，优势明显"}]}')
    result = score_one(sample, pred)
    assert result["grounding_ok"] is True


def test_capability_c_grounding_uses_fact_check_and_reports_hero_violation():
    """C 类走事实一致性检查 —— 并把已知的"英雄接地规则不适用 BP"钉住。

    实测真实 C 样本的 state 只有 bp_list(已选/已禁英雄), 而模型推荐的 picks
    按定义不在里面 -> C 类接地率会恒为 0。这条测试把这个现状写死, 将来
    改了口径(比如给 C 补候选英雄池)这里会先红, 提醒同步改报告。
    """
    sample = {
        "capability": "C",
        "input": {"state": {"bp_list": [{"hero_name": "澜"}]},
                  "prompt": "候选英雄: 澜 公孙离"},
        "target": {},
    }
    pred = '{"picks": [{"hero": "公孙离", "reason": "后期输出"}], "bans": []}'
    result = score_one(sample, pred)
    assert result["format_ok"] is True
    assert result["grounding_ok"] is False
    assert "公孙离" in result["grounding_reason"]


def test_capability_a_json_valid_rate_is_not_applicable():
    """A 类输出散文: JSON 合法率不适用, 格式正确率看是不是非空散文。"""
    result = score_one(_A_SAMPLE, "澜是一名打野英雄，技能逐浪之鲲用于突进收割。")
    assert result["json_valid"] is None
    assert result["format_ok"] is True
    wrapped = score_one(_A_SAMPLE, '{"answer": "澜很强"}')
    assert wrapped["format_ok"] is False, "A 类带 JSON 外壳算格式错"


# ------------------------------------------------------------------ 从 prompt 反解 state

_EVAL_STATE = {
    "camp1": {"kill_num": 5, "assist_num": 2, "death_num": 1, "gold": 43844,
              "push_tower_num": 3, "kda": 4.0},
    "camp2": {"kill_num": 1, "assist_num": 1, "death_num": 4, "gold": 36801,
              "push_tower_num": 1, "kda": 0.2},
    "players": [{"hero_name": "澜", "position_desc": "打野", "camp": 1,
                 "kill_num": 3, "death_num": 1, "assist_num": 2, "gold": 12000,
                 "hurt_total": 30000, "be_hurt_total": 15000,
                 "participation_rate": 0.6}],
}


def test_state_from_prompt_round_trip_for_d():
    """D 的 prompt 是渲染好的状态文本块 —— 必须能反解回 state。"""
    prompt = build_user_prompt("D", {"state": _EVAL_STATE})
    state = state_from_prompt(prompt)
    assert state["camp1"]["kill_num"] == 5
    assert state["camp1"]["gold"] == 43844
    assert state["camp2"]["death_num"] == 4
    assert state["players"][0]["hero_name"] == "澜"
    assert state["players"][0]["kill_num"] == 3
    again = state_from_prompt(build_user_prompt("D", {"state": state}))
    assert again["camp1"] == state["camp1"]
    assert again["players"] == state["players"]


def test_state_from_prompt_reads_json_payload():
    """A/B/C 的 prompt 就是 json.dumps(payload) —— 能直接读回 state。"""
    payload = {"battle_id": "b1", "capability": "B",
               "state": {"camp1": {"gold": 43844}}}
    prompt = json.dumps(payload, ensure_ascii=False, indent=2)
    assert state_from_prompt(prompt)["camp1"]["gold"] == 43844


def test_state_from_prompt_on_garbage_is_empty():
    assert state_from_prompt("随便一段话") == {"camp1": {}, "camp2": {}, "players": []}


def test_state_available_is_false_when_prompt_cannot_be_parsed():
    """解析不出 state 时必须报"没有可比对的态势", 不能拿空壳冒充。"""
    sample = {"capability": "D", "input": {"state": {}, "prompt": "随便一段话"},
              "target": {}}
    assert score_one(sample, '{"actions": []}')["state_available"] is False


def test_state_available_is_true_when_state_is_parsed():
    sample = {"capability": "D", "input": {"state": _EVAL_STATE, "prompt": "x"},
              "target": {}}
    assert score_one(sample, "{}")["state_available"] is True


# ------------------------------------------------------------------ 评测脚本

def test_evaluate_script_exists():
    assert (ROOT / "scripts" / "evaluate.py").exists()


def test_ollama_generate_sends_think_false(monkeypatch):
    """think=False 必须带 —— 教师是思考模型, 不关掉思考链会把预算烧光。"""
    script = _load_script()
    captured = {}

    class FakeResponse:
        status_code = 200
        text = '{"response": "ok"}'

        def json(self):
            return {"response": '{"ok": 1}', "done_reason": "stop"}

    def fake_post(url, json=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["body"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(script.requests, "post", fake_post)
    out = script.ollama_generate("http://127.0.0.1:11434", "m", "系统提示", "用户消息",
                                  timeout=30)
    assert out == '{"ok": 1}'
    assert captured["body"]["think"] is False
    assert captured["body"]["stream"] is False
    assert captured["body"]["model"] == "m"
    assert "系统提示" in captured["body"]["prompt"]
    assert "用户消息" in captured["body"]["prompt"]
    assert captured["timeout"] == 30


def test_ollama_generate_retries_without_think_on_400(monkeypatch):
    """模型不支持 think 字段时会回 400 —— 去掉该字段重试一次。"""
    script = _load_script()
    bodies = []

    class FakeResponse:
        def __init__(self, status, text):
            self.status_code = status
            self.text = text

        def json(self):
            return {"response": "重试成功"}

    def fake_post(url, json=None, timeout=None, **kwargs):
        bodies.append(json)
        if "think" in json:
            return FakeResponse(400, "this model does not support think")
        return FakeResponse(200, '{"response": "重试成功"}')

    monkeypatch.setattr(script.requests, "post", fake_post)
    out = script.ollama_generate("http://127.0.0.1:11434", "m", "s", "u")
    assert out == "重试成功"
    assert len(bodies) == 2
    assert "think" not in bodies[1]


def _eval_convs():
    d_prompt = build_user_prompt("D", {"state": _EVAL_STATE})
    a_prompt = json.dumps(
        {"battle_id": "b1", "capability": "A",
         "state": {"hero_name": "澜", "position_desc": "打野",
                   "skills": [{"skill_name": "逐浪之鲲",
                               "skill_desc": "澜是一名打野英雄，技能逐浪之鲲用于突进收割。"}]}},
        ensure_ascii=False, indent=2)
    return [
        {"conversations": [{"from": "human", "value": d_prompt},
                           {"from": "gpt", "value": "{}"}],
         "sample_id": "b1__f_0", "battle_id": "b1", "capability": "D"},
        {"conversations": [{"from": "human", "value": a_prompt},
                           {"from": "gpt", "value": "澜是一名打野英雄"}],
         "sample_id": "b1__A_澜", "battle_id": "b1", "capability": "A"},
    ]


def test_evaluate_reuses_predictions_and_writes_reports(tmp_path, monkeypatch):
    """--predictions 模式: 不打网络, 直接产出 eval.json + eval.md。"""
    script = _load_script()

    def boom(*args, **kwargs):
        raise AssertionError("复用预测时不该发 HTTP 请求")

    monkeypatch.setattr(script.requests, "post", boom)

    eval_json = tmp_path / "eval.json"
    eval_json.write_text(json.dumps(_eval_convs(), ensure_ascii=False),
                         encoding="utf-8")
    preds_file = tmp_path / "preds.json"
    preds_file.write_text(json.dumps({"predictions": [
        {"sample_id": "b1__f_0",
         "prediction": '{"actions": [{"priority": "P1", "action": "开龙", "reason": "经济领先"}]}'},
        {"sample_id": "b1__A_澜",
         "prediction": "澜是一名打野英雄，技能逐浪之鲲用于突进收割。"},
    ]}, ensure_ascii=False), encoding="utf-8")

    reports = tmp_path / "reports"
    monkeypatch.setattr(script.Paths, "REPORTS", reports)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--eval-json", str(eval_json),
                                      "--predictions", str(preds_file),
                                      "--model", "test-model"])
    assert script.main() == 0

    result = json.loads((reports / "eval.json").read_text(encoding="utf-8"))
    assert result["model"] == "test-model"
    assert result["metrics"]["total"] == 2
    assert set(result["metrics"]["by_capability"]) == {"A", "D"}
    assert result["metrics"]["by_capability"]["D"]["total"] == 1
    assert result["metrics"]["by_capability"]["A"]["total"] == 1

    markdown = (reports / "eval.md").read_text(encoding="utf-8")
    assert "## 分能力明细" in markdown
    assert "| 能力 | 样本数 |" in markdown
    assert "| A |" in markdown
    assert "| D |" in markdown


def test_load_predictions_matches_by_sample_id(tmp_path):
    """预测文件带 sample_id 时按 id 对齐, 缺的那条算空(不能串位)。"""
    script = _load_script()
    preds_file = tmp_path / "preds.json"
    preds_file.write_text(json.dumps({"predictions": [
        {"sample_id": "s1", "prediction": "第一条"},
    ]}, ensure_ascii=False), encoding="utf-8")
    samples = [{"sample_id": "s1"}, {"sample_id": "s2"}]
    preds = script.load_predictions(preds_file, samples)
    assert preds == ["第一条", ""]
