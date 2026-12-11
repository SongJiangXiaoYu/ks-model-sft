"""build_dataset.py 与训练 YAML 的验收测试。

覆盖三块:
1. 脚本与两个 YAML 存在、字段正确 (brief 的原始断言);
2. validate() 的语义 —— 接地门槛必须**分能力**取, 且 D/B/C 不能因为
   target 里没有 "answer" 键被整类丢掉;
3. 构建流程可复现, 且 train/eval 按 battle_id 整局隔离。

接地面板直接量真实函数, 不用 mock —— 门槛调错只有量真实重合率才测得出来。
"""
import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hok.dataset import answer_text, grounding_ratio


def _load_script():
    """按路径加载 scripts/build_dataset.py —— scripts/ 不是包, 没法直接 import。"""
    path = ROOT / "scripts" / "build_dataset.py"
    spec = importlib.util.spec_from_file_location("hok_build_dataset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ brief 原始断言

def test_build_dataset_script_exists():
    assert (ROOT / "scripts" / "build_dataset.py").exists()


def test_text_yaml_has_required_keys():
    cfg = yaml.safe_load((ROOT / "train" / "qwen3_4b_qlora.yaml").read_text(encoding="utf-8"))
    assert cfg["stage"] == "sft"
    assert cfg["finetuning_type"] == "lora"
    assert cfg["quantization_bit"] == 4
    assert cfg["template"] == "qwen3"
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["gradient_accumulation_steps"] >= 8
    assert cfg["lora_alpha"] == cfg["lora_rank"] * 2
    assert cfg["num_train_epochs"] <= 3


def test_vision_yaml_freezes_vision_tower():
    cfg = yaml.safe_load((ROOT / "train" / "qwen3_vl_2b_qlora.yaml").read_text(encoding="utf-8"))
    assert cfg["freeze_vision_tower"] is True
    assert cfg["cutoff_len"] <= 2048
    assert cfg["quantization_bit"] == 4


def test_dataset_info_registers_dataset():
    cfg = yaml.safe_load((ROOT / "train" / "qwen3_4b_qlora.yaml").read_text(encoding="utf-8"))
    assert cfg["dataset"] == "hok_qa"
    assert cfg["dataset_dir"] == "data/dataset"


def test_vision_yaml_uses_vision_template_and_freezes_projector():
    """模板必须对: 文本用 qwen3, 视觉用 qwen3_vl。模板配错会训出垃圾。

    视觉塔与投影器必须冻结 —— 本机只有 8GB 显存, 放开必然 OOM。
    """
    text_cfg = yaml.safe_load((ROOT / "train" / "qwen3_4b_qlora.yaml").read_text(encoding="utf-8"))
    vis_cfg = yaml.safe_load((ROOT / "train" / "qwen3_vl_2b_qlora.yaml").read_text(encoding="utf-8"))
    assert text_cfg["template"] == "qwen3"
    assert vis_cfg["template"] == "qwen3_vl"
    assert vis_cfg["freeze_multi_modal_projector"] is True
    assert vis_cfg["image_max_pixels"] <= 501760


def test_yaml_model_paths_exist():
    """两个基座模型都已经下好了, 路径写错训练第一步就挂。

    models/ 在 .gitignore 里, 换台机器可能还没下模型 —— 那就只查路径名,
    不查目录是否存在, 免得在没有模型的机器上误报。
    """
    text_cfg = yaml.safe_load((ROOT / "train" / "qwen3_4b_qlora.yaml").read_text(encoding="utf-8"))
    vis_cfg = yaml.safe_load((ROOT / "train" / "qwen3_vl_2b_qlora.yaml").read_text(encoding="utf-8"))
    assert text_cfg["model_name_or_path"] == "models/Qwen3-4B-Base"
    assert vis_cfg["model_name_or_path"] == "models/Qwen3-VL-2B-Instruct"
    if (ROOT / "models").is_dir():
        assert (ROOT / text_cfg["model_name_or_path"]).is_dir()
        assert (ROOT / vis_cfg["model_name_or_path"]).is_dir()


# ------------------------------------------------------------------ validate() 语义

# A 类是**改写**: 实测接地率 0.333 —— 高于 A 的门槛 0.25, 但过不了全局 0.6。
# 若用单一全局阈值, 整个 A 类会被筛光。
_A_TEXT = "澜是打野英雄，技能逐浪之鲲用于突进收割。"
_A_PARAPHRASE_TEXT = "澜是一名打野英雄，其技能逐浪之鲲可用于突进收割。"
_A_STATE = {
    "hero_name": "澜",
    "position_desc": "打野",
    "skills": [{"skill_name": "逐浪之鲲",
                "skill_desc": "澜的主要技能，用于突进收割"}],
}


def _a_record(text=_A_TEXT, capability="A"):
    return {
        "sample_id": "b0__A",
        "capability": capability,
        "input": {"battle_id": "b0", "capability": capability,
                  "state": dict(_A_STATE)},
        "target": {"answer": text},
    }


# D 类的 reason 逐字取自 recent_events —— 接地率 0.578, 越过 D 的 0.50 门槛。
_D_GROUNDED_REASON = ("我方经济领先且已拿大龙，全员抱团推进河道，"
                      "立刻开龙扩大优势并抓落单的敌方打野")
# 同一量级但没过 D 的门槛: 实测 0.386, 高于 A 的 0.25, 低于 D 的 0.50。
_D_WEAK_REASON = "经济领先且已拿大龙，全员抱团推进，立刻开龙扩大优势"
# 接地在旧闸门(D 门槛 0.50)下必然被筛光的理由: 跟 state 几乎没有公共 3-gram。
_D_UNGROUNDED_REASON = "敌方打野在红区蹲草丛，中路需要谨慎处理"


def _d_record(reason, events):
    return {
        "sample_id": "b0__D",
        "capability": "D",
        "input": {"battle_id": "b0", "capability": "D",
                  "state": {"camp1": {"gold": 43844}},
                  "recent_events": list(events)},
        "target": {"actions": [{"priority": "P1", "action": "开龙",
                                 "reason": reason}]},
    }


def _ratio(record):
    source = json.dumps(record["input"], ensure_ascii=False)
    return grounding_ratio(answer_text(record), source)


def test_validate_keeps_d_sample_without_answer_key():
    """D 类 target 是 JSON, 没有 "answer" 键 —— 不能因此被整类丢掉。

    这是那个会一次丢掉全部 D/B/C 样本的 bug 的回归测试:
    一律取 target["answer"] 的话, 这三类的答案恒为空, validate 永远 False。
    """
    script = _load_script()
    record = _d_record(_D_GROUNDED_REASON, [_D_GROUNDED_REASON])
    assert "answer" not in record["target"]
    assert script.validate(record) is True


def test_validate_keeps_b_and_c_samples_without_answer_key():
    """B/C 同样没有 "answer" 键, 也必须能过质检。"""
    script = _load_script()
    text = _D_GROUNDED_REASON
    b_record = {
        "sample_id": "b0__B", "capability": "B",
        "input": {"battle_id": "b0", "capability": "B",
                  "state": {"camp1": {"gold": 43844}, "summary": text}},
        "target": {"highlights": [text], "mistakes": [],
                   "turning_points": [], "suggestions": []},
    }
    c_record = {
        "sample_id": "b0__C", "capability": "C",
        "input": {"battle_id": "b0", "capability": "C",
                  "state": {"bp_note": text}},
        "target": {"picks": [{"hero": "公孙离", "reason": text}],
                   "bans": [{"hero": "太乙真人", "reason": text}]},
    }
    assert script.validate(b_record) is True
    assert script.validate(c_record) is True


def test_validate_keeps_capability_a_via_ngram_grounding():
    """A 类继续走 n-gram 接地率 —— 它是英雄资料的改写, 不是合成散文。"""
    script = _load_script()
    a_record = _a_record()
    a_ratio = _ratio(a_record)
    assert 0.25 <= a_ratio < 0.60, f"A 改写实测接地率 {a_ratio}"
    assert script.validate(a_record) is True


def test_validate_routes_bcd_to_fact_check_instead_of_ngram():
    """B/C/D 不再用 n-gram 接地率卡闸门。

    实测该指标对这三类结构上失效: 教师输出的是合成散文/JSON, state 是
    JSON 序列化数据, 两边几乎没有公共 3-gram(真实样本 B=0.020 C=0.067
    D=0.000~0.013)。拿它当闸门会把 100% 的 B/C/D 样本筛光。
    """
    script = _load_script()
    d_record = _d_record(_D_UNGROUNDED_REASON, ["先手开团"])
    d_ratio = _ratio(d_record)
    assert d_ratio < 0.25, f"D 样本实测接地率 {d_ratio}"
    assert script.validate(d_record) is True


def test_validate_rejects_fabricated_fact_in_d_sample():
    """D 类改用事实一致性检查后, 编造的数字照样要拦下。"""
    script = _load_script()
    d_record = _d_record("我方经济落后88000金币，必须回城发育", [])
    assert script.validate(d_record) is False


def test_validate_falls_back_to_default_threshold_for_unknown_capability():
    """未知能力类别用 GROUNDING_MIN_DEFAULT(0.30), 不是 A 的 0.25。"""
    script = _load_script()
    record = _a_record(_A_PARAPHRASE_TEXT)
    record["capability"] = "X"
    record["input"]["capability"] = "X"
    # 字符串 target 原样作为答案文本, 这样测的确实是门槛而不是取答案的方式
    record["target"] = _A_PARAPHRASE_TEXT
    ratio = _ratio(record)
    assert 0.25 <= ratio < 0.30, f"实测接地率 {ratio}"
    assert script.validate(record) is False


def test_min_grounding_override_only_affects_capability_a():
    """--min-grounding 覆盖项保留, 但语义收窄成"只影响 A 类"。

    A 类是唯一还用 n-gram 接地率的能力类别; B/C/D 走事实一致性检查,
    覆盖项对它们无效(也不该有效 —— 那是另一套闸门)。
    """
    script = _load_script()
    a_record = _a_record("澜很强")
    a_ratio = _ratio(a_record)
    assert a_ratio < 0.25, f"A 记录实测接地率 {a_ratio}"
    assert script.validate(a_record) is False
    assert script.validate(a_record, 0.0) is True

    d_record = _d_record("我方经济落后88000金币，必须回城发育", [])
    assert script.validate(d_record) is False
    assert script.validate(d_record, 0.0) is False


def test_validate_rejects_bad_shapes():
    """形状不合规的样本要挡住, 不能混进训练集。"""
    script = _load_script()
    bad_d = _d_record(_D_GROUNDED_REASON, [_D_GROUNDED_REASON])
    bad_d["target"]["actions"][0]["action"] = "跳舞"
    assert script.validate(bad_d) is False

    bad_c = {
        "sample_id": "b0__C", "capability": "C",
        "input": {"battle_id": "b0", "state": {"bp_note": _D_GROUNDED_REASON}},
        "target": {"picks": [{"hero": "公孙离", "reason": _D_GROUNDED_REASON}]},
    }
    assert script.validate(bad_c) is False


# ------------------------------------------------------------------ 构建流程

_GROUNDED_TEXT = ("我方经济领先且已拿大龙，全员抱团推进河道，"
                  "立刻开龙扩大优势并抓落单的敌方打野")


def _fixture_records(n_battles=4, d_per_battle=6, a_per_battle=2):
    """造一批"每条都过质检"的记录, 形状贴近真实产出。

    真实产出里 D 每帧一条(最多), A 每个英雄一条, B/C 每局各一条。
    """
    records = []
    for i in range(n_battles):
        bid = f"battle{i}"
        for j in range(d_per_battle):
            records.append({
                "sample_id": f"{bid}__f_{j}", "capability": "D",
                "input": {"battle_id": bid, "capability": "D",
                          "state": {"camp1": {"gold": 43844}},
                          "recent_events": [_GROUNDED_TEXT]},
                "target": {"actions": [{"priority": "P1", "action": "开龙",
                                        "reason": _GROUNDED_TEXT}]},
            })
        for j in range(a_per_battle):
            records.append({
                "sample_id": f"{bid}__A_{j}", "capability": "A",
                "input": {"battle_id": bid, "capability": "A",
                          "state": dict(_A_STATE)},
                "target": {"answer": _A_TEXT},
            })
        records.append({
            "sample_id": f"{bid}__B", "capability": "B",
            "input": {"battle_id": bid, "capability": "B",
                      "state": {"camp1": {"gold": 43844},
                                "summary": _GROUNDED_TEXT}},
            "target": {"highlights": [_GROUNDED_TEXT], "mistakes": [],
                       "turning_points": [], "suggestions": []},
        })
        records.append({
            "sample_id": f"{bid}__C", "capability": "C",
            "input": {"battle_id": bid, "capability": "C",
                      "state": {"bp_note": _GROUNDED_TEXT}},
            "target": {"picks": [{"hero": "公孙离", "reason": _GROUNDED_TEXT}],
                       "bans": [{"hero": "太乙真人", "reason": _GROUNDED_TEXT}]},
        })
    return records


def _run_build(tmp_path, monkeypatch, records):
    """在 tmp_path 里跑一次真实构建, 返回 (train, eval) 两条记录。"""
    script = _load_script()
    qa_raw = tmp_path / "qa_raw.jsonl"
    qa_raw.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8")
    monkeypatch.setattr(script.Paths, "QA_RAW", qa_raw)
    monkeypatch.setattr(script.Paths, "DATASET", tmp_path)
    monkeypatch.setattr(script.Paths, "TRAIN_JSON", tmp_path / "train.json")
    monkeypatch.setattr(script.Paths, "EVAL_JSON", tmp_path / "eval.json")
    monkeypatch.setattr(script.Paths, "DATASET_INFO",
                        tmp_path / "dataset_info.json")
    monkeypatch.setattr(script, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py"])
    assert script.main() == 0
    train = json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))
    ev = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
    return train, ev


def test_build_is_reproducible(tmp_path, monkeypatch):
    """同一份输入必须构建出逐字节相同的 train.json / eval.json。

    否则每次跑出来的数据集都不一样, 训练结果与评测分数都没法比。
    """
    records = _fixture_records()
    script = _load_script()
    qa_raw = tmp_path / "qa_raw.jsonl"
    qa_raw.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8")
    monkeypatch.setattr(script.Paths, "QA_RAW", qa_raw)
    monkeypatch.setattr(script.Paths, "DATASET", tmp_path)
    monkeypatch.setattr(script.Paths, "TRAIN_JSON", tmp_path / "train.json")
    monkeypatch.setattr(script.Paths, "EVAL_JSON", tmp_path / "eval.json")
    monkeypatch.setattr(script.Paths, "DATASET_INFO",
                        tmp_path / "dataset_info.json")
    monkeypatch.setattr(script, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py"])

    assert script.main() == 0
    first_train = (tmp_path / "train.json").read_bytes()
    first_eval = (tmp_path / "eval.json").read_bytes()

    assert script.main() == 0
    assert (tmp_path / "train.json").read_bytes() == first_train
    assert (tmp_path / "eval.json").read_bytes() == first_eval


def test_eval_is_non_empty_and_battle_isolated(tmp_path, monkeypatch):
    """评测集不能为空, 且与训练集不能有同一局 —— 否则等于拿自己测自己。"""
    train, ev = _run_build(tmp_path, monkeypatch, _fixture_records())
    assert train
    assert ev, "评测集为空"
    train_battles = {r["battle_id"] for r in train}
    eval_battles = {r["battle_id"] for r in ev}
    assert train_battles
    assert eval_battles
    assert not (train_battles & eval_battles), "train/eval 出现了同一局"


def test_build_writes_dataset_info_and_conversations(tmp_path, monkeypatch):
    """产物要是 LLaMA-Factory 认得的形状。"""
    train, ev = _run_build(tmp_path, monkeypatch, _fixture_records())
    info = json.loads(
        (tmp_path / "dataset_info.json").read_text(encoding="utf-8"))
    assert info["hok_qa"]["file_name"] == "train.json"
    assert info["hok_qa"]["columns"] == {"messages": "conversations"}
    assert info["hok_qa_eval"]["file_name"] == "eval.json"

    for row in train + ev:
        conv = row["conversations"]
        assert [m["from"] for m in conv] == ["human", "gpt"]
        assert all(isinstance(m["value"], str) for m in conv)


def test_build_keeps_every_capability(tmp_path, monkeypatch):
    """四类能力都得留下 —— 缺一类就评不出该类的指标。"""
    train, ev = _run_build(tmp_path, monkeypatch, _fixture_records())
    caps = {r["capability"] for r in train + ev}
    assert caps == {"A", "B", "C", "D"}


def test_build_fails_loudly_without_input(tmp_path, monkeypatch):
    """没有标注数据时必须报错退出, 而不是悄悄产出一个空数据集。"""
    script = _load_script()
    monkeypatch.setattr(script.Paths, "QA_RAW", tmp_path / "missing.jsonl")
    monkeypatch.setattr(script, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py"])
    assert script.main() == 2


def test_build_keeps_small_dataset_after_balancing(tmp_path, monkeypatch):
    """样本量太小时配比不能再把数据集清空。

    旧行为: 配额是 int(total * share), total<=4 时截断成 0, 整批数据被砍光,
    脚本却退出码 0, 留下一个空 train.json —— 后面训练会拿到 0 条样本。
    现在每类至少留 1 条, 小样本集也要能产出数据集。
    """
    script = _load_script()
    qa_raw = tmp_path / "qa_raw.jsonl"
    qa_raw.write_text(json.dumps(_a_record(), ensure_ascii=False) + "\n",
                      encoding="utf-8")
    monkeypatch.setattr(script.Paths, "QA_RAW", qa_raw)
    monkeypatch.setattr(script.Paths, "DATASET", tmp_path)
    monkeypatch.setattr(script.Paths, "TRAIN_JSON", tmp_path / "train.json")
    monkeypatch.setattr(script.Paths, "EVAL_JSON", tmp_path / "eval.json")
    monkeypatch.setattr(script.Paths, "DATASET_INFO",
                        tmp_path / "dataset_info.json")
    monkeypatch.setattr(script, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py"])
    assert script.main() == 0
    train = json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))
    assert len(train) == 1


def test_build_fails_loudly_when_balancing_empties_the_dataset(tmp_path, monkeypatch):
    """配比真的把数据集清空时, 仍然必须报错退出且不写空文件。

    守门逻辑不能因为"配比已修"就删掉: 一旦哪天配比又出问题,
    这里必须挡住空数据集流到训练环节。
    """
    script = _load_script()
    qa_raw = tmp_path / "qa_raw.jsonl"
    qa_raw.write_text(json.dumps(_a_record(), ensure_ascii=False) + "\n",
                      encoding="utf-8")
    monkeypatch.setattr(script.Paths, "QA_RAW", qa_raw)
    monkeypatch.setattr(script.Paths, "DATASET", tmp_path)
    monkeypatch.setattr(script.Paths, "TRAIN_JSON", tmp_path / "train.json")
    monkeypatch.setattr(script.Paths, "EVAL_JSON", tmp_path / "eval.json")
    monkeypatch.setattr(script.Paths, "DATASET_INFO",
                        tmp_path / "dataset_info.json")
    monkeypatch.setattr(script, "ensure_dirs", lambda: None)
    monkeypatch.setattr(script, "balance_by_capability", lambda records: [])
    monkeypatch.setattr(sys, "argv", ["build_dataset.py"])
    assert script.main() == 3
    assert not (tmp_path / "train.json").exists()
    assert not (tmp_path / "eval.json").exists()


def test_dataset_info_declares_sharegpt_formatting(tmp_path, monkeypatch):
    """dataset_info 必须显式声明 sharegpt 与标签映射。

    只写 columns 时 LLaMA-Factory 会按默认标签去找 messages/instruction 字段,
    把 conversations 里的 human/gpt 全判成空 -> 训练加载阶段报
    "Cannot find valid samples", 样本一条都进不去。这个坑实测踩过一次。
    """
    _run_build(tmp_path, monkeypatch, _fixture_records())
    info = json.loads(
        (tmp_path / "dataset_info.json").read_text(encoding="utf-8"))
    for name in ("hok_qa", "hok_qa_eval"):
        entry = info[name]
        assert entry["formatting"] == "sharegpt"
        assert entry["columns"]["messages"] == "conversations"
        assert entry["tags"] == {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
        }


def test_build_can_exclude_capability(tmp_path, monkeypatch):
    """--exclude 必须真的把该能力挡在训练集之外。

    D 类在现有数据下是噪声: 原始 battle JSON 只有整局终局统计,
    同一局每一帧拿到的 state 完全相同, prompt 里也没有时间信息 ——
    输入一样而标签不同, 训进去只会让模型学到随机输出。
    """
    script = _load_script()
    records = _fixture_records()
    qa_raw = tmp_path / "qa_raw.jsonl"
    qa_raw.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8")
    monkeypatch.setattr(script.Paths, "QA_RAW", qa_raw)
    monkeypatch.setattr(script.Paths, "DATASET", tmp_path)
    monkeypatch.setattr(script.Paths, "TRAIN_JSON", tmp_path / "train.json")
    monkeypatch.setattr(script.Paths, "EVAL_JSON", tmp_path / "eval.json")
    monkeypatch.setattr(script.Paths, "DATASET_INFO",
                        tmp_path / "dataset_info.json")
    monkeypatch.setattr(script, "ensure_dirs", lambda: None)
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--exclude", "D"])
    assert script.main() == 0

    train = json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))
    ev = json.loads((tmp_path / "eval.json").read_text(encoding="utf-8"))
    caps = {r["capability"] for r in train + ev}
    assert "D" not in caps
    assert caps, "排除 D 之后其余能力不能被一起清空"

