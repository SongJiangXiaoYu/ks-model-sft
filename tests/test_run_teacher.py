"""scripts/run_teacher.py 的测试。

重点覆盖两件事:
1. 断点续跑 —— 已落盘的 sample_id 不重复标注;
2. 失败隔离 —— 单条样本出错(教师报错/输出无法解析)不能中断整批。
"""
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]


def test_run_teacher_script_exists():
    assert (ROOT / "scripts" / "run_teacher.py").exists()


def test_run_teacher_supports_resume():
    src = (ROOT / "scripts" / "run_teacher.py").read_text(encoding="utf-8")
    assert "done_ids" in src
    assert "QA_RAW" in src


def test_load_done_ids_reads_existing(tmp_path, monkeypatch):
    from scripts import run_teacher

    qa = tmp_path / "qa_raw.jsonl"
    qa.write_text(json.dumps({"sample_id": "b1__f_00010.jpg"},
                             ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_teacher.Paths, "QA_RAW", qa)
    done = run_teacher.load_done_ids()
    assert "b1__f_00010.jpg" in done


def test_load_done_ids_tolerates_corrupt_lines(tmp_path, monkeypatch):
    from scripts import run_teacher

    qa = tmp_path / "qa_raw.jsonl"
    qa.write_text("garbage\n" + json.dumps({"sample_id": "x"}) + "\n",
                  encoding="utf-8")
    monkeypatch.setattr(run_teacher.Paths, "QA_RAW", qa)
    assert run_teacher.load_done_ids() == {"x"}


# --- 以下为 brief 之外的补充用例 ---

_D_ANSWER = json.dumps(
    {"actions": [{"priority": "P1", "action": "开龙", "reason": "敌方五人全在"}]},
    ensure_ascii=False)


class StubTeacher:
    """假教师: 按 system 提示词返回对应形状的输出, 并记录被问了几次。

    故意让它走真实的 hok.teacher.label_sample —— 被测的是脚本的调度与落盘,
    不是解析逻辑本身。
    """

    def __init__(self, garbage_markers=()):
        self.calls = 0
        self.garbage_markers = tuple(garbage_markers)
        self._lock = threading.Lock()

    def generate(self, system, user):
        with self._lock:
            self.calls += 1
        if any(m in user for m in self.garbage_markers):
            return "这不是 JSON"
        if "BP" in system:
            return json.dumps(
                {"picks": [{"hero": "澜", "reason": "打野"}],
                 "bans": [{"hero": "后羿", "reason": "射手"}]},
                ensure_ascii=False)
        if "复盘" in system:
            return json.dumps(
                {"highlights": ["团战赢得好"], "mistakes": [],
                 "turning_points": ["12 分钟开龙"], "suggestions": ["中期稳住"]},
                ensure_ascii=False)
        if "英雄资料" in system:
            return "澜是一名打野英雄，擅长突进收割。"
        return _D_ANSWER


def _samples():
    """一条 D + 两条 A —— 覆盖 JSON 输出与散文输出两种形状。"""
    return [
        {"sample_id": "b1__f_00010.jpg", "battle_id": "b1", "capability": "D",
         "state": {"camp1": {"gold": 12000}, "camp2": {"gold": 10000},
                   "players": []}},
        {"sample_id": "b1__A__澜", "battle_id": "b1", "capability": "A",
         "state": {"hero_name": "澜"}},
        {"sample_id": "b1__A__镜", "battle_id": "b1", "capability": "A",
         "state": {"hero_name": "镜"}},
    ]


def _setup(tmp_path, monkeypatch, samples=None):
    """把 Paths 指到 tmp_path 并写入对齐样本, 返回 (aligned_dir, qa_path)。"""
    from scripts import run_teacher

    aligned = tmp_path / "aligned"
    aligned.mkdir(exist_ok=True)
    (aligned / "b1.json").write_text(
        json.dumps(samples if samples is not None else _samples(),
                   ensure_ascii=False), encoding="utf-8")
    qa = tmp_path / "qa_raw.jsonl"
    monkeypatch.setattr(run_teacher.Paths, "ALIGNED", aligned)
    monkeypatch.setattr(run_teacher.Paths, "QA_RAW", qa)
    return aligned, qa


def _run(monkeypatch, teacher, *extra_args):
    """用假教师跑一次脚本的 main(), 返回退出码。"""
    from scripts import run_teacher

    monkeypatch.setattr(run_teacher, "OllamaTeacher", lambda: teacher)
    monkeypatch.setattr(sys, "argv", ["run_teacher", *extra_args])
    return run_teacher.main()


def _records(qa):
    """读出 qa_raw.jsonl 里的标注记录(跳过解析不了的行)。"""
    out = []
    for ln in qa.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def test_run_teacher_writes_one_line_per_sample(tmp_path, monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher) == 0

    records = _records(qa)
    assert len(records) == 3
    assert {r["sample_id"] for r in records} == {
        "b1__f_00010.jpg", "b1__A__澜", "b1__A__镜"}
    assert teacher.calls == 3

    d_rec = next(r for r in records if r["capability"] == "D")
    assert d_rec["target"]["actions"][0]["action"] == "开龙"
    assert d_rec["input"]["sample_id"] == "b1__f_00010.jpg"
    assert d_rec["raw"]

    # A 类教师给的是散文, label_sample 存成 {"answer": ...}
    a_rec = next(r for r in records if r["sample_id"] == "b1__A__澜")
    assert "打野英雄" in a_rec["target"]["answer"]


def test_run_teacher_resume_skips_already_done(tmp_path, monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)

    first = StubTeacher()
    assert _run(monkeypatch, first) == 0
    assert first.calls == 3

    second = StubTeacher()
    assert _run(monkeypatch, second) == 0
    assert second.calls == 0, "已标注的样本不该再问一遍教师"
    assert len(_records(qa)) == 3


def test_run_teacher_isolates_teacher_error(tmp_path, monkeypatch):
    from scripts import run_teacher

    _, qa = _setup(tmp_path, monkeypatch)
    real = run_teacher.label_sample

    def flaky(sample, capability, teacher):
        if sample.get("sample_id") == "b1__A__澜":
            raise run_teacher.TeacherError("teacher output truncated")
        return real(sample, capability, teacher)

    monkeypatch.setattr(run_teacher, "label_sample", flaky)
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher) == 0

    records = _records(qa)
    assert len(records) == 2, "一条失败不该拖垮其余样本"
    assert "b1__A__澜" not in {r["sample_id"] for r in records}


def test_run_teacher_skips_unparseable_output(tmp_path, monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)
    # D 样本的 state 里带 12000, 让它拿到无法解析的输出
    teacher = StubTeacher(garbage_markers=("12000",))
    assert _run(monkeypatch, teacher) == 0

    records = _records(qa)
    assert len(records) == 2
    assert "b1__f_00010.jpg" not in {r["sample_id"] for r in records}


def test_run_teacher_appends_without_rewriting_existing(tmp_path, monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)
    qa.write_text(json.dumps({"sample_id": "old__x", "capability": "D"},
                             ensure_ascii=False) + "\n", encoding="utf-8")
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher) == 0

    records = _records(qa)
    assert records[0]["sample_id"] == "old__x", "已有内容不能被覆盖"
    assert len(records) == 4


def test_run_teacher_tolerates_corrupt_existing_lines(tmp_path, monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)
    qa.write_text("garbage\n" + json.dumps({"sample_id": "b1__f_00010.jpg"})
                  + "\n", encoding="utf-8")
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher) == 0

    ids = [r["sample_id"] for r in _records(qa)]
    assert teacher.calls == 2, "坏行不能让已完成的样本被重复标注"
    assert ids.count("b1__f_00010.jpg") == 1, "已完成的样本不能被重复标注"
    assert "garbage" in qa.read_text(encoding="utf-8")


def test_run_teacher_limit_caps_labeled_samples(tmp_path, monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher, "--limit", "1") == 0
    assert teacher.calls == 1
    assert len(_records(qa)) == 1


def test_run_teacher_capability_filter_only_labels_requested(tmp_path,
                                                             monkeypatch):
    _, qa = _setup(tmp_path, monkeypatch)
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher, "--capabilities", "A") == 0
    assert {r["capability"] for r in _records(qa)} == {"A"}


def test_run_teacher_skips_corrupt_aligned_file(tmp_path, monkeypatch):
    """坏的对齐文件(写了一半)不能让整轮标注在启动阶段就死掉。"""
    from scripts import run_teacher

    aligned = tmp_path / "aligned"
    aligned.mkdir()
    (aligned / "0_broken.json").write_text('{"sample_id": "x"',
                                           encoding="utf-8")
    (aligned / "b1.json").write_text(
        json.dumps(_samples(), ensure_ascii=False), encoding="utf-8")
    qa = tmp_path / "qa_raw.jsonl"
    monkeypatch.setattr(run_teacher.Paths, "ALIGNED", aligned)
    monkeypatch.setattr(run_teacher.Paths, "QA_RAW", qa)
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher) == 0
    assert teacher.calls == 3
    assert len(_records(qa)) == 3


def test_run_teacher_without_aligned_files_is_noop(tmp_path, monkeypatch):
    from scripts import run_teacher

    aligned = tmp_path / "aligned"
    aligned.mkdir()
    qa = tmp_path / "qa_raw.jsonl"
    monkeypatch.setattr(run_teacher.Paths, "ALIGNED", aligned)
    monkeypatch.setattr(run_teacher.Paths, "QA_RAW", qa)
    teacher = StubTeacher()
    assert _run(monkeypatch, teacher) == 0
    assert teacher.calls == 0
    assert not qa.exists()
