r"""评测脚本: 跑评测集 -> 收集模型预测 -> 算分能力指标 -> 落 reports/。

用法:
    # 用本地 Ollama 跑一遍(默认模型取 config.TEACHER_MODEL)
    C:\Python311\python.exe scripts\evaluate.py --model gemma4:26b

    # 复用已有预测重算指标(重跑指标不该重新烧 GPU)
    C:\Python311\python.exe scripts\evaluate.py --predictions reports\preds.json

    # 顺带跟基线模型对比
    C:\Python311\python.exe scripts\evaluate.py --model hok-qa --baseline gemma4:26b

产出:
    reports/eval.json  —— 指标(含分能力明细)
    reports/eval.md    —— 可读报告(分能力表格)

⚠️ 请求体必须带 "think": False: 教师模型(gemma4:26b)是思考模型,
不关掉思考链它会把 num_predict 的预算全烧在推理上, 最终 response 为空
(实测 done_reason=length / response_len=0), 评测会 100% 解析失败。
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from hok.config import OLLAMA_HOST, TEACHER_MODEL, Paths, ensure_dirs
from hok.evaluate_lib import score_samples, state_from_prompt
from hok.prompts import PROMPT_A, PROMPT_B, PROMPT_C, PROMPT_D

SYSTEM_PROMPTS = {"A": PROMPT_A, "B": PROMPT_B, "C": PROMPT_C, "D": PROMPT_D}

EXIT_NO_EVAL_SET = 2      # 评测集不存在
EXIT_BAD_PREDICTIONS = 3  # 预测文件格式不对

METRIC_LABELS = {
    "json_valid_rate": "JSON 合法率",
    "format_ok_rate": "格式正确率",
    "grounding_rate": "接地率",
    "instruction_follow_rate": "指令跟随率",
}


def load_eval_set(path: Path) -> list:
    """读评测集(LLaMA-Factory conversations 格式)。"""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"缺少评测集 {path}, 先跑 scripts/build_dataset.py")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"评测集 {path} 格式不对: 顶层必须是数组")
    return data


def build_samples(convs: list) -> tuple:
    """把评测集拆成 (samples, prompts)。

    prompt 直接用评测集里 human 那一轮 —— 它就是 hok.prompts.build_user_prompt
    的产物(LLaMA-Factory 格式不保留原始 input, 没法也不该重新拼)。
    state 从 prompt 反解(见 hok.evaluate_lib.state_from_prompt),
    否则事实一致性检查与指令跟随检查都没有可比对的态势。
    """
    samples = []
    prompts = []
    for index, conv in enumerate(convs):
        cap = str(conv.get("capability") or "D").strip() or "D"
        user = ""
        for turn in conv.get("conversations") or []:
            if turn.get("from") == "human":
                user = turn.get("value") or ""
                break
        samples.append({
            "capability": cap,
            "input": {"state": state_from_prompt(user, cap), "prompt": user},
            "target": {},
            "sample_id": conv.get("sample_id") or f"#{index}",
        })
        prompts.append((SYSTEM_PROMPTS.get(cap, PROMPT_D), user))
    return samples, prompts


def ollama_generate(host: str, model: str, system: str, user: str,
                     timeout: int = 900, num_predict: int = 1200,
                     temperature: float = 0.2) -> str:
    """问一次本地 Ollama, 拿回文本。

    think=False 必须带(见模块 docstring)。个别模型不支持 think 字段会回
    400, 这时去掉该字段重试一次。
    """
    body = {
        "model": model,
        "prompt": f"{system}\n\n{user}",
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    url = f"{host.rstrip('/')}/api/generate"
    try:
        resp = requests.post(url, json=body, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"ollama 请求失败: {exc}") from exc
    if resp.status_code == 400 and "think" in (resp.text or "").lower():
        body.pop("think", None)
        resp = requests.post(url, json=body, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"ollama HTTP {resp.status_code}: {(resp.text or '')[:200]}")
    try:
        payload = resp.json()
    except ValueError as exc:
        raise RuntimeError(f"ollama 返回的不是 JSON: {(resp.text or '')[:200]}") from exc
    return str(payload.get("response") or "")


def collect_predictions(model: str, prompts: list, samples: list, host: str,
                        timeout: int, workers: int, num_predict: int,
                        temperature: float) -> list:
    """并发跑一遍模型, 返回与 prompts 等长的预测列表。

    单条失败不中断整批 —— 失败的记空串, 在指标里算"没答上来"。
    """
    results = ["" for _ in prompts]
    if not prompts:
        return results
    total = len(prompts)
    done = [0]

    def work(index: int) -> None:
        system, user = prompts[index]
        try:
            text = ollama_generate(host, model, system, user, timeout,
                                    num_predict, temperature)
            status = "ok"
        except Exception as exc:              # 网络/模型侧的问题不该拖垮整批
            text = ""
            status = f"FAIL {type(exc).__name__}: {exc}"
        results[index] = text
        done[0] += 1
        print(f"[{done[0]}/{total}] {samples[index].get('sample_id')} "
              f"{samples[index].get('capability')} {status}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(work, range(total)))
    return results


def load_predictions(path: Path, samples: list) -> list:
    """读已有预测, 返回与 samples 等长的列表。

    支持三种形状:
      1. [{"sample_id": ..., "prediction": ...}, ...] —— 按 sample_id 对齐
      2. {"predictions": [...]}                        —— 外层多一层壳
      3. ["文本", ...]                                 —— 按顺序对齐
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"预测文件不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.get("predictions")
        if items is None:
            raise SystemExit(f"预测文件 {path} 里没有 predictions 字段")
    else:
        items = data
    if not isinstance(items, list):
        raise SystemExit(f"预测文件 {path} 格式不对: 应该是数组")
    if not items:
        return ["" for _ in samples]
    if all(isinstance(item, dict) for item in items):
        mapping = {}
        positional = []
        for item in items:
            text = item.get("prediction")
            if text is None:
                text = item.get("text") or item.get("output") or ""
            positional.append(text)
            sample_id = item.get("sample_id")
            if sample_id is not None:
                mapping[str(sample_id)] = text
        if not mapping:
            if len(positional) != len(samples):
                raise SystemExit(
                    f"预测条数({len(positional)})与样本数({len(samples)})对不上")
            return [str(x) for x in positional]
        return [str(mapping.get(str(s.get("sample_id")), "")) for s in samples]
    if len(items) != len(samples):
        raise SystemExit(f"预测条数({len(items)})与样本数({len(samples)})对不上")
    return [str(item) for item in items]


def save_predictions(path: Path, model: str, samples: list, preds: list) -> None:
    """把预测存盘, 方便下次 --predictions 复用(不用重烧 GPU)。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "predictions": [
            {"sample_id": s.get("sample_id"), "capability": s.get("capability"),
             "prediction": p}
            for s, p in zip(samples, preds)
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def capability_counts(samples: list) -> dict:
    """分能力条数。"""
    counts = {}
    for sample in samples:
        cap = str(sample.get("capability") or "?").strip() or "?"
        counts[cap] = counts.get(cap, 0) + 1
    return counts


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.4f}"


def _denominators(metrics: dict) -> dict:
    """各指标的分母(适用样本数) —— 从分能力明细反推。"""
    by_cap = metrics.get("by_capability") or {}
    json_n = sum(c["total"] for c in by_cap.values()
                 if c.get("json_valid_rate") is not None)
    follow_n = sum(c["total"] for c in by_cap.values()
                   if c.get("instruction_follow_rate") is not None)
    return {"json_valid_rate": json_n,
            "format_ok_rate": metrics.get("total", 0),
            "grounding_rate": metrics.get("total", 0),
            "instruction_follow_rate": follow_n}


def render_markdown(result: dict) -> str:
    """把结果渲染成 Markdown 报告。"""
    metrics = result["metrics"]
    by_cap = metrics.get("by_capability") or {}
    denoms = _denominators(metrics)
    counts = " ".join(f"{cap}={info['total']}"
                      for cap, info in sorted(by_cap.items()))
    lines = [
        "# 评测报告",
        "",
        f"- 模型: `{result.get('model')}`",
        f"- 评测集: `{result.get('eval_set')}`",
        f"- 生成时间: {result.get('created_at')}",
        f"- 样本数: {metrics.get('total', 0)} ({counts or '无'})",
        "",
        "## 总体指标",
        "",
        "| 指标 | 值 | 分母 | 口径 |",
        "|---|---|---|---|",
        f"| JSON 合法率 | {_fmt(metrics.get('json_valid_rate'))} | "
        f"{denoms['json_valid_rate']} | 能从输出里抽出合法 JSON (A 类按提示词输出散文, 不适用) |",
        f"| 格式正确率 | {_fmt(metrics.get('format_ok_rate'))} | "
        f"{denoms['format_ok_rate']} | A 类=非空散文; B/C/D=各自 schema 校验通过 |",
        f"| 接地率 | {_fmt(metrics.get('grounding_rate'))} | "
        f"{denoms['grounding_rate']} | A 类=字符 3-gram 接地率; B/C/D=事实一致性检查 |",
        f"| 指令跟随率 | {_fmt(metrics.get('instruction_follow_rate'))} | "
        f"{denoms['instruction_follow_rate']} | D 类建议是否与当前态势矛盾 |",
        "",
        "## 分能力明细",
        "",
        "| 能力 | 样本数 | JSON 合法率 | 格式正确率 | 接地率 | 指令跟随率 | 可比对态势 |",
        "|---|---|---|---|---|---|---|",
    ]
    for cap, info in sorted(by_cap.items()):
        lines.append(
            f"| {cap} | {info.get('total', 0)} | "
            f"{_fmt(info.get('json_valid_rate'))} | "
            f"{_fmt(info.get('format_ok_rate'))} | "
            f"{_fmt(info.get('grounding_rate'))} | "
            f"{_fmt(info.get('instruction_follow_rate'))} | "
            f"{info.get('state_available', 0)} |")
    lines += [
        "",
        "## 指标口径",
        "",
        "- **接地率按能力分流**: A 类(英雄资料问答)按提示词输出散文, 用字符 "
        "3-gram 接地率(门槛 GROUNDING_MIN_A); B/C/D 输出 JSON, 用事实一致性"
        "检查(check_facts)。n-gram 接地率对 B/C/D 结构上失效(实测 B=0.020 "
        "C=0.067 D=0.000~0.013), 拿它当指标会让这三类得分恒为 0。",
        "- **JSON 合法率**只对要求 JSON 的能力(B/C/D)统计; A 类是散文作答, "
        "指标不适用(表里显示为 -)。",
        "- **指令跟随率**只对 D 类有意义: 敌方几乎全在而我方有人阵亡时不该"
        "建议开龙; 我方大优时不该建议撤退。",
        "- **可比对态势**是从 user prompt 反解出来的 state 的样本数; 为 0 "
        "说明这条没有可核对的态势, 事实/指令检查对它不成立。",
    ]
    baseline = result.get("baseline")
    if baseline:
        base_metrics = baseline["metrics"]
        lines += [
            "",
            f"## 基线对比 ({baseline.get('model')})",
            "",
            "| 指标 | 本次模型 | 基线 | 差值 |",
            "|---|---|---|---|",
        ]
        for key in METRIC_LABELS:
            mine = metrics.get(key)
            theirs = base_metrics.get(key)
            delta = None
            if isinstance(mine, (int, float)) and isinstance(theirs, (int, float)):
                delta = f"{mine - theirs:+.4f}"
            lines.append(f"| {METRIC_LABELS[key]} | {_fmt(mine)} | "
                         f"{_fmt(theirs)} | {delta or '-'} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="评测微调后的模型")
    ap.add_argument("--model", default=TEACHER_MODEL,
                    help="待评测的 Ollama 模型名(默认 config.TEACHER_MODEL)")
    ap.add_argument("--baseline", default="",
                    help="基线模型名, 留空则跳过对比")
    ap.add_argument("--baseline-predictions", default="",
                    help="基线模型的已有预测文件, 留空则现调基线模型")
    ap.add_argument("--eval-json", default=str(Paths.EVAL_JSON),
                    help="评测集路径(默认 config.Paths.EVAL_JSON)")
    ap.add_argument("--predictions", default="",
                    help="复用已有预测文件, 不再调模型")
    ap.add_argument("--save-predictions", default="",
                    help="把这次的预测存到这个文件(便于下次复用)")
    ap.add_argument("--host", default=OLLAMA_HOST, help="Ollama 地址")
    ap.add_argument("--timeout", type=int, default=900, help="单条请求超时(秒)")
    ap.add_argument("--workers", type=int, default=2, help="并发请求数")
    ap.add_argument("--num-predict", type=int, default=1200,
                    help="单条最多生成多少 token")
    ap.add_argument("--temperature", type=float, default=0.2, help="采样温度")
    ap.add_argument("--limit", type=int, default=0,
                    help="只评前 N 条(0=全部), 调试用")
    args = ap.parse_args()

    ensure_dirs()
    convs = load_eval_set(Path(args.eval_json))
    if args.limit and args.limit > 0:
        convs = convs[:args.limit]
    samples, prompts = build_samples(convs)
    counts = capability_counts(samples)
    detail = " ".join(f"{cap}={count}" for cap, count in sorted(counts.items()))
    print(f"评测集 {args.eval_json}: {len(samples)} 条 [{detail}]")

    if args.predictions:
        preds = load_predictions(Path(args.predictions), samples)
        print(f"复用预测 {args.predictions}: {len(preds)} 条")
    else:
        print(f"调模型 {args.model} @ {args.host} (并发 {args.workers}, "
              f"超时 {args.timeout}s)")
        preds = collect_predictions(args.model, prompts, samples, args.host,
                                    args.timeout, args.workers,
                                    args.num_predict, args.temperature)
    if args.save_predictions:
        save_predictions(Path(args.save_predictions), args.model, samples, preds)
        print(f"预测已存 {args.save_predictions}")

    metrics = score_samples(samples, preds)
    result = {
        "model": args.model,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eval_set": str(args.eval_json),
        "metrics": metrics,
    }
    if args.baseline:
        if args.baseline_predictions:
            base_preds = load_predictions(Path(args.baseline_predictions), samples)
        else:
            print(f"跑基线 {args.baseline}")
            base_preds = collect_predictions(args.baseline, prompts, samples,
                                             args.host, args.timeout, args.workers,
                                             args.num_predict, args.temperature)
        result["baseline"] = {"model": args.baseline,
                              "metrics": score_samples(samples, base_preds)}

    (Paths.REPORTS / "eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (Paths.REPORTS / "eval.md").write_text(render_markdown(result),
                                           encoding="utf-8")
    print(f"报告已写 {Paths.REPORTS / 'eval.json'}")
    print(f"报告已写 {Paths.REPORTS / 'eval.md'}")
    for key in METRIC_LABELS:
        print(f"  {METRIC_LABELS[key]}: {metrics.get(key)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
