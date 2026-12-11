"""教师模型调用：本地 Ollama gemma4:26b。

gemma4:26b 是思考模型：必须关掉思考链（think=False），否则推理过程会把
num_predict 的预算全部烧光，最终 response 为空（实测 done_reason=length、
response 长度 0）。关掉后实测热调用 ~22 s、冷启动 ~67 s（开着思考链是 136~178 s），
3000 条串行约 18~56 小时，仍然必须支持断点续跑。

本模块只负责"一次同步问一句"，重试、并发、落盘由调用方（scripts/run_teacher.py）负责。
"""
import json
import re
from typing import Any, Dict, Iterator, Optional

import requests

from .config import OLLAMA_HOST, TEACHER_MODEL, VALID_ACTIONS
from .prompts import (PROMPT_A, PROMPT_B, PROMPT_C, PROMPT_D,
                      build_user_prompt)

_FENCE = chr(96) * 3
_FENCE_RE = re.compile(
    re.escape(_FENCE) + r"(?:json)?\s*(.+?)" + re.escape(_FENCE), re.S)

_OPENERS = ("{", "[")
_CLOSERS = ("}", "]")


class TeacherError(RuntimeError):
    """教师模型调用失败。"""


def _iter_json_blocks(text: str) -> Iterator[str]:
    """按出现顺序产出每一个括号配平的片段（字符串里的括号不算边界）。

    不能用 find/rfind 截: 那样会把两个独立对象拼在一起("{\"a\":1}\n{\"b\":2}"
    被截成 "{\"a\":1}\n{\"b\":2}", 解析必失败)。
    """
    i, n = 0, len(text)
    while i < n:
        if text[i] not in _OPENERS:
            i += 1
            continue
        depth = 0
        in_string = False
        escaped = False
        j = i
        while j < n:
            ch = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in _OPENERS:
                depth += 1
            elif ch in _CLOSERS:
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j < n and depth == 0:
            yield text[i:j + 1]
            i = j + 1
            continue
        i += 1


def extract_json(text: str) -> Optional[Any]:
    """从模型输出稳健地抠出 JSON。顺序：fence -> 整体 -> 首个括号区间。"""
    if not text:
        return None
    raw = text.strip()
    candidates = []
    fenced = _FENCE_RE.search(raw)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(raw)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    for block in _iter_json_blocks(raw):
        try:
            return json.loads(block)
        except ValueError:
            continue
    return None


class OllamaTeacher:
    def __init__(self, model: str = TEACHER_MODEL, host: str = OLLAMA_HOST,
                 timeout: int = 900):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def generate(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "prompt": f"{system}\n\n{user}",
            "stream": False,
            # gemma4:26b 是思考模型: 不关掉思考链, 它的推理会把 num_predict
            # 的预算全部烧光, 最终 response 为空(实测 done_reason=length,
            # response_len=0)。关掉后直接出答案, 单条从 136 s 降到 22 s。
            "think": False,
            "options": {"temperature": 0.3, "num_predict": 1200,
                        # 不显式给 num_ctx 时 Ollama 用模型自带的 262144,
                        # llama.cpp 要按这个上限预留 KV cache —— 26B 模型在
                        # 8GB 显卡上直接把显存/带宽吃光, 实测单条标注飙到
                        # 60 秒。本项目最长 prompt(B 类紧凑渲染后)也就 2 千
                        # 多字符(约 500 token), 8192 已是 16 倍余量 —— 再高只是
                        # 白占 KV cache: 实测 32768 时 3 并发就把 32G 内存吃到
                        # 只剩 3G, 想提并发就会被 OOM 卡住。
                        "num_ctx": 8192},
        }
        try:
            resp = requests.post(f"{self.host}/api/generate", json=body,
                                 timeout=self.timeout)
        except requests.RequestException as exc:
            raise TeacherError(f"teacher request failed: {exc}") from exc
        if resp.status_code != 200:
            raise TeacherError(f"teacher HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise TeacherError(
                f"teacher returned non-JSON body: {resp.text[:200]}") from exc
        if not isinstance(payload, dict):
            raise TeacherError("teacher returned unexpected JSON shape")
        if payload.get("done_reason") == "length":
            # 截断的输出必然不是完整 JSON, 静默返回会让样本被当成"解析失败"
            # 悄悄丢掉 —— 这里显式报错, 让调用方看得见。
            raise TeacherError(
                "teacher output truncated (done_reason=length): "
                f"generated {payload.get('eval_count')} tokens")
        return payload.get("response", "") or ""


def _pick_legal_action(text: str) -> Optional[str]:
    """从自由文本里挑出一个合法动作词。

    多个合法词都出现时, 取在文本里出现得最早的那个(同一位置再按字典序),
    这样结果与进程无关 —— VALID_ACTIONS 是 frozenset, 迭代顺序随
    PYTHONHASHSEED 变, 直接遍历会让每次进程挑到不同的词。
    """
    best = None
    best_pos = None
    for action in sorted(VALID_ACTIONS):
        pos = text.find(action)
        if pos == -1:
            continue
        if best_pos is None or pos < best_pos:
            best, best_pos = action, pos
    return best


def _normalize_d_actions(target: Any) -> Optional[Dict[str, Any]]:
    """把 D 类 target 的 action 字段收敛到合法动作词表。

    教师的 prompt 里有 10 个合法动作, 但本地 26B 模型有时会把整句话塞进
    action 字段(实测 8/13 条 D 样本的 action 不在词表内)。
    这里做确定性修复: 整串就是合法动作 -> 保留; 串里包含某个合法动作 ->
    提取出来; 都没有 -> 判为不可用(返回 None), 交给调用方跳过。
    """
    if not isinstance(target, dict):
        return None
    actions = target.get("actions")
    if not isinstance(actions, list):
        return None
    fixed = []
    for item in actions:
        if not isinstance(item, dict):
            continue
        action = str(item.get("action") or "").strip()
        if action in VALID_ACTIONS:
            hit = action
        else:
            hit = _pick_legal_action(action)
        if hit is None:
            continue
        new_item = dict(item)
        new_item["action"] = hit
        fixed.append(new_item)
    if not fixed:
        return None
    out = dict(target)
    out["actions"] = fixed
    return out


def label_sample(sample: Dict[str, Any], capability: str,
                 teacher: OllamaTeacher) -> Optional[Dict[str, Any]]:
    """对一条样本做教师标注。解析失败返回 None。"""
    # 先构造 user: build_user_prompt 对未知 capability 抛 ValueError,
    # 与 hok.prompts 的约定一致, 不让下面查表抛 KeyError。
    user = build_user_prompt(capability, sample)
    system = {"A": PROMPT_A, "B": PROMPT_B, "C": PROMPT_C,
              "D": PROMPT_D}[capability]
    raw = teacher.generate(system, user)
    target = extract_json(raw)
    if target is None:
        # A 类提示词要求输出纯中文而不是 JSON, 文本本身就是答案。
        # 这里直接丢掉会白白扔掉全部 A 类训练数据, 所以把原文当答案。
        if capability != "A" or not (raw or "").strip():
            return None
        target = {"answer": raw.strip()}
    if capability == "A" and isinstance(target, str):
        target = {"answer": target}
    if capability == "D":
        target = _normalize_d_actions(target)
        if target is None:
            # action 字段里找不到任何合法动作 -> 本条不可用
            return None
    return {
        "sample_id": sample.get("sample_id"),
        "capability": capability,
        "input": sample,
        "target": target,
        "raw": raw,
    }
