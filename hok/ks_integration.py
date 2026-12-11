"""KS 接入校验: 配置体检 + D 能力契约校验 + Ollama 端到端连通性。

KS 侧不需要改代码 —— kingsinsight/ai/client.py 已经支持 OpenAI 兼容协议
(provider="openai" -> POST {base_url}/chat/completions), 所以本模块只做三件事:

1. check_ai_config: 只读 KingsInsight/config.json 的 ai 段, 列出中文可读的问题;
2. check_d_contract: 检查模型返回的结构是否符合 D 能力契约
   ({"actions":[{"priority","action","reason"}]}, action 必须在 10 个合法词表内,
   priority 必须在 P1/P2/P3 内);
3. probe_ollama: 用与 KS **完全一致**的请求体打一次本地 Ollama, 把真实输出交给
   hok.teacher.extract_json 解析, 再过 D 契约 —— 这一步直接证明
   "KS 的 advisor 契约能在本地模型上跑通"。

本模块只读不写: 绝不碰 KingsInsight 仓库里的任何文件。
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from .config import (KS_AI_API_KEY, KS_AI_BASE_URL, KS_AI_MODEL, KS_ROOT,
                     OLLAMA_HOST, TEACHER_MODEL, VALID_ACTIONS,
                     VALID_PRIORITIES)
from .prompts import PROMPT_D, build_user_prompt
from .teacher import OllamaTeacher, TeacherError, extract_json

# 三档结论等级
ERROR = "错误"    # 不改就跑不起来
WARNING = "警告"  # 能跑但大概率出问题
INFO = "提示"      # 不影响运行, 但值得知道

_LEVEL_ORDER = {ERROR: 0, WARNING: 1, INFO: 2}

# 本机地址 —— base_url 指向这些主机时才需要 /v1 后缀
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "0.0.0.0", "::1")


@dataclass
class Issue:
    """一条体检结论。"""

    level: str
    field: str
    message: str

    def __str__(self) -> str:
        return "[%s] %s: %s" % (self.level, self.field, self.message)


@dataclass
class ProbeResult:
    """一次真实连通性探测的结果。"""

    ok: bool
    status_code: Optional[int] = None
    elapsed: float = 0.0
    content: str = ""
    reasoning: str = ""
    error: str = ""
    payload: Optional[Any] = None
    issues: List[Issue] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.level == ERROR)


def load_ks_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """读一份 KS config.json。只读, 绝不写回。

    用 utf-8-sig 读: PowerShell 5.1 的 Set-Content -Encoding UTF8 会写 BOM,
    纯 utf-8 读会直接炸在第一个字符上。
    """
    target = Path(path) if path else (KS_ROOT / "config.json")
    raw = target.read_text(encoding="utf-8-sig")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("config.json 顶层不是对象")
    return data


def recommended_ai_section(model: str = KS_AI_MODEL) -> Dict[str, Any]:
    """KS config.json 里 ai 段的推荐形态(可直接抄进 config.json)。"""
    return {
        "enabled": True,
        "base_url": KS_AI_BASE_URL,
        "api_key": KS_AI_API_KEY,
        "model": model,
        "timeout": 180,
        "advice_interval": 60,
        "advice_actions": 3,
        "max_history": 12,
        "provider": "openai",
    }


def _as_number(value: Any) -> Optional[float]:
    """把配置里的数值字段读成数字; 不是数字返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def check_ai_config(cfg: Dict[str, Any]) -> List[Issue]:
    """检查 KS config.json 的 ai 段能不能接本地 Ollama。

    只看配置本身, 不发任何网络请求, 也不修改任何文件。
    返回问题清单(空列表 = 配好了)。
    """
    issues: List[Issue] = []
    ai = cfg.get("ai")
    if not isinstance(ai, dict):
        issues.append(Issue(
            ERROR, "ai",
            "config.json 顶层没有 ai 段 —— KS 读不到 ai.base_url / ai.model, "
            "建议引擎拿不到模型, 界面显示「未配置」"))
        return issues

    # ---------- enabled ----------
    # app.py: if self.config.get("ai.enabled", True): self.advisor.start()
    # 键缺失时 KS 默认 true, 所以只有显式 false 才是问题。
    if not ai.get("enabled", True):
        issues.append(Issue(
            ERROR, "ai.enabled",
            "ai.enabled 不是 true —— app.py 只在 ai.enabled 为真时才起 advisor "
            "线程, 关掉就完全没有任何战术建议"))

    # ---------- base_url ----------
    base_url = str(ai.get("base_url") or "").strip()
    if not base_url:
        issues.append(Issue(
            ERROR, "ai.base_url",
            "ai.base_url 为空 —— LLMClient.base_url 为空时 configured() 恒为 False, "
            "一次都不会调模型"))
    elif not base_url.startswith(("http://", "https://")):
        issues.append(Issue(
            ERROR, "ai.base_url",
            "ai.base_url=%r 必须以 http:// 或 https:// 开头" % base_url))
    else:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        path = (parsed.path or "").rstrip("/")
        if host in _LOCAL_HOSTS:
            if not path.endswith("/v1"):
                issues.append(Issue(
                    ERROR, "ai.base_url",
                    "ai.base_url=%r 少了 /v1 —— KS 会原样拼成 "
                    "{base_url}/chat/completions, 而 Ollama 的 OpenAI 兼容端点在 "
                    "/v1/chat/completions, 这样打过去是 404" % base_url))
        else:
            issues.append(Issue(
                INFO, "ai.base_url",
                "ai.base_url 指向的是远端服务(%s), 不是本地 Ollama; "
                "要接本地专精模型请用 %s" % (host, KS_AI_BASE_URL)))

    # ---------- api_key ----------
    api_key = str(ai.get("api_key") or "").strip()
    if not api_key:
        issues.append(Issue(
            ERROR, "ai.api_key",
            "ai.api_key 为空 —— Ollama 根本不校验 key, 但 KS 的 "
            "LLMClient.configured() 要求 api_key 与 base_url 都非空才算已配置, "
            "界面会一直显示「未配置」, 建议线程每次都直接跳过"))
    elif api_key.startswith("@"):
        issues.append(Issue(
            ERROR, "ai.api_key",
            "ai.api_key 以 @ 开头 —— KS 的 resolve_key() 会把它当成"
            "「去本机登录态取 token」的别名, 本地 Ollama 没有这种别名, "
            "取不到就是空串 -> 判定未配置; 请填任意非空字面量, 例如 \"ollama\""))

    # ---------- model ----------
    model = str(ai.get("model") or "").strip()
    if not model:
        issues.append(Issue(
            ERROR, "ai.model",
            "ai.model 为空 —— 会回落到 KS 的默认值 deepseek-chat, "
            "本地 Ollama 里没有这个模型, 请求必然 404"))

    # ---------- provider ----------
    provider = str(ai.get("provider") or "openai").strip().lower()
    if provider == "anthropic":
        issues.append(Issue(
            ERROR, "ai.provider",
            "ai.provider 是 anthropic —— KS 会改打 {base_url}/messages, "
            "Ollama 不提供这个端点; 接本地模型必须用 openai"))
    elif provider != "openai":
        issues.append(Issue(
            INFO, "ai.provider",
            "ai.provider=%r 不是 openai —— KS 的 LLMClient 会把未知值回落成 "
            "openai, 行为上没问题, 但建议显式写 openai" % provider))

    # ---------- timeout ----------
    timeout = _as_number(ai.get("timeout", 20))
    if timeout is None:
        issues.append(Issue(
            ERROR, "ai.timeout", "ai.timeout 必须是正数"))
    elif timeout <= 0:
        issues.append(Issue(
            ERROR, "ai.timeout", "ai.timeout=%r 必须是正数" % ai.get("timeout")))
    elif timeout < 120:
        issues.append(Issue(
            WARNING, "ai.timeout",
            "ai.timeout=%r 偏小 —— 它直接当 requests 的超时用; 本地 26B 模型"
            "冷启动实测 67s+, GPU 被占用时更久, 建议 >= 120" % ai.get("timeout")))

    # ---------- advice_interval ----------
    interval = _as_number(ai.get("advice_interval", 20))
    if interval is None or interval <= 0:
        issues.append(Issue(
            ERROR, "ai.advice_interval", "ai.advice_interval 必须是正数"))
    elif interval < 60:
        issues.append(Issue(
            INFO, "ai.advice_interval",
            "ai.advice_interval=%r —— 本地大模型单次推理就要 20~70s, "
            "建议线程是串行的, 实际出建议的节奏会被推理耗时拉长(建议 60~120)"
            % ai.get("advice_interval")))

    # ---------- advice_actions ----------
    count = _as_number(ai.get("advice_actions", 3))
    if count is None or count < 1:
        issues.append(Issue(
            ERROR, "ai.advice_actions",
            "ai.advice_actions 必须 >= 1 —— Advisor 会把动作数截到 action_count, "
            "0 条等于没有建议"))

    # ---------- max_history ----------
    if "max_history" in ai:
        issues.append(Issue(
            INFO, "ai.max_history",
            "ai.max_history 目前不生效 —— app.py 构造 Advisor 时只传了 interval "
            "和 action_count, 没传 max_history, 实际用的是 Advisor 自己的默认值 12 "
            "(以当前 KingsInsight 代码为准)"))

    return issues


def check_d_contract(payload: Any,
                     expected_count: Optional[int] = None) -> List[Issue]:
    """检查解析出来的结构是否符合 D 能力契约。

    契约: {"actions":[{"priority":"P1","action":"动作名","reason":"..."}]}
    action 必须在 VALID_ACTIONS(10 个词)内, priority 必须在 P1/P2/P3 内。
    """
    issues: List[Issue] = []
    if not isinstance(payload, dict):
        issues.append(Issue(
            ERROR, "根节点",
            "D 契约要求根节点是对象 {\"actions\": [...]}, 实际是 %s"
            % type(payload).__name__))
        return issues

    actions = payload.get("actions")
    if not isinstance(actions, list):
        issues.append(Issue(
            ERROR, "actions",
            "actions 必须是数组, 实际是 %s" % type(actions).__name__))
        return issues
    if not actions:
        issues.append(Issue(ERROR, "actions", "actions 是空数组 —— 没有可执行指令"))
        return issues

    order = {"P1": 1, "P2": 2, "P3": 3}
    seen_priorities: List[str] = []
    for index, item in enumerate(actions):
        label = "actions[%d]" % index
        if not isinstance(item, dict):
            issues.append(Issue(
                ERROR, label,
                "每一项必须是对象, 实际是 %s" % type(item).__name__))
            continue

        action = str(item.get("action") or "").strip()
        if not action:
            issues.append(Issue(ERROR, label + ".action", "action 缺失"))
        elif action not in VALID_ACTIONS:
            issues.append(Issue(
                ERROR, label + ".action",
                "action=%r 不在合法词表内(只能是: %s)"
                % (action, " / ".join(sorted(VALID_ACTIONS)))))

        priority = str(item.get("priority") or "").strip()
        if not priority:
            issues.append(Issue(ERROR, label + ".priority", "priority 缺失"))
        elif priority not in VALID_PRIORITIES:
            issues.append(Issue(
                ERROR, label + ".priority",
                "priority=%r 不在 P1/P2/P3 内" % priority))
        else:
            seen_priorities.append(priority)

        reason = item.get("reason")
        if reason is None or not str(reason).strip():
            issues.append(Issue(
                ERROR, label + ".reason", "reason 缺失或为空"))
        elif len(str(reason)) > 30:
            issues.append(Issue(
                WARNING, label + ".reason",
                "reason 有 %d 个字, 提示词要求不超过 30 字" % len(str(reason))))

    if seen_priorities:
        seq = [order[p] for p in seen_priorities]
        if seq != sorted(seq):
            issues.append(Issue(
                INFO, "actions",
                "优先级没有从高到低排序(%s), 提示词要求按优先级降序"
                % " -> ".join(seen_priorities)))

    if expected_count is not None and len(actions) != expected_count:
        issues.append(Issue(
            WARNING, "actions",
            "返回了 %d 条, 期望 %d 条(提示词要求数量严格等于用户要求的条数)"
            % (len(actions), expected_count)))

    return issues


def build_probe_user_prompt(action_count: int = 3) -> str:
    """构造与训练时同构的 D 类 user 消息(走 hok.prompts.build_user_prompt)。

    故意复用训练侧的拼装函数: 这样验证的是「训练时喂给模型的形态」在本地
    模型上也能吃下, 而不是另写一段文案。
    """
    state = {
        "camp1": {
            "kill_num": 3, "assist_num": 4, "death_num": 1, "gold": 12800,
            "push_tower_num": 1, "kda": 3.0,
            "kill_big_dragon_num": 0, "kill_dark_tyrant_num": 1,
            "kill_tyrant_num": 0,
            "players": [
                {"hero_name": "澜", "position_desc": "打野", "camp": 1,
                 "kill_num": 2, "death_num": 0, "assist_num": 3, "gold": 3200,
                 "hurt_total": 28000, "be_hurt_total": 19000,
                 "participation_rate": 0.72},
                {"hero_name": "吕布", "position_desc": "对抗路", "camp": 1,
                 "kill_num": 1, "death_num": 1, "assist_num": 1, "gold": 2900,
                 "hurt_total": 24000, "be_hurt_total": 26000,
                 "participation_rate": 0.55},
            ],
        },
        "camp2": {
            "kill_num": 2, "assist_num": 3, "death_num": 3, "gold": 11200,
            "push_tower_num": 0, "kda": 2.0,
            "kill_big_dragon_num": 0, "kill_dark_tyrant_num": 0,
            "kill_tyrant_num": 0,
            "players": [
                {"hero_name": "孙悟空", "position_desc": "打野", "camp": 2,
                 "kill_num": 1, "death_num": 1, "assist_num": 2, "gold": 2900,
                 "hurt_total": 21000, "be_hurt_total": 20000,
                 "participation_rate": 0.48},
            ],
        },
    }
    payload = {
        "state": state,
        "recent_events": ["10:35 我方打野击杀敌方射手", "10:52 敌方开龙"],
        "action_count": action_count,
    }
    return build_user_prompt("D", payload)


def probe_ollama(base_url: str = KS_AI_BASE_URL, model: str = KS_AI_MODEL,
                 api_key: str = KS_AI_API_KEY, timeout: int = 900,
                 action_count: int = 3,
                 extra_body: Optional[Dict[str, Any]] = None) -> ProbeResult:
    """按 KS 的请求体打一次本地 Ollama, 并校验返回是否满足 D 契约。

    请求体与 kingsinsight/ai/client.py 的 _chat_openai 保持一致
    (model / messages / temperature / max_tokens / stream / Bearer 头),
    所以这里跑通, KS 的 advisor 就能拿到同样的响应。
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": PROMPT_D},
            {"role": "user", "content": build_probe_user_prompt(action_count)},
        ],
        "temperature": 0.6,
        "max_tokens": 600,
        "stream": False,
    }
    if extra_body:
        body.update(extra_body)
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
    }

    started = time.time()
    try:
        resp = requests.post(url, json=body, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        return ProbeResult(ok=False, elapsed=time.time() - started,
                           error="请求失败: %s" % exc)
    elapsed = time.time() - started

    if resp.status_code != 200:
        return ProbeResult(ok=False, status_code=resp.status_code,
                           elapsed=elapsed,
                           error="HTTP %s: %s" % (resp.status_code, resp.text[:300]))
    try:
        data = resp.json()
    except ValueError as exc:
        return ProbeResult(ok=False, status_code=resp.status_code,
                           elapsed=elapsed,
                           error="响应不是 JSON: %s" % exc)
    if not isinstance(data, dict):
        return ProbeResult(ok=False, status_code=resp.status_code,
                           elapsed=elapsed, error="响应顶层不是对象")

    choices = data.get("choices") or []
    message: Dict[str, Any] = {}
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning")
                    or message.get("reasoning_content") or "").strip()
    raw = {
        "url": url,
        "model": model,
        "request_body": body,
        "status": resp.status_code,
        "elapsed_sec": round(elapsed, 1),
        "message": message,
        "response_meta": {k: v for k, v in data.items() if k != "choices"},
    }

    if not content:
        hint = ""
        if reasoning:
            hint = (" —— 内容被写进了 reasoning 字段, 说明模型在思考链上把预算"
                    "烧完了(KS 的客户端不会发 think=False, 这是本地部署必须"
                    "先解决的问题)")
        return ProbeResult(
            ok=False, status_code=resp.status_code, elapsed=elapsed,
            content=content, reasoning=reasoning, raw=raw,
            error="模型返回了空内容%s" % hint,
            issues=[Issue(ERROR, "choices[0].message.content",
                          "模型没有返回正文 —— KS 的 advisor 会因此拿到 None, "
                          "界面上一条建议都不会出")])

    parsed = extract_json(content)
    if parsed is None:
        return ProbeResult(
            ok=False, status_code=resp.status_code, elapsed=elapsed,
            content=content, reasoning=reasoning, raw=raw,
            error="输出里抠不出 JSON",
            issues=[Issue(ERROR, "choices[0].message.content",
                          "hok.teacher.extract_json 解析不了这段输出, "
                          "KS 的 chat_json 同样会返回 None")])

    issues = check_d_contract(parsed, expected_count=action_count)
    ok = not any(i.level == ERROR for i in issues)
    return ProbeResult(ok=ok, status_code=resp.status_code, elapsed=elapsed,
                       content=content, reasoning=reasoning, payload=parsed,
                       issues=issues, raw=raw)


def probe_ollama_native(model: str = TEACHER_MODEL, host: str = OLLAMA_HOST,
                         timeout: int = 900, action_count: int = 3) -> ProbeResult:
    """用 Ollama 原生端点(/api/generate + think=false)探测 D 契约。

    这条路径与本项目的教师标注(hok.teacher.OllamaTeacher)完全一致, 是
    思考型模型(如 gemma4:26b)唯一能出正文的路径 —— KS 走的 OpenAI 兼容
    路径发不了 think=false, 实测 /v1/chat/completions 会忽略这个字段。
    有了这条对照路径, 才能把「模型不行」和「请求形态不行」分开。
    """
    teacher = OllamaTeacher(model=model, host=host, timeout=timeout)
    started = time.time()
    try:
        content = teacher.generate(PROMPT_D,
                                   build_probe_user_prompt(action_count))
    except TeacherError as exc:
        return ProbeResult(ok=False, elapsed=time.time() - started,
                           error="原生端点调用失败: %s" % exc)
    elapsed = time.time() - started
    raw = {
        "url": host.rstrip("/") + "/api/generate",
        "model": model,
        "think": False,
        "elapsed_sec": round(elapsed, 1),
    }
    if not (content or "").strip():
        return ProbeResult(
            ok=False, elapsed=elapsed, content=content or "", raw=raw,
            error="模型返回了空内容",
            issues=[Issue(ERROR, "response", "原生端点也返回了空内容")])
    parsed = extract_json(content)
    if parsed is None:
        return ProbeResult(
            ok=False, elapsed=elapsed, content=content, raw=raw,
            error="输出里抠不出 JSON",
            issues=[Issue(ERROR, "response",
                          "hok.teacher.extract_json 解析不了这段输出")])
    issues = check_d_contract(parsed, expected_count=action_count)
    ok = not any(i.level == ERROR for i in issues)
    return ProbeResult(ok=ok, elapsed=elapsed, content=content, payload=parsed,
                       issues=issues, raw=raw)


def format_issues(issues: List[Issue]) -> str:
    """把问题清单排成中文可读的多行文本。"""
    if not issues:
        return "没有发现问题。"
    ordered = sorted(issues, key=lambda i: _LEVEL_ORDER.get(i.level, 9))
    lines = ["共 %d 条结论:" % len(ordered)]
    for issue in ordered:
        lines.append("  " + str(issue))
    return "\n".join(lines)


def summarize(issues: List[Issue]) -> Dict[str, int]:
    """统计各等级条数。"""
    counts = {ERROR: 0, WARNING: 0, INFO: 0}
    for issue in issues:
        counts[issue.level] = counts.get(issue.level, 0) + 1
    return counts
