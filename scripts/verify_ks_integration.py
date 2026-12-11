"""KS 接入体检: 读 KS config.json 的 ai 段, 可选真打一次本地 Ollama。

用法:
  # 1) 只检查配置(不联网)
  C:/Python311/python.exe scripts/verify_ks_integration.py

  # 2) 检查配置 + 真打一次 Ollama(走 KS 完全一致的请求体)
  C:/Python311/python.exe scripts/verify_ks_integration.py --probe

  # 3) 打印推荐的 ai 段(直接抄进 KingsInsight/config.json)
  C:/Python311/python.exe scripts/verify_ks_integration.py --print-example

本脚本**只读** KingsInsight 的 config.json, 绝不改它, 也不改 KS 仓库里的任何文件。
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import KS_AI_API_KEY, KS_AI_BASE_URL, KS_AI_MODEL, KS_ROOT
from hok.ks_integration import (ERROR, check_ai_config, format_issues,
                                load_ks_config, probe_ollama,
                                probe_ollama_native, recommended_ai_section,
                                summarize)


def _cfg_value(cfg, key, default):
    """从 config.json 的 ai 段取一个值, 取不到用默认值。"""
    ai = cfg.get("ai")
    if isinstance(ai, dict):
        value = ai.get(key)
        if value not in (None, ""):
            return value
    return default


def main() -> int:
    ap = argparse.ArgumentParser(description="KS 接入体检")
    ap.add_argument("--config", default=str(KS_ROOT / "config.json"),
                    help="KS config.json 路径(默认读 KingsInsight 里的那份)")
    ap.add_argument("--probe", action="store_true",
                    help="真打一次本地 Ollama(会发真实请求, 耗时可达数分钟)")
    ap.add_argument("--model", default=None,
                    help="探测用的模型名(默认取 config.json 的 ai.model)")
    ap.add_argument("--base-url", default=None,
                    help="探测用的 base_url(默认取 config.json 的 ai.base_url)")
    ap.add_argument("--api-key", default=None,
                    help="探测用的 api_key(默认取 config.json 的 ai.api_key)")
    ap.add_argument("--timeout", type=int, default=900,
                    help="探测超时秒数(默认 900)")
    ap.add_argument("--think-false", action="store_true",
                    help="额外在请求体里带 \"think\": false —— 思考型模型关掉思考链用")
    ap.add_argument("--native", action="store_true",
                    help="改走 Ollama 原生端点(/api/generate + think=false), "
                         "用来区分「模型不行」和「KS 的请求形态不行」")
    ap.add_argument("--print-example", action="store_true",
                    help="只打印推荐的 ai 段示例")
    args = ap.parse_args()

    if args.print_example:
        print(json.dumps(recommended_ai_section(), ensure_ascii=False, indent=2))
        return 0

    # ---------- 读配置(只读) ----------
    config_path = Path(args.config)
    print("配置文件: %s" % config_path)
    try:
        cfg = load_ks_config(config_path)
    except Exception as exc:
        print("读配置失败: %s" % exc, file=sys.stderr)
        return 2

    issues = check_ai_config(cfg)
    counts = summarize(issues)
    print("\n== 配置体检 ==")
    print(format_issues(issues))
    print("(错误 %d / 警告 %d / 提示 %d)"
          % (counts[ERROR], counts["警告"], counts["提示"]))

    exit_code = 0
    if counts[ERROR]:
        exit_code = 1

    # ---------- 真实连通性 ----------
    if args.probe:
        base_url = args.base_url or _cfg_value(cfg, "base_url", KS_AI_BASE_URL)
        model = args.model or _cfg_value(cfg, "model", KS_AI_MODEL)
        api_key = args.api_key or _cfg_value(cfg, "api_key", KS_AI_API_KEY)
        extra = {"think": False} if args.think_false else None
        print("\n== 端到端探测 ==")
        if args.native:
            host = str(base_url).rstrip("/")
            if host.endswith("/v1"):
                host = host[:-3]
            print("端点: %s/api/generate (Ollama 原生, think=false)" % host)
            print("模型: %s" % model)
            print("与本项目教师标注(hok.teacher.OllamaTeacher)同一条路径")
            result = probe_ollama_native(model=str(model), host=host,
                                          timeout=args.timeout)
        else:
            print("端点: %s/chat/completions" % str(base_url).rstrip("/"))
            print("模型: %s" % model)
            print("请求体与 KS 的 LLMClient._chat_openai 一致"
                  "(think=false: %s)" % bool(args.think_false))
            result = probe_ollama(base_url=str(base_url), model=str(model),
                                   api_key=str(api_key), timeout=args.timeout,
                                   extra_body=extra)
        print("耗时: %.1fs  HTTP: %s" % (result.elapsed, result.status_code))
        if result.error:
            print("错误: %s" % result.error)
        if result.content:
            print("模型输出片段: %s" % result.content[:600])
        if result.reasoning:
            print("reasoning 片段: %s" % result.reasoning[:300])
        if result.payload is not None:
            print("解析结果: %s"
                  % json.dumps(result.payload, ensure_ascii=False))
        if result.issues:
            print(format_issues(result.issues))
        print("探测结论: %s" % ("通过" if result.ok else "失败"))
        if not result.ok:
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
