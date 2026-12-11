# -*- coding: utf-8 -*-
"""导出 + 装载 + 冒烟测试。

用法:
    C:\Python311\python.exe scripts\deploy.py \
        --adapter models/hok-text-lora --name hok-qa --quant Q4_K_M

冒烟样本走 D 能力(战术指令)的真实格式: system 用 PROMPT_D, user 用
build_user_prompt("D", ...), 与训练时的输入分布一致 —— 换个格式喂, 测出来
的是"模型会不会聊天", 不是"微调有没有生效"。

注意: 冒烟只验"能加载、能出话、能解析出 JSON", 不验内容对错(那是评测集的活)。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok.config import Paths, ensure_dirs
from hok.models import (export_gguf, export_merged, ollama_create,
                         smoke_test, write_modelfile)
from hok.prompts import PROMPT_D, build_user_prompt

# 退出码
EXIT_OK = 0
EXIT_CREATE_FAILED = 2      # ollama create 失败
EXIT_SMOKE_FAILED = 3       # 冒烟没通过, 不算部署完成

# 冒烟用的合成战况(结构与训练数据一致, 数值随手编的合法值)。
SAMPLE_STATE = {
    "camp1": {"kill_num": 5, "assist_num": 8, "death_num": 3, "gold": 15000,
              "push_tower_num": 2, "kda": 2.6},
    "camp2": {"kill_num": 2, "assist_num": 4, "death_num": 7, "gold": 11000,
              "push_tower_num": 1, "kda": 0.8},
    "players": [],
}


def _resolve(path: str) -> Path:
    """相对路径按仓库根解析(命令行给的是相对仓库根的路径)。"""
    p = Path(path)
    return p if p.is_absolute() else (Paths.ROOT / p)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="专精模型导出 GGUF 并装载进本地 Ollama")
    ap.add_argument("--adapter", default="models/hok-text-lora",
                    help="LoRA adapter 目录")
    ap.add_argument("--base", default="models/Qwen3-4B-Base",
                    help="基座模型目录(合并时用)")
    ap.add_argument("--merged-dir", default=str(Paths.MODELS / "hok-text-merged"),
                    help="合并产物目录; --skip-merge 时直接拿它转 GGUF")
    ap.add_argument("--name", default="hok-qa",
                    help="注册进 Ollama 的模型名(KS 侧 ai.model 必须一致)")
    ap.add_argument("--quant", default="Q4_K_M", help="量化档位")
    ap.add_argument("--skip-merge", action="store_true",
                    help="跳过 LoRA 合并, 直接把现成的模型目录转 GGUF")
    ap.add_argument("--keep-f16", action="store_true",
                    help="保留 f16 中间文件(默认量化成功后删掉)")
    args = ap.parse_args()

    ensure_dirs()
    merged_dir = _resolve(args.merged_dir)

    if not args.skip_merge:
        export_merged(str(_resolve(args.base)), str(_resolve(args.adapter)),
                      str(merged_dir))

    gguf = Paths.MODELS / f"{args.name}.{args.quant}.gguf"
    export_gguf(merged_dir, gguf, args.quant, keep_f16=args.keep_f16)

    mf = write_modelfile(gguf, args.name)
    print(f"Modelfile: {mf}", flush=True)
    if ollama_create(args.name, mf) != 0:
        print("ollama create 失败", file=sys.stderr)
        return EXIT_CREATE_FAILED

    sample = build_user_prompt("D", {"state": SAMPLE_STATE, "action_count": 3})
    result = smoke_test(args.name, sample, system=PROMPT_D)
    print("冒烟结果:", result, flush=True)
    if not result.get("ok"):
        print("冒烟测试未通过, 不算部署完成", file=sys.stderr)
        return EXIT_SMOKE_FAILED
    print(f"部署完成: ollama run {args.name}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
