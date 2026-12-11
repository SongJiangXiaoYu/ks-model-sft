# -*- coding: utf-8 -*-
"""LoRA 合并 -> GGUF 导出 -> Ollama 装载 -> 推理冒烟测试。

链路四步:
  1. export_merged   : llamafactory-cli export 把 LoRA 合并进基座(纯 CPU, 不吃显存)
  2. export_gguf     : llama.cpp 的 convert_hf_to_gguf.py 转 f16, 再 llama-quantize 量化
  3. ollama_create   : 用 Modelfile 把量化模型注册进本地 Ollama
  4. smoke_test      : 喂一条样本, 验输出能抠出合法 JSON

工具链在 third_party/ 下(已 gitignore), 路径一律取自 hok/config.py —— 本模块
不硬编码任何路径。
"""
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .config import (GGUF_CONVERT_FALLBACK_URL, GGUF_CONVERT_SCRIPT,
                     LLAMA_FACTORY_CLI, LLAMA_QUANTIZE_EXE, OLLAMA_EXE,
                     OLLAMA_HOST, PYTHON, Paths)

# 关掉新建控制台窗口: 后台跑批时历史上开出过几百个游离 Terminal 窗口。
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Ollama 冒烟/生成的超时(秒)。4B 模型冷启动要加载权重, 给得宽一点。
OLLAMA_TIMEOUT = 900

# qwen3 对话模板(Ollama Modelfile 的 TEMPLATE 字段)。
# 只用 ChatML 的三段: system / user / assistant, 与训练时的模板一致。
QWEN3_TEMPLATE = (
    "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
    "{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n"
    "<|im_start|>assistant\n{{ .Response }}<|im_end|>\n{{ end }}"
)


def _run(cmd, cwd: Optional[str] = None) -> int:
    """跑一条外部命令, 返回返回码。

    禁用 shell=True: 命令里的路径可能带空格或中文, 交给 shell 转义迟早出事;
    一律用参数数组, 由 Python 自己拼命令行。
    """
    argv: List[str] = [str(c) for c in cmd]
    print("命令: " + subprocess.list2cmdline(argv), flush=True)
    return subprocess.run(argv, cwd=cwd, check=False,
                          creationflags=NO_WINDOW).returncode


def export_merged(base: str, adapter: str, out: str) -> Path:
    """把 LoRA 合并进基座, 产物是一个完整的 HF 模型目录。

    走 llamafactory-cli 的 export 子命令, 用绝对路径(config.LLAMA_FACTORY_CLI),
    不用 PATH 上的裸命令名 —— PATH 上的 python 可能不是 3.11.9。
    合并固定在 CPU 上: 本机整卡显存只有 8 GB, Ollama 常驻就吃掉大半。
    """
    base_dir = Path(base)
    adapter_dir = Path(adapter)
    out_dir = Path(out)
    if not base_dir.is_dir():
        raise RuntimeError(f"找不到基座模型目录: {base_dir}")
    if not adapter_dir.is_dir():
        raise RuntimeError(f"找不到 LoRA adapter 目录: {adapter_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = _run([
        LLAMA_FACTORY_CLI, "export",
        "--model_name_or_path", str(base_dir),
        "--adapter_name_or_path", str(adapter_dir),
        "--template", "qwen3",
        "--finetuning_type", "lora",
        "--export_dir", str(out_dir),
        "--export_size", "4",
        "--export_device", "cpu",
    ], cwd=str(Paths.ROOT))
    if rc != 0:
        raise RuntimeError(f"LoRA 合并失败, 返回码 {rc}")
    return out_dir


def _ensure_converter() -> Path:
    """确保 GGUF 转换器在位。

    文件已经存在就直接用 —— third_party/ 是工具目录, 平时不会被动。
    不存在才走 ghproxy 兜底下载。注意只补 convert_hf_to_gguf.py 一个文件
    并不够用: 它还依赖同目录的 conversion/ 包与 gguf-py/, 三者必须同版本,
    缺了要在报错里点清楚, 别让人对着 ImportError 猜。
    """
    convert = Path(GGUF_CONVERT_SCRIPT)
    if convert.exists():
        return convert
    convert.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(GGUF_CONVERT_FALLBACK_URL, timeout=120)
        resp.raise_for_status()
        convert.write_text(resp.text, encoding="utf-8")
    except Exception as exc:
        raise RuntimeError(
            f"缺少 GGUF 转换器 {convert}, 兜底下载也失败: {exc}。"
            f"完整工具链需要 convert_hf_to_gguf.py + conversion/ 包 + "
            f"gguf-py/ 三个同版本文件") from exc
    return convert


def export_gguf(merged: Path, out: Path, quant: str = "Q4_K_M",
                keep_f16: bool = False) -> Path:
    """把 HF 模型目录转成 GGUF 并量化, 返回量化产物路径。

    两步走: 先转 f16(无损), 再用 llama-quantize 压成目标档位。
    f16 中间文件比量化产物大一倍(4B 模型 8 GB vs 4 GB), 量化成功后默认删掉,
    需要留着重新量化就传 keep_f16=True。
    """
    merged = Path(merged)
    out = Path(out)
    if not merged.is_dir():
        raise RuntimeError(f"找不到待转换的模型目录: {merged}")
    out.parent.mkdir(parents=True, exist_ok=True)

    convert = _ensure_converter()
    quantize = Path(LLAMA_QUANTIZE_EXE)
    if not quantize.exists():
        raise RuntimeError(
            f"缺少量化器 {quantize}。请把 llama.cpp 的 Windows 预编译版解压到 "
            f"{quantize.parent}, 或改用 llama-cpp-python 的 Python 侧量化。")

    f16 = out.with_suffix(".f16.gguf")
    rc = _run([PYTHON, str(convert), str(merged),
               "--outfile", str(f16), "--outtype", "f16"])
    if rc != 0:
        raise RuntimeError(f"GGUF 转换失败, 返回码 {rc}")

    rc = _run([str(quantize), str(f16), str(out), quant])
    if rc != 0:
        raise RuntimeError(f"量化失败, 返回码 {rc}")

    if not keep_f16 and f16.exists():
        f16.unlink()
        print(f"已清理 f16 中间文件: {f16}", flush=True)
    return out


def write_modelfile(gguf: Path, name: str, num_ctx: int = 4096) -> Path:
    """写 Ollama Modelfile, 返回 Modelfile 路径。

    FROM 用的是相对路径 ./<文件名>, 所以 Modelfile 必须和 gguf 放同一个目录,
    否则 ollama create 解析不出模型文件。落在 gguf 旁边而不是仓库根:
    仓库根是 git 管的源码树, 而 gguf 一般在 models/ 下(已 gitignore)。
    """
    gguf = Path(gguf)
    path = gguf.parent / f"Modelfile.{name}"
    path.write_text(
        f"# ollama create {name}\n"
        f"FROM ./{gguf.name}\n"
        f"PARAMETER num_ctx {num_ctx}\n"
        f"PARAMETER temperature 0.3\n"
        f'TEMPLATE """{QWEN3_TEMPLATE}"""\n',
        encoding="utf-8")
    return path


def _ollama_cmd() -> List[str]:
    """ollama 可执行文件: 优先用 config 里的绝对路径, 没有就退回 PATH 命令名。"""
    exe = Path(OLLAMA_EXE)
    return [str(exe)] if exe.exists() else ["ollama"]


def ollama_create(name: str, modelfile: Path) -> int:
    """把 Modelfile 注册进本地 Ollama, 返回码 0 表示成功。"""
    return _run(_ollama_cmd() + ["create", name, "-f", str(modelfile)])


def smoke_test(model: str, sample: str,
                system: Optional[str] = None) -> Dict[str, Any]:
    """喂一条样本, 验输出能抠出合法 JSON。返回 {"ok": bool, ...}。

    请求体必须带 think=False: 思考模型(如 gemma4:26b)会把 num_predict 的预算
    全烧在推理链上, 最终 response 为空(实测 done_reason=length)。
    对非思考模型这个字段无害, 会被 Ollama 忽略。

    system 是可选的 system 提示词: 训练时 D 能力的 system 段是 PROMPT_D,
    冒烟要还原同一个输入分布, 才能测出"微调有没有生效"。
    Ollama 的 /api/generate 支持顶层 system 字段。

    ok=True 的判据是"能解析出 JSON", 不校验内容 —— 内容对不对由评测集管。
    """
    body = {
        "model": model,
        "prompt": sample,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": 600},
    }
    if system:
        body["system"] = system
    try:
        resp = requests.post(f"{OLLAMA_HOST}/api/generate", json=body,
                             timeout=OLLAMA_TIMEOUT)
    except requests.RequestException as exc:
        return {"ok": False, "error": str(exc)}
    if resp.status_code != 200:
        return {"ok": False, "error": f"HTTP {resp.status_code}",
                "raw": resp.text[:500]}
    try:
        payload = resp.json()
    except ValueError:
        return {"ok": False, "error": "Ollama 返回的不是 JSON",
                "raw": resp.text[:500]}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "Ollama 返回的 JSON 结构异常"}
    text = payload.get("response") or ""
    from .teacher import extract_json
    parsed = extract_json(text)
    return {
        "ok": parsed is not None,
        "raw": text,
        "parsed": parsed,
        "done_reason": payload.get("done_reason"),
        "eval_count": payload.get("eval_count"),
    }
