r"""视觉模型 (Qwen3-VL-2B-Instruct) QLoRA 训练启动脚本。

2B 基座 + 冻结视觉塔/多模态投影器(本机 8GB 显存放不开)。

显存预检与文本模型同源: 调 nvidia-smi 查整卡总量与已用量,
空闲 < 4500 MiB 打印警告并点名该关掉哪些程序,
空闲 < 3000 MiB 直接拒绝启动(退出码 3), 不去赌 OOM。

gpu_free_mib / check_vram / run_training 直接复用 scripts/train_text.py 的实现,
不重复实现两份 —— 两条链路的预检口径必须一致。

训练是小时级任务, 本脚本不做任何交互式确认(会挂住), 可以直接丢后台跑:
    C:\Python311\python.exe scripts\train_vision.py > train_vision.log 2>&1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok import config
from hok.config import ensure_dirs
from scripts.train_text import (EXIT_OK, check_vram, gpu_free_mib,
                                run_training)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="视觉模型 QLoRA 训练(Qwen3-VL-2B-Instruct)")
    ap.add_argument("--yaml", default="train/qwen3_vl_2b_qlora.yaml",
                    help="训练配置 YAML(相对路径按仓库根解析)")
    ap.add_argument("--dry-run", action="store_true",
                    help="只做显存预检并打印训练命令, 不真的启动训练")
    args = ap.parse_args(argv)

    ensure_dirs()

    free = gpu_free_mib()
    rc = check_vram(free, config.VISION_VRAM_WARN_MIB,
                    config.VISION_VRAM_REFUSE_MIB)
    if rc != EXIT_OK:
        return rc

    return run_training(args.yaml, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
