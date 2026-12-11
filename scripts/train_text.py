r"""文本模型 (Qwen3-4B-Base) QLoRA 训练启动脚本。

显存预检是硬门槛: 本机 RTX 4060 Laptop 整卡只有 8188 MiB, Chrome / Edge /
LDPlayer / Word / 微信常驻就吃掉约 2.5 GB, 不清场直接 OOM。
预检调 nvidia-smi 查整卡总量与已用量:
- 空闲 < 5000 MiB 打印警告, 并点名该关掉哪些程序;
- 空闲 < 3500 MiB 直接拒绝启动(退出码 3), 不去赌 OOM。

训练命令走 hok.config.LLAMA_FACTORY_CLI 的绝对路径, 不用 PATH 上的裸
llamafactory-cli —— PATH 上的 python 可能不是 3.11.9, 裸命令可能落到别的
解释器上, 装没装 llamafactory 都不确定。

cwd 设为仓库根: 训练 YAML 里的 model_name_or_path / dataset_dir 是相对路径。

训练是小时级任务, 本脚本不做任何交互式确认(会挂住), 可以直接丢后台跑:
    C:\Python311\python.exe scripts\train_text.py > train_text.log 2>&1
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok import config
from hok.config import Paths, ensure_dirs

# 关掉新建控制台窗口: 历史上后台跑批时开出过 917 个游离 Terminal 窗口。
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 退出码
EXIT_OK = 0
EXIT_REFUSED = 3        # 显存不足, 拒绝启动
EXIT_CLI_MISSING = 4    # 找不到 llamafactory-cli
EXIT_YAML_MISSING = 5   # 找不到训练配置 YAML


def gpu_free_mib() -> int:
    """查 GPU 空闲显存 (MiB)。

    用 nvidia-smi 而不是 torch.cuda: torch 初始化 CUDA context 自己就占掉
    一小块显存, 读出来的不是"训练实际能拿多少"。查不到就返回 0 —— 宁可保守
    拒绝启动, 也不要跑到一半 OOM。
    """
    try:
        res = subprocess.run(
            [config.NVIDIA_SMI,
             "--query-gpu=memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
            creationflags=NO_WINDOW)
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        return int(parts[0]) - int(parts[1])
    except Exception:
        return 0


def check_vram(free_mib: int, warn_mib: int, refuse_mib: int) -> int:
    """显存预检。

    返回 EXIT_OK 表示可以启动, EXIT_REFUSED 表示拒绝启动。
    警告文案必须点名该关哪些程序 —— 只说"显存不足"用户不知道该关什么。
    """
    # flush=True: 后台跑时 stdout 是块缓冲, 不刷新的话日志里 stdout 与 stderr 会错序。
    print(f"显存空闲 {free_mib} MiB / 整卡 {config.GPU_TOTAL_MIB} MiB", flush=True)
    if free_mib >= warn_mib:
        return EXIT_OK
    print(f"警告: 空闲显存不足 {warn_mib} MiB。", file=sys.stderr)
    print("      请先关闭 " + " / ".join(config.VRAM_CLOSE_APPS)
          + " 再重试, 否则大概率 OOM。", file=sys.stderr)
    if free_mib < refuse_mib:
        print(f"拒绝启动: 空闲显存 {free_mib} MiB 低于底线 {refuse_mib} MiB。",
              file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


def resolve_yaml(yaml_arg: str) -> Path:
    """训练 YAML 的相对路径按仓库根解析(训练进程的 cwd 就是仓库根)。"""
    p = Path(yaml_arg)
    return p if p.is_absolute() else (Paths.ROOT / p)


def build_cmd(yaml_path: Path) -> list:
    """拼训练命令。第一项是绝对路径的 llamafactory-cli, 不用裸命令名。"""
    return [config.LLAMA_FACTORY_CLI, "train", str(yaml_path)]


def run_training(yaml_arg: str, dry_run: bool = False) -> int:
    """启动训练。dry_run=True 时只拼命令并打印, 不真的开训。"""
    yaml_path = resolve_yaml(yaml_arg)
    if not yaml_path.is_file():
        print(f"错误: 找不到训练配置 {yaml_path}", file=sys.stderr)
        return EXIT_YAML_MISSING
    if not Path(config.LLAMA_FACTORY_CLI).is_file():
        print(f"错误: 找不到 llamafactory-cli {config.LLAMA_FACTORY_CLI}",
              file=sys.stderr)
        return EXIT_CLI_MISSING

    cmd = build_cmd(yaml_path)
    print("命令: " + subprocess.list2cmdline(cmd), flush=True)
    if dry_run:
        print("干跑: 不启动训练。", flush=True)
        return EXIT_OK

    print(f"开始训练 (cwd={Paths.ROOT}) ...", flush=True)
    return subprocess.run(cmd, cwd=str(Paths.ROOT),
                          creationflags=NO_WINDOW).returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="文本模型 QLoRA 训练(Qwen3-4B-Base)")
    ap.add_argument("--yaml", default="train/qwen3_4b_qlora.yaml",
                    help="训练配置 YAML(相对路径按仓库根解析)")
    ap.add_argument("--dry-run", action="store_true",
                    help="只做显存预检并打印训练命令, 不真的启动训练")
    args = ap.parse_args(argv)

    ensure_dirs()

    free = gpu_free_mib()
    rc = check_vram(free, config.TEXT_VRAM_WARN_MIB, config.TEXT_VRAM_REFUSE_MIB)
    if rc != EXIT_OK:
        return rc

    return run_training(args.yaml, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
