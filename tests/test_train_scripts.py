"""训练脚本的验收测试。

覆盖四块:
1. brief 原始断言 —— 脚本存在、引用 llamafactory-cli 与训练 YAML、含 nvidia-smi;
2. 路径常量 —— llamafactory-cli 必须是绝对路径, 拼出来的命令用的是 config 里的
   常量, 不是 PATH 上的裸命令名;
3. 显存预检的行为 —— 空闲显存不足会**拒绝启动**并点名该关的程序,
   处在警告区间则只警告不拦; 两条链路的阈值必须不同;
4. 命令拼装 —— 绝对路径的 CLI、cwd 是仓库根、带 CREATE_NO_WINDOW、不用 shell=True。

预检逻辑直接量真实函数, 不用字符串断言冒充行为。
"""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hok import config
from hok.config import Paths
from scripts import train_text, train_vision


def _src(name: str) -> str:
    return (ROOT / "scripts" / name).read_text(encoding="utf-8")


def _fake_gpu_free(monkeypatch, value: int) -> None:
    """把两个脚本里的空闲显存伪造成指定值。

    视觉脚本是从文本脚本 import gpu_free_mib 的, 各自持有一份绑定,
    所以两处都要改 —— 只改一处会漏掉另一条链路。
    """
    monkeypatch.setattr(train_text, "gpu_free_mib", lambda: value)
    monkeypatch.setattr(train_vision, "gpu_free_mib", lambda: value)


def _capture_launch(monkeypatch) -> list:
    """把训练子进程的调用录下来, 不真的开训。返回调用记录列表。"""
    calls = []
    monkeypatch.setattr(
        train_text.subprocess, "run",
        lambda cmd, **kw: calls.append((cmd, kw)) or SimpleNamespace(returncode=0))
    return calls


# ------------------------------------------------------------------ brief 原始断言

def test_train_scripts_exist():
    assert (ROOT / "scripts" / "train_text.py").exists()
    assert (ROOT / "scripts" / "train_vision.py").exists()


def test_train_text_uses_llamafactory_cli():
    src = _src("train_text.py")
    assert "llamafactory-cli" in src
    assert "qwen3_4b_qlora.yaml" in src


def test_train_scripts_check_vram():
    for name in ("train_text.py", "train_vision.py"):
        src = _src(name)
        assert "nvidia-smi" in src


# ------------------------------------------------------------------ 路径常量

def test_llamafactory_cli_constant_is_absolute_path():
    """CLI 常量必须是绝对路径 —— 裸命令名会落到 PATH 上别的解释器。"""
    cli = config.LLAMA_FACTORY_CLI
    assert cli, "LLAMA_FACTORY_CLI 不能为空"
    assert Path(cli).is_absolute(), f"必须是绝对路径: {cli}"
    assert Path(cli).name == "llamafactory-cli.exe"


def test_llamafactory_cli_exists_on_this_machine():
    assert Path(config.LLAMA_FACTORY_CLI).is_file(), (
        f"本机找不到 {config.LLAMA_FACTORY_CLI}")


def test_train_text_reads_cli_from_config():
    """命令行必须取自 config 的常量, 脚本里不许写死路径。"""
    assert "LLAMA_FACTORY_CLI" in _src("train_text.py")
    assert str(config.LLAMA_FACTORY_CLI) not in _src("train_text.py")


def test_train_scripts_never_use_bare_command_name():
    """裸命令名不能当字符串字面量用 —— 会落到 PATH 上别的解释器。"""
    for name in ("train_text.py", "train_vision.py"):
        src = _src(name)
        assert '"llamafactory-cli"' not in src
        assert "'llamafactory-cli'" not in src


def test_train_scripts_never_use_shell_true():
    for name in ("train_text.py", "train_vision.py"):
        assert "shell=True" not in _src(name)


def test_train_text_passes_create_no_window():
    """后台跑批时不能弹出游离 Terminal 窗口。"""
    assert "CREATE_NO_WINDOW" in _src("train_text.py")
    assert "creationflags" in _src("train_text.py")


# ------------------------------------------------------------------ 显存预检行为

def test_gpu_free_mib_reads_real_free_memory():
    """本机有 NVIDIA 显卡, 空闲显存必须查得到(大于 0)。"""
    free = train_text.gpu_free_mib()
    assert isinstance(free, int)
    assert 0 < free <= config.GPU_TOTAL_MIB, (
        f"空闲显存 {free} MiB 不在 (0, {config.GPU_TOTAL_MIB}] 区间")


def test_gpu_free_mib_returns_zero_when_nvidia_smi_fails(monkeypatch):
    """查不到就当 0 —— 宁可保守拒绝, 也不要跑到一半 OOM。"""
    def boom(*a, **kw):
        raise OSError("nvidia-smi 不存在")
    monkeypatch.setattr(train_text.subprocess, "run", boom)
    assert train_text.gpu_free_mib() == 0


def test_text_refuses_to_start_when_vram_too_low(monkeypatch, capsys):
    """空闲显存 0 -> 拒绝启动(退出码 3), 且必须点名该关的程序。"""
    _fake_gpu_free(monkeypatch, 0)
    calls = _capture_launch(monkeypatch)

    rc = train_text.main([])

    assert rc == train_text.EXIT_REFUSED
    assert rc == 3
    err = capsys.readouterr().err
    for app in config.VRAM_CLOSE_APPS:
        assert app in err, f"警告里没点名 {app}"
    assert calls == [], "拒绝启动时不该真的开训"


def test_text_warns_but_continues_in_warning_band(monkeypatch, capsys):
    """处在警告区间(< 5000 但 >= 3500): 警告, 但不拦。"""
    _fake_gpu_free(monkeypatch, 4000)
    calls = _capture_launch(monkeypatch)

    rc = train_text.main(["--dry-run"])

    assert rc == train_text.EXIT_OK
    err = capsys.readouterr().err
    assert "警告" in err
    for app in config.VRAM_CLOSE_APPS:
        assert app in err
    assert calls == [], "干跑不该真的开训"


def test_text_and_vision_use_different_thresholds(monkeypatch):
    """两条链路的底线不同: 3200 MiB 对文本是拒绝, 对视觉只是警告。"""
    _fake_gpu_free(monkeypatch, 3200)
    _capture_launch(monkeypatch)

    assert train_text.main([]) == train_text.EXIT_REFUSED
    assert train_vision.main(["--dry-run"]) == train_text.EXIT_OK


def test_vision_refuses_below_its_own_threshold(monkeypatch, capsys):
    _fake_gpu_free(monkeypatch, 2500)
    rc = train_vision.main([])
    assert rc == train_text.EXIT_REFUSED
    assert "拒绝启动" in capsys.readouterr().err


# ------------------------------------------------------------------ 命令拼装

def test_training_command_uses_absolute_cli_and_repo_root(monkeypatch):
    """训练命令必须是绝对路径的 CLI, cwd 是仓库根(YAML 里是相对路径)。"""
    _fake_gpu_free(monkeypatch, 8000)
    calls = _capture_launch(monkeypatch)

    rc = train_text.main([])

    assert rc == train_text.EXIT_OK
    assert len(calls) == 1
    cmd, kwargs = calls[0]
    assert cmd[0] == config.LLAMA_FACTORY_CLI
    assert Path(cmd[0]).is_absolute()
    assert cmd[1] == "train"
    assert Path(cmd[2]).is_absolute()
    assert Path(cmd[2]).name == "qwen3_4b_qlora.yaml"
    assert Path(cmd[2]).is_file()
    assert Path(kwargs["cwd"]) == Paths.ROOT
    assert kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert kwargs.get("shell", False) is False


def test_dry_run_does_not_launch_training(monkeypatch, capsys):
    """干跑只拼命令, 不开训。"""
    _fake_gpu_free(monkeypatch, 8000)
    calls = _capture_launch(monkeypatch)

    rc = train_text.main(["--dry-run"])

    assert rc == train_text.EXIT_OK
    assert calls == []
    assert "llamafactory-cli.exe" in capsys.readouterr().out


def test_vision_reuses_text_gpu_free_mib():
    """视觉脚本必须复用文本脚本的 gpu_free_mib, 不重复实现两份。"""
    assert train_vision.gpu_free_mib is train_text.gpu_free_mib


def test_vision_uses_its_own_yaml_and_absolute_cli(monkeypatch):
    _fake_gpu_free(monkeypatch, 8000)
    calls = _capture_launch(monkeypatch)

    rc = train_vision.main([])

    assert rc == train_text.EXIT_OK
    cmd, kwargs = calls[0]
    assert cmd[0] == config.LLAMA_FACTORY_CLI
    assert Path(cmd[0]).is_absolute()
    assert Path(cmd[2]).name == "qwen3_vl_2b_qlora.yaml"
    assert Path(cmd[2]).is_file()
    assert Path(kwargs["cwd"]) == Paths.ROOT
    assert kwargs["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert kwargs.get("shell", False) is False


def test_missing_yaml_is_reported_not_crashed(monkeypatch, capsys):
    _fake_gpu_free(monkeypatch, 8000)
    rc = train_text.main(["--yaml", "train/不存在的.yaml"])
    assert rc == train_text.EXIT_YAML_MISSING
    assert "找不到训练配置" in capsys.readouterr().err
