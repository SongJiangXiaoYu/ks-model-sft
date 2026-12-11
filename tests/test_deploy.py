# -*- coding: utf-8 -*-
"""部署链路(LoRA 合并 -> GGUF -> Ollama)的测试。

只测纯逻辑: 命令拼装、Modelfile 内容、请求体字段。
真实跑转换/量化/Ollama 装载太重(4B 模型 f16 中间文件 8 GB), 属于冒烟验证,
由 scripts/deploy.py 与报告里的手工步骤覆盖。
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hok import config
from hok import models


def test_modelfile_contains_from_and_params(tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"stub")
    mf = models.write_modelfile(gguf, "hok-qa", num_ctx=4096)
    text = mf.read_text(encoding="utf-8")
    assert "FROM ./m.gguf" in text
    assert "PARAMETER num_ctx 4096" in text
    assert "hok-qa" in text


def test_modelfile_uses_qwen3_template(tmp_path):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"stub")
    mf = models.write_modelfile(gguf, "hok-qa")
    assert "{{" in mf.read_text(encoding="utf-8")


def test_deploy_script_exists():
    assert (Path(__file__).resolve().parents[1] / "scripts" / "deploy.py").exists()


def test_modelfile_written_beside_gguf(tmp_path):
    """FROM 是相对路径, Modelfile 必须和 gguf 同目录, 否则 ollama create 找不到文件。"""
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"stub")
    mf = models.write_modelfile(gguf, "hok-qa")
    assert mf.parent == gguf.parent
    assert mf.name == "Modelfile.hok-qa"


def test_modelfile_does_not_leak_into_repo_root(tmp_path):
    """Modelfile 不能落在仓库根, 那里是 git 管的源码树。"""
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"stub")
    mf = models.write_modelfile(gguf, "hok-qa")
    assert config.Paths.ROOT not in mf.parents


def test_export_merged_uses_absolute_llamafactory_cli(monkeypatch, tmp_path):
    """必须用绝对路径的 llamafactory-cli: PATH 上的 python 可能不是 3.11.9。"""
    calls = []

    def fake_run(cmd, cwd=None):
        calls.append([str(c) for c in cmd])
        return 0

    monkeypatch.setattr(models, "_run", fake_run)
    models.export_merged(str(tmp_path), str(tmp_path), str(tmp_path / "out"))
    assert calls
    assert calls[0][0] == config.LLAMA_FACTORY_CLI
    assert Path(calls[0][0]).is_absolute()
    assert "export" in calls[0]


def test_export_merged_rejects_missing_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "_run", lambda cmd, cwd=None: 0)
    missing = tmp_path / "no-such-adapter"
    try:
        models.export_merged(str(tmp_path), str(missing), str(tmp_path / "out"))
    except RuntimeError as exc:
        assert "no-such-adapter" in str(exc)
    else:
        raise AssertionError("缺 adapter 目录时应当报错")


def test_export_gguf_uses_configured_quantizer(monkeypatch, tmp_path):
    """量化器路径来自 config, 不是硬编码 third_party/llama-quantize.exe。"""
    calls = []

    def fake_run(cmd, cwd=None):
        calls.append([str(c) for c in cmd])
        return 0

    convert = tmp_path / "convert_hf_to_gguf.py"
    convert.write_text("# stub", encoding="utf-8")
    quantize = tmp_path / "llama" / "llama-quantize.exe"
    quantize.parent.mkdir(parents=True, exist_ok=True)
    quantize.write_bytes(b"stub")

    monkeypatch.setattr(models, "_run", fake_run)
    monkeypatch.setattr(models, "GGUF_CONVERT_SCRIPT", convert)
    monkeypatch.setattr(models, "LLAMA_QUANTIZE_EXE", quantize)

    merged = tmp_path / "merged"
    merged.mkdir()
    out = tmp_path / "hok-qa.Q4_K_M.gguf"
    models.export_gguf(merged, out, "Q4_K_M")

    assert len(calls) == 2
    conv_cmd, quant_cmd = calls
    # 第一项是绝对路径的解释器(PYTHON), 第二项才是转换脚本。
    assert conv_cmd[0] == config.PYTHON
    assert conv_cmd[1] == str(convert)
    assert "--outtype" in conv_cmd and "f16" in conv_cmd
    assert quant_cmd[0] == str(quantize)
    assert quant_cmd[-1] == "Q4_K_M"
    assert quant_cmd[1].endswith(".f16.gguf")
    assert quant_cmd[2] == str(out)


def test_export_gguf_deletes_f16_intermediate(monkeypatch, tmp_path):
    """f16 中间文件是量化产物的两倍大, 量化成功后默认清掉。"""
    monkeypatch.setattr(models, "_run", lambda cmd, cwd=None: 0)
    monkeypatch.setattr(models, "GGUF_CONVERT_SCRIPT", tmp_path / "c.py")
    quantize = tmp_path / "q.exe"
    quantize.write_bytes(b"stub")
    monkeypatch.setattr(models, "LLAMA_QUANTIZE_EXE", quantize)

    merged = tmp_path / "merged"
    merged.mkdir()
    out = tmp_path / "hok-qa.Q4_K_M.gguf"
    f16 = out.with_suffix(".f16.gguf")
    f16.write_bytes(b"stub")
    models.export_gguf(merged, out, "Q4_K_M")
    assert not f16.exists()


def test_export_gguf_can_keep_f16(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "_run", lambda cmd, cwd=None: 0)
    monkeypatch.setattr(models, "GGUF_CONVERT_SCRIPT", tmp_path / "c.py")
    quantize = tmp_path / "q.exe"
    quantize.write_bytes(b"stub")
    monkeypatch.setattr(models, "LLAMA_QUANTIZE_EXE", quantize)

    merged = tmp_path / "merged"
    merged.mkdir()
    out = tmp_path / "hok-qa.Q4_K_M.gguf"
    f16 = out.with_suffix(".f16.gguf")
    f16.write_bytes(b"stub")
    models.export_gguf(merged, out, "Q4_K_M", keep_f16=True)
    assert f16.exists()


def test_export_gguf_raises_when_converter_missing(monkeypatch, tmp_path):
    """转换器不存在时要报错(兜底下载失败也要报错), 不能闷头往下跑。"""
    monkeypatch.setattr(models, "_run", lambda cmd, cwd=None: 0)
    monkeypatch.setattr(models, "GGUF_CONVERT_SCRIPT", tmp_path / "missing.py")

    class Boom:
        def get(self, *a, **k):
            raise RuntimeError("no network")

    monkeypatch.setattr(models.requests, "get", Boom().get)
    merged = tmp_path / "merged"
    merged.mkdir()
    try:
        models.export_gguf(merged, tmp_path / "o.gguf", "Q4_K_M")
    except RuntimeError as exc:
        assert "convert_hf_to_gguf" in str(exc)
    else:
        raise AssertionError("转换器缺失时应当报错")


class _FakeResp:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self._payload


def test_smoke_test_disables_think(monkeypatch):
    """think=False 必须带上: 思考模型会把 num_predict 预算烧光返回空响应。"""
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["body"] = json
        return _FakeResp({"response": '[{"action": "推线"}]'})

    monkeypatch.setattr(models.requests, "post", fake_post)
    result = models.smoke_test("hok-qa", "样例")

    assert captured["body"]["think"] is False
    assert captured["body"]["stream"] is False
    assert captured["body"]["model"] == "hok-qa"
    assert result["ok"] is True
    assert result["parsed"] == [{"action": "推线"}]


def test_smoke_test_passes_system_prompt(monkeypatch):
    """冒烟要还原训练时的输入分布: system 段必须能传进请求体。"""
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["body"] = json
        return _FakeResp({"response": "{}"})

    monkeypatch.setattr(models.requests, "post", fake_post)
    models.smoke_test("hok-qa", "样例", system="你是教练")
    assert captured["body"]["system"] == "你是教练"


def test_smoke_test_omits_system_when_not_given(monkeypatch):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["body"] = json
        return _FakeResp({"response": "{}"})

    monkeypatch.setattr(models.requests, "post", fake_post)
    models.smoke_test("hok-qa", "样例")
    assert "system" not in captured["body"]


def test_smoke_test_reports_http_error(monkeypatch):
    monkeypatch.setattr(models.requests, "post",
                        lambda *a, **k: _FakeResp({}, status_code=500))
    result = models.smoke_test("hok-qa", "样例")
    assert result["ok"] is False
    assert "500" in result["error"]


def test_smoke_test_reports_unparsable_output(monkeypatch):
    monkeypatch.setattr(models.requests, "post",
                        lambda *a, **k: _FakeResp({"response": "完全不是 JSON"}))
    result = models.smoke_test("hok-qa", "样例")
    assert result["ok"] is False
    assert "完全不是 JSON" in result["raw"]


def test_run_does_not_use_shell_and_hides_console(monkeypatch):
    """subprocess 一律不用 shell=True, 并且要带 CREATE_NO_WINDOW。"""
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc = models._run(["echo", "hi"])
    assert rc == 0
    assert seen["kwargs"].get("shell", False) is False
    assert seen["kwargs"]["creationflags"] == getattr(
        subprocess, "CREATE_NO_WINDOW", 0)
