"""全局路径与常量。所有模块的唯一真源，不允许在别处硬编码路径。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
KS_ROOT = WORKSPACE / "KingsInsight"


class Paths:
    ROOT = ROOT
    DATA = ROOT / "data"
    RAW = DATA / "raw"
    BATTLES = RAW / "battles"
    FRAMES = DATA / "frames"
    ALIGNED = DATA / "aligned"
    QA_RAW = DATA / "qa_raw.jsonl"
    DATASET = DATA / "dataset"
    TRAIN_JSON = DATASET / "train.json"
    EVAL_JSON = DATASET / "eval.json"
    DATASET_INFO = DATASET / "dataset_info.json"
    MODELS = ROOT / "models"
    REPORTS = ROOT / "reports"


HOK_API_BASE = "https://hok-prod.comp.smoba.qq.com/leaguesite"

FFMPEG_DIR = KS_ROOT / "tools" / "third_party" / "ffmpeg" / "ffmpeg-8.1.3-win32-x64-gpl" / "bin"
FFMPEG_EXE = FFMPEG_DIR / "ffmpeg.exe"

PYTHON = r"C:\Python311\python.exe"
YT_DLP = r"C:\Python311\Scripts\yt-dlp.exe"

# LLaMA-Factory 的命令行入口(绝对路径)。
# 不用 PATH 上的裸命令名: 本机 PATH 里的 python 可能不是 3.11.9,
# 裸 llamafactory-cli 可能落到别的解释器上, 装没装 llamafactory 都不确定。
LLAMA_FACTORY_CLI = r"C:\Python311\Scripts\llamafactory-cli.exe"

# --- GGUF 导出工具链 (Task 13) ---
# 全在 third_party/ 下(已 gitignore), 是 llama.cpp b12478 的 Windows CPU 预编译版
# 加上配套的 Python 转换脚本。
#
# ⚠️ convert_hf_to_gguf.py 不是"一个文件就能跑"的: 它 import 同目录的
# conversion/ 包, 还把 gguf-py/ 加进 sys.path 取 gguf 库。这三样必须同一个
# 版本(tag b12478), 混版本会直接 ImportError(符号对不上)。
# third_party/ 由脚本 fetch_llama_py_deps.py 从 GitHub 同一 tag 补齐。
THIRD_PARTY = ROOT / "third_party"
GGUF_CONVERT_SCRIPT = THIRD_PARTY / "convert_hf_to_gguf.py"
GGUF_CONVERT_PKG_DIR = THIRD_PARTY / "conversion"
GGUF_CONVERT_GGUF_PY_DIR = THIRD_PARTY / "gguf-py"
LLAMA_QUANTIZE_EXE = THIRD_PARTY / "llama" / "llama-quantize.exe"
LLAMA_CLI_EXE = THIRD_PARTY / "llama" / "llama-cli.exe"

# 转换器缺失时的兜底下载地址(ghproxy 代理的 GitHub raw)。
GGUF_CONVERT_FALLBACK_URL = (
    "https://ghproxy.net/https://raw.githubusercontent.com/"
    "ggml-org/llama.cpp/master/convert_hf_to_gguf.py")

# Ollama 可执行文件(绝对路径); 该文件不存在时回退到 PATH 里的 ollama 命令名。
OLLAMA_EXE = r"<LOCAL_PATH>"

# nvidia-smi 命令名(走 PATH, 装了 NVIDIA 驱动的 Windows 都有)。
NVIDIA_SMI = "nvidia-smi"

# GPU 整卡显存 (MiB) —— RTX 4060 Laptop。
GPU_TOTAL_MIB = 8188

# 显存预检阈值 (MiB): 低于 WARN 打印警告并点名要关的程序, 低于 REFUSE 拒绝启动。
# Chrome / Edge / LDPlayer / Word / 微信常驻就吃掉约 2.5 GB, 不清场直接 OOM。
TEXT_VRAM_WARN_MIB = 5000
TEXT_VRAM_REFUSE_MIB = 3500
VISION_VRAM_WARN_MIB = 4500
VISION_VRAM_REFUSE_MIB = 3000

# 显存不够时该关掉的程序。
VRAM_CLOSE_APPS = ("Chrome", "Edge", "LDPlayer", "Word", "微信")

OLLAMA_HOST = "http://127.0.0.1:11434"
TEACHER_MODEL = "gemma4:26b"

# --- KS 接入本地 Ollama 的推荐参数（Task 14）---
# base_url 必须带 /v1: KS 的 LLMClient 把 ai.base_url 原样拼成
# "{base_url}/chat/completions", 而 Ollama 的 OpenAI 兼容端点在
# /v1/chat/completions, 少写 /v1 会 404。
KS_AI_BASE_URL = OLLAMA_HOST + "/v1"
# Ollama 根本不校验 api_key, 但 KS 的 LLMClient.configured() 要求 api_key
# 非空 (server/app.py 也拿 ai.api_key 是否为空来判断界面上的「已配置」),
# 所以这里填一个非空占位串 —— 不能留空, 也不能用 @ 开头的别名
# (KS 的 resolve_key() 会把 @xxx 当成"去本机取 token 的别名", 取不到就是空串)。
KS_AI_API_KEY = "ollama"
# 专精模型导出 GGUF 后用 `ollama create <名字> <gguf>` 注册的名字,
# 必须与 KS 的 ai.model 完全一致。
KS_AI_MODEL = "hok-qa"

TEXT_BASE_MODEL = "Qwen3-4B-Base"
VISION_BASE_MODEL = "Qwen3-VL-2B-Instruct"

# ModelScope 仓库 id —— 必须带 org 命名空间, 裸名会 404
TEXT_BASE_REPO = "Qwen/Qwen3-4B-Base"
VISION_BASE_REPO = "Qwen/Qwen3-VL-2B-Instruct"

VALID_ACTIONS = frozenset({
    "推线", "回城", "开龙", "抓人", "撤退",
    "抱团", "支援", "发育", "补兵", "探草",
})

# D 能力的 priority 闭集 (KS advisor 的 JSON 结构里带 priority 字段)
VALID_PRIORITIES = frozenset({"P1", "P2", "P3"})

SPLIT_RATIO = 0.9
MIN_CHUNK_CHARS = 100

# 能力配比的目标份额: 每类样本最多占全量的这个比例, 超出的才抽样, 少的原样保留。
# 真实产出里 D 类最多(每帧一条, 一局几百条), B/C 每局各 1 条。
# 若拿"最少的类 × 4"去卡所有类, D 类会被砍到只剩几条 —— 实测丢掉 91% 的记录,
# 而且评测集里每类只剩个位数, 算不出分能力的指标。
CAPABILITY_SHARES = {"D": 0.50, "A": 0.20, "B": 0.15, "C": 0.15}

# A 类（英雄资料问答）的接地率门槛（字符 3-gram 重合率）。
# A 类的答案是对资料的**改写**（实测 brief 自己那条"接地"样例只有 0.545），
# 用 0.6 会把 A 类样本整体筛光，所以卡 0.25。
GROUNDING_MIN_A = 0.25

# ⚠️ B/C/D 三类**不用** n-gram 接地率做闸门 —— 实测该指标对这三类结构上失效：
# 教师输出的是合成散文/JSON，而 state 是 JSON 序列化数据，两边几乎没有
# 公共 3-gram。实测真实样本：A=0.355(通过)、B=0.020、C=0.067、D=0.000~0.013。
# 拿原门槛（A0.25/B0.30/C0.30/D0.50）去卡，B/C/D 会被 100% 筛光。
# 这三类改用**事实一致性检查**：见 hok.dataset.check_facts。
FACT_CHECK_CAPABILITIES = ("B", "C", "D")

# 未知能力类别的兜底门槛(可被命令行覆盖)。
# A 类用 GROUNDING_MIN_A, B/C/D 走事实一致性检查 —— 两者都不适用于
# 未知类别, 所以留一个中性值, 行为跟修正前一致。
GROUNDING_MIN_DEFAULT = 0.30

# 回放帧里对局时钟(HUD 顶部中央)的归一化区域 (x, y, w, h)。
# 因为是比例, 所以与分辨率无关(1280x720 / 2400x1080 通用), 不用按帧尺寸改。
#
# ⚠️ 本值是 **KPL 转播回放帧** 专用的标定, 与 KingsInsight 的 regions.match_time
# 服务于不同的画面布局, **不要互相"同步"**:
#   - KS 侧(手机/模拟器客户端画面)的 match_time 现在是窄条区域
#     [0.663, 0.004, 0.040, 0.029](16:9 档) / [0.498, 0.0, 0.028, 0.076](20:9 档),
#     用它去裁 16:9 的 KPL 回放帧实测读不出任何文本(空);
#   - 本值 [0.435, 0.0, 0.130, 0.105] 是转播画面里那块大计时器区域。
# 改任何一边都会砸掉另一边的时钟识别。详见 docs/ks_integration.md 第 4 节。
#
# (注: 早期注释说这里"取自 KS 的代码默认值", 那条描述已过时 —— KS 的代码默认值
#  现在是上面的窄条值, 本值是本项目自己标定的。值本身没变过。)
MATCH_TIME_REGION = [0.435, 0.0, 0.130, 0.105]

# 对局时钟 MM:SS(宽松)。
# 分隔符可能是冒号, 也可能被 OCR 读成点(14.47) 或者干脆丢掉(1253),
# 所以三种都要能解析。冒号后只有 1 位数字的比分(2:0)匹配不上, 天然排除。
# 注意: 不能加 \b —— 那样 "1253" 这种无分隔符的形式就匹配不到了。
CLOCK_RE = re.compile(r"(\d{1,2})\s*[:.、]?\s*(\d{2})")

# OCR 文本块的最低置信度: detect 模式下低于该值的块直接丢弃。
OCR_SCORE_THRESHOLD = 0.3

# 抽帧间隔(秒/帧): 帧序号 -> 视频秒 的换算系数。
# 第 N 帧对应视频第 N * FRAME_INTERVAL_SECONDS 秒。
# scripts/download_frames.py 默认 fps=1/5(每 5 秒一帧), 所以是 5.0。
# 之前按"一帧一秒"的最保守假设填 1.0, 会让锚点范围校验(video_seconds 上界)
# 只按真实视频秒数的一半算, 把正常锚点误判成越界而退回恒等映射。
# OCR 路径不受影响, 这里只影响降级路径的锚点校验。
FRAME_INTERVAL_SECONDS = 5.0


def ensure_dirs() -> None:
    for p in (Paths.DATA, Paths.RAW, Paths.BATTLES, Paths.FRAMES,
              Paths.ALIGNED, Paths.DATASET, Paths.MODELS, Paths.REPORTS):
        p.mkdir(parents=True, exist_ok=True)
