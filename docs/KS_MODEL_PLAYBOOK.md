# 王者荣耀专精大模型（KS 模型）—— 完整方案与操作手册

> 这份文档可以直接复制给其他 AI 作为任务上下文。
> 里面的每个数字都是**实测值**，不是推测；每条"坑"都是已经踩过并修好的。
>
> **当前进度快照（2026-11-22）**：数据采集 305 局 ✅ / 抽帧 4 局（其余待扩量）✅ /
> 教师标注 221 条（后台持续增长）✅ / 质检闸门 5 轮迭代收敛 ✅ /
> 训练脚本 ✅ / 评测脚本 ✅ / GGUF 导出 + Ollama 装载 + 真实推理 ✅（实测 `1+1=?` 出 `1+1`）/
> KS 接入校验脚本 ✅ / **真正的 LoRA 微调尚未跑**（训练脚本已就绪，等数据量到位）。

---

## 0. 一句话概括

用 **KPL 官方 JSON + 腾讯视频回放** 造训练数据，用**本地 26B 模型做教师**产出标注，
再用 **QLoRA 微调出两个小模型**（4B 文本 + 2B 视觉），
最终以 **GGUF 装进本地 Ollama**，由 **KingsInsight（KS）桌面软件** 通过
OpenAI 兼容接口实时调用，服务四类能力。

---

## 1. 目标与能力划分

服务对象是 **KingsInsight（KS）桌面软件**。模型要提供四类能力：

| 代号 | 能力 | 触发时机 | KS 对应模块 |
|---|---|---|---|
| **A** | 王者知识问答（英雄/技能/出装/克制/版本） | 用户提问 | `ai/client.py` 通用 LLM |
| **B** | 对局复盘分析 | 赛后/复盘页 | `analysis/replay.py` |
| **C** | BP 复盘（关键选人/关键禁用） | 赛后复盘页 BP 面板 | `draft/advisor.py` |
| **D** | 高层战术指令 | 实时对局中 | `ai/advisor.py` |

> **C 类的口径修正**：原设计是"选人阶段给下一手 picks/bans 建议"。但项目里没有
> 全英雄名录（KPL 接口只给本局 20 条 BP 记录），教师拿不到候选池就顺着"热门英雄"
> 自由发挥 —— 实测编出公孙离、伽罗、太乙真人等本局根本没有的英雄，而闸门
> （`state_hero_set` = `players` + `bp_list`）必然判它违规，整条样本作废。
> 因此 C 类改为**复盘语义**：从本局已有的 BP 记录里挑出关键选人与关键禁用，
> 答案范围与闸门范围完全一致（`render_bp_block` + `PROMPT_C` 第 4/5 条）。
> 若要恢复"下一手建议"，前提是先接一张全英雄名录，并把闸门的可用范围改成
> "名录 − 已禁 − 已选"。

### 明确不做（YAGNI）

- **不做实机操作 AI**（强化学习路线）。腾讯绝悟走了 8 年，需要 `hok_env` + Docker + Wine + GPU 集群。8GB 显存不可能。
- **D 是"输出高层战术指令由 KS 执行"**，不做逐帧操作决策。
- **不训练逐像素识别模型**。KS 已有 OCR / 雷达 / 装备识别三套视觉管线，模型只消费它们产出的结构化结果 + 抽帧图片。
- **不做全量视频存档**，只留抽帧结果。

---

## 2. 硬性环境约束（决定了所有技术选型）

### 硬件

| 项 | 实测值 | 影响 |
|---|---|---|
| GPU | RTX 4060 Laptop，**8188 MiB** | 视觉训练只能用 2B 级模型 |
| RAM | 31.7 GB | 充足 |
| 磁盘 | 空闲 260 GB+ | 够抽 305 局 |
| OS | Windows 11 原生 | **不装 WSL** |
| 编译器 | 无 MSVC | **不编译任何 C++ 扩展** |

### Python 与工具链

- Python：`C:\Python311\python.exe`（3.11.9）—— **所有命令用绝对路径**
- pip 源：`https://pypi.tuna.tsinghua.edu.cn/simple`
- PyTorch wheel：`https://mirror.nju.edu.cn/pytorch/whl/cu126/` + `--find-links`
  （实测 NJU 7705 KB/s vs 阿里云 158 KB/s；`download.pytorch.org` 直连超时；PyPI 的 torch 是 CPU 版）
- Ollama 0.40.15，端点 `http://127.0.0.1:11434`
- LLaMA-Factory 0.9.5：`C:\Python311\Scripts\llamafactory-cli.exe`
- yt-dlp：`C:\Python311\Scripts\yt-dlp.exe`
- ffmpeg：**必须用 KS 自带的 8.1.3**
  `KingsInsight\tools\third_party\ffmpeg\ffmpeg-8.1.3-win32-x64-gpl\bin`
  （PATH 上那个 2014 年的老版本连 `-hide_banner` 都不认）

### 版本组合（踩过坑，ABI 必须配对）

```
torch      2.8.0+cu126
torchvision 0.23.0+cu126     <- 必须与 torch 同版本
torchaudio  2.8.0+cpu        <- 必须与 torch 同版本
transformers 4.57.1 / peft 0.18.0 / trl 0.24.0
accelerate 1.11.0 / bitsandbytes 0.50.2 / datasets 4.0.0
llamafactory 0.9.5 / modelscope 1.40.3
```

> WARNING **torchvision 2.29.2 配 torch 2.8.0 会报 `operator torchvision::nms does not exist`**，
> 表面看像 peft 装坏了，实际是 torchvision 的 ABI 不匹配。
> **torchaudio 2.11.1 配 torch 2.8.0 同理**，会让 `llamafactory-cli train` 在 **import 阶段就崩**，
> 表现为"训练命令完全起不来"，很容易误判成训练配置问题。

---

## 3. 总体架构

```
数据层
  (1) KPL 官方 API --> 单局 JSON（战况/BP/装备/逐英雄伤害）
  (2) 腾讯视频 --> yt-dlp 720P --> ffmpeg 抽帧 --> JPEG
  (3) KS 实时采集 --> 自采对局：视觉管线输出 + 关键帧
        |
        v  对齐（帧 <-> 对局时钟 OCR）
训练数据构建
  (4) 教师模型产出目标输出（gemma4:26b，本地）
  (5) 质检：形状校验 / 事实一致性 / 能力配比 / battle_id 隔离
        |
        v
模型层（两个，职责分离）
  文本-结构化：Qwen3-4B-Base + QLoRA --> A/B/C/D
  视觉：Qwen3-VL-2B-Instruct + QLoRA --> B' 画面理解
        |
        v
部署层
  (7) 导出 GGUF --> Ollama 装载 --> KS 通过 ai/client.py 调用
```

### 为什么拆成两个模型（不是妥协，是显存约束下的必然）

KS 已经有三套视觉管线（OCR 读金币/击杀、雷达读敌方位置、装备模板匹配读装备），
KS 自己就能产出"当前经济 12500、击杀 3-2、敌方可见 2 人、装备反伤刺甲"这类结构化事实。

- **结构化数据（99% 信息量）-> 4B 文本模型**：8GB 能训，推理毫秒级，适合 D 的实时链路
- **画面只解决结构化管线答不了的问题**（技能释放时机、走位、视野）-> **2B 视觉模型**，只在离线复盘跑

单一多模态模型的代价：(1) 8GB 装不下 4B 视觉版；(2) 实时建议被迫等图像编码延迟。

---

## 4. 数据源：KPL 官方接口（无需登录，直返 JSON）

主机 `https://hok-prod.comp.smoba.qq.com`（从 `pvp.qq.com/m/matchdata/js/league.js` 的 `HOKDOMAIN` 常量挖出）

| 接口 | 返回 |
|---|---|
| `/leaguesite/leagues/open` | 赛事列表 |
| `/leaguesite/matches/open?league_id=N` | 大场列表（含 battle 列表 + 腾讯视频链接） |
| `/leaguesite/match/battles/open?match_id=N` | 某大场所有小局 |
| `/leaguesite/battle/open?battle_id=N` | **单局全量详情** |
| `/leaguesite/league/{hero\|player\|team}/settle_list/open` | 英雄/选手/战队结算榜 |

### 坑

1. `league_id` **必须取自 `leagues/open` 的返回值**。实测当前只有 2 个有效值：
   `20230004`（2023 世界冠军杯）、`tvtcleague20221116085631493861`（测试赛）。
   硬编码 `20250001` 会返回 `code:404 "数据更新中"`。
2. `/match/battles/open` 要的是 **match_id**，不是 battle_id。
3. 业务成功标记是 body 里的 `code == 200`，**HTTP 200 不够**。
4. ModelScope 仓库 id **必须带 org 命名空间**（`Qwen/Qwen3-4B-Base`），裸名会 404。
5. ModelScope 的 python `snapshot_download` 实测在 166MB 卡死 -> **一律用 curl -L 直连 CDN**：
   `https://www.modelscope.cn/api/v1/models/<owner>/<repo>/repo?Revision=master&FilePath=<path>`

### 单局 battle 的字段（实测解析所得）

- 团队级：`kill_num` `assist_num` `death_num` `gold` `kda` `push_tower_num`
  `kill_big_dragon_num` `kill_dark_tyrant_num` `kill_tyrant_num` `kill_shadow_dragon_num`
- 选手级：`hero_id/name/icon` `position_desc` `mvp_score` `participation_rate` `gold`
  `hurt_total` `be_hurt_total` `hurt_total_rate` `is_mvp` `is_lose_mvp`
- BP：`bp_list`（含 `camp` `is_ban_or_pick`（0=禁 1=选）`hero_id` `hero_name` `position`）
- 装备：`BriefEquipList`（**100% 非空**）；技能：`BriefHeroSkillList`（**约 45% 非空**）
- 召唤师技能：`SummonerAbilityInfo`
- `game_duration`（毫秒）、`battle_id`、`camp1`、`camp2`、`battle_player_list`、`video_list`

> **重要限制**：**battle JSON 里没有任何时间序列**（已在全部 305 局核实）。
> 所以 D 类样本的 state 目前是**整局最终快照**，存在标签泄漏（见第 11 节遗留问题）。

---

## 5. 视频管线（抽帧）

### 参数

- 下载：`yt-dlp -f shd-0`（720P），格式 `hd-0`(480P)/`shd-0`(720P)
- 抽帧：`ffmpeg -vf fps=1/5,scale=640:-1 -q:v 4` -> 每 5 秒一帧，单帧约 31.7 KB
- **原视频下载完立即抽帧，抽出后立刻丢回收站**（磁盘占用始终是"单局级"不是"全量级"）

### 关键实现点

1. **yt-dlp 必须传 `--ffmpeg-location`** 指向 KS 自带 ffmpeg 目录。
2. **帧与战况的时间基准必须来自画面 OCR 读游戏内时钟**，不能按 `game_duration` 等比缩放。
   回放里含演播室/暂停/插播，等比映射必然错位。
3. **时钟 OCR 的三个判据**（缺一不可）：
   - 宽松正则：`(\d{1,2})\s*[:.、]?\s*(\d{2})` —— 分隔符可能是冒号/点/干脆丢掉（`1253`）
   - 取**框高最小**的那个候选（真时钟字体比比分小）
   - **拒绝框高 > 区域高 0.35 的框**（那是击杀比分）
   - **不能加 `\b`**，否则 `1253` 这种无分隔符形式匹配不到
4. **越界帧直接丢弃**（不是纠正）：越界值是误读不是真实对局时间；
   纠正需要猜真值而猜不出唯一解。判据是 `clock > game_duration/1000`。
   实测越界率 3/606 = 0.5%，丢弃代价极小。
5. **OCR 并发**：每个 worker 必须有**独立的 OCREngine 实例**（ONNX session 非线程安全），
   `intra_threads=2`（16 核全开反而慢 3 倍），worker 数固定 **2**（实测 4.38x 加速，w=3/4 更慢）。

### 存储账

| 方案 | 500 局 | 1000 局 | 3000 局 |
|---|---|---|---|
| 只存抽帧 | ~3 GB | ~6 GB | ~19 GB |
| 存原视频 | ~90 GB | ~180 GB | ~540 GB |

结论：抽帧方案在 3000 局下绰绰有余；**原视频必须抽完即删**。

---

## 6. 教师标注（最慢的一环）

- 教师：本地 Ollama `gemma4:26b`（质量优先，不追速度）
- **必须带 `"think": False`** —— gemma4:26b 是思考模型，不关思考链会烧光 `num_predict` 预算，
  最终 `response` 为空（`done_reason=length`、`response_len=0`），标注结果 **100% 解析失败**。
  关掉后：热调用 ~22 s（开着是 136–178 s）。
- **A 类要散文兜底**：PROMPT_A 要求输出纯中文不是 JSON，直接把原文当答案，
  否则 **100% 的 A 类训练数据会被丢掉**。
- **JSON 提取必须用"括号配平扫描"**，不能用 `find`/`rfind` —— 那会把两个独立对象拼在一起，解析必失败。
- **D 类 action 必须归一化**：26B 模型有时把整句话塞进 action 字段（实测 8/13 条越界）。
  做法：整串是合法动作则保留；串里含某合法动作则提取；都没有则整条作废。

### 断点续跑（必须）

3000 条串行 18–56 小时，必须逐条 append 到 `data/qa_raw.jsonl`，重跑时按 `sample_id` 跳过已完成的。
Ctrl-C 不丢已跑出的标注。坏行直接跳过，不能让整轮死在一行脏数据上。

---

## 7. 质检闸门（本项目最曲折的部分，务必读）

### 7.1 A 类 vs B/C/D 必须用**两套不同的闸门**

**A 类**（英雄资料问答）：答案是对资料的**改写**，用字符 3-gram 接地率，门槛 **0.25**
（实测正确改写只有 0.355~0.545，用 0.6 会把 A 类整体筛光）。

**B/C/D 三类**：**不能用 n-gram 接地率**。原因：教师输出的是合成散文/JSON，
而 state 是 JSON 序列化数据，两边几乎没有公共 3-gram。实测真实样本：

| 能力 | 接地率 | 原门槛 | 结果 |
|---|---|---|---|
| A | 0.355 | 0.25 | 通过 |
| B | 0.020 | 0.30 | **筛光** |
| C | 0.067 | 0.30 | **筛光** |
| D | 0.000~0.013 | 0.50 | **筛光（13/13 全灭）** |

指标本身没错（它衡量"抄了多少"），错在**用错了对象**。

### 7.2 B/C/D 改用「事实一致性检查」

最终形态（迭代 5 轮才收敛）：

1. **按量纲分桶**：计数 / 金额 / 百分比 / KDA / 伤害 / 比率，
   推导值集合用**白名单**（`_VALUE_FIELDS`），标识符（`hero_id` `position` `is_ban_or_pick`）**排除**。
2. **分句级归因**：按标点切句，在句内找量纲关键词。
   归因失败（句里没有量纲词）-> **保守放行**（不误杀）。
3. **边界检查而非等值匹配**：判定"该量纲的合理取值范围"，而不是"是否精确等于某个派生值"。
   **这是关键** —— 边界检查对归因错误有容忍度，能活过下面两种被否定的方案。
4. **队伍口径 vs 玩家口径**要分开（不能拿玩家值兜队伍值）。
5. **英雄接地加词边界**：单字英雄名（曜/澜/铠/镜）必须在非汉字边界处命中；
   装备名要豁免（真实教师输出里出现过"守护者之铠"，含英雄名"铠"）。
6. **「万」单位换算**：`16.7万` -> 167000 再校验，容差 `max(1000, 0.005 x value)`。

### 7.3 被否定的方案（不要重走）

| 方案 | 为什么不行 |
|---|---|
| 固定 +-0.5 容差 | 教师写四舍五入值（"经济落后近5000"实际 5360），误杀 2/4 真实 B 样本 |
| 按被断言数字量级放容差 | 推导集合含 `hurt_total` 大值（92078 等），88000 与它只差 4.6% -> **编造值漏放** |
| 按语义类别限定数值域 | 中文里指标归因本质歧义（"KDA高达13，且输出占比达44.13%"里 13 被就近的"输出"抢走）-> **真实样本误杀 8 条** |
| 分句级归因 | 一个分句常混着多个指标 -> **真实样本误杀 5~14 条** |

### 7.4 验收方法（本项目最贵的一条教训）

> **验收必须在"真实数据矩阵"上跑，不能只在手写内联 fixture 上跑。**

前 4 轮迭代的验收全部建立在**单一手写内联 state 副本**上，测试 311 个用例全绿；
但独立评审在**真实 state 矩阵**（12~24 个不同 state）上发现 11 个编造值有 5 个直接放行 ——
因为手写 fixture 恰好不含那些近邻值。

配套三条：

1. 真实数据回归测试要写进测试套件（数据不存在则 skip）
2. 用**变异测试**检查测试有效性：把关键分支改成永远返回 False / 置空常量，看测试是否变红。
   零变红 = 零覆盖。（本项目靠这个抓出了 `_is_priority_digit` 和 `_CLAUSE_BREAKS` 两处零覆盖）
3. 验收数字要写清分母（"17/17 个真实 state"），不能只写"已拦截"

### 7.5 风险规模的真实数字

实测 124 条真实教师输出里，B/C/D 共 24 条，其中**只有 1 个数字是 gross 不可溯源**。
**真实编造风险很小，闸门的主要风险是误杀合法输出** —— 不要过度收紧。

### 7.6 能力配比

`CAPABILITY_SHARES = {"D": 0.50, "A": 0.20, "B": 0.15, "C": 0.15}`

> **原设计"用最少的类 x 4 去卡所有类"的前提是反的**：D 是最丰富的（每帧一条），
> B/C 每局各 1 条。照原设计会丢掉 91% 的记录，且评测集里每类只剩个位数。
> 另外 `target = max(1, int(total * share))` —— `int(total*share)` 在 total<=4 时截成 0，整批被清空。

### 7.7 评测集隔离

**必须按 `battle_id` 划分，不能按样本随机切**。同一局的相邻帧高度相似，
随机切 = 拿自己的评测集训练，分数没有意义。

> `battle_id` 要从 `input` 里解析（`input.battle_id`）—— 教师标注记录的**顶层没有** battle_id，
> 只认顶层的话整批记录找不到任何局，全部进 train，eval 永远是空的。

---

## 8. 提示词契约（贯穿全程的硬约束）

**D 能力的提示词必须与 KS 现有 `ai/advisor.py` 的 `SYSTEM_PROMPT` 逐字节相同**
（已由 SHA-256 `a75e10db...` 验证）。训练和推理用同一段提示词，行为才对齐。

D 能力目标格式（KS 现有契约，不得改动）：

```json
{"actions": [{"priority": "P1", "action": "动作名", "reason": "一句话理由"}]}
```

合法 action 词表（10 个，**闭集**）：推线 / 回城 / 开龙 / 抓人 / 撤退 / 抱团 / 支援 / 发育 / 补兵 / 探草
合法 priority 闭集：P1 / P2 / P3

C 能力目标格式：

```json
{"picks": [{"hero": "英雄名", "reason": "理由"}], "bans": [{"hero": "英雄名", "reason": "理由"}]}
```

---

## 9. 训练配置

### 文本模型（`train/qwen3_4b_qlora.yaml`）

| 参数 | 值 |
|---|---|
| `model_name_or_path` | `models/Qwen3-4B-Base`（本地） |
| `stage` / `finetuning_type` | `sft` / `lora` |
| `quantization_bit` | `4` |
| `template` | `qwen3` |
| `cutoff_len` | `2048` |
| `per_device_train_batch_size` | `1` |
| `gradient_accumulation_steps` | `16` |
| `learning_rate` | `1e-4` |
| `num_train_epochs` | `3` |
| `lora_rank` / `lora_alpha` | `16` / `32` |
| `bf16` / `gradient_checkpointing` | `true` / `true` |
| `flash_attn` | `auto`（Windows 自动降级 SDPA） |
| `output_dir` | `models/hok-text-lora` |

### 视觉模型（`train/qwen3_vl_2b_qlora.yaml`）额外

`freeze_vision_tower: true`、`freeze_multi_modal_projector: true`、
`image_max_pixels` 限到 640x28x28 量级、`cutoff_len: 1024`、`num_train_epochs: 2`。

### 显存预案（OOM 依次降级）

(1) 清场（关 Chrome/Edge/LDPlayer/Word/微信，这几个常驻吃掉约 2.5GB）
(2) `cutoff_len` 降到 1024  (3) 视觉模型 `image_max_pixels` 再降
(4) `gradient_accumulation_steps` 升到 32

**训练脚本必须内置显存预检**：`nvidia-smi --query-gpu=memory.total,memory.used`
-> 空闲 < 5000 MiB 警告并点名要关的程序，< 3500 MiB **直接拒绝启动**。

### Loss 判读

正常 2.0–3.0 -> 0.5–0.8；**跌破 0.1 即过拟合，立即停**。

---

## 10. 导出与部署（KS 接入）

### 完整命令序列

```bash
cd <LOCAL_PATH>

# 1) 训练
C:/Python311/python.exe scripts/train_text.py

# 2) 合并 LoRA -> GGUF -> 量化 -> 装 Ollama（一条命令搞定）
C:/Python311/python.exe scripts/deploy.py --adapter models/hok-text-lora \
    --base models/Qwen3-4B-Base --name hok-qa --quant Q4_K_M

# 3) 评测
C:/Python311/python.exe scripts/evaluate.py

# 4) 验证 KS 接入
C:/Python311/python.exe scripts/verify_ks_integration.py --probe
```

### GGUF 导出工具链的坑

1. **`convert_hf_to_gguf.py` 不是"一个文件就能跑"**：它 import 同目录的 `conversion/` 包，
   还把 `gguf-py/` 加进 sys.path 取 gguf 库。**这三样必须同一版本**（本项目用 llama.cpp `b12478`），
   混版本直接 ImportError。
2. 下载 llama.cpp 预编译版时，**ghproxy 可能返回非 zip 内容** —— 下载后要验 magic bytes（PK = `80,75,3,4`）。
3. **GGUF 必须带上 chat template**。Qwen3-4B-Base 是基座模型，
   若合并后的 `tokenizer_config.json` 没有 `chat_template`，
   Ollama 导入后调 `/v1/chat/completions` 会直接 400（`registry does not have a template`）。
4. **Modelfile 的 `FROM` 是相对路径** -> Modelfile 必须和 gguf 放同一目录。
5. **不要在 Modelfile 里写 `SYSTEM`** —— KS 每次请求都自带 SYSTEM_PROMPT，
   再写一份会让模型看到两段系统提示，训练/推理分布错位。

### KS 的 config.json（只改 `ai` 段，其余一个字都别动）

```json
"ai": {
  "enabled": true,
  "base_url": "http://127.0.0.1:11434/v1",
  "api_key": "ollama",
  "model": "hok-qa",
  "timeout": 180,
  "advice_interval": 60,
  "advice_actions": 3,
  "max_history": 12,
  "provider": "openai"
}
```

- `base_url` **必须带 `/v1`**：KS 把 `ai.base_url` 原样拼成 `{base_url}/chat/completions`，少写 `/v1` 会 404。
- `api_key` 不能留空（KS 的 `configured()` 要求非空），也**不能用 `@` 开头**
  （KS 的 `resolve_key()` 会把 `@xxx` 当成"去本机取 token 的别名"）。
- `model` 必须和 `ollama create` 的名字**完全一致**。

### KS 侧不需要改代码

`kingsinsight/ai/client.py` 已支持 OpenAI 兼容协议（`provider="openai"` -> `POST {base_url}/chat/completions`）。

### 一个必须知道的兼容性问题

**思考型模型接不进 KS 的 OpenAI 兼容路径**。实测 `gemma4:26b` 走
`/v1/chat/completions` 时 **content 恒为空**（带不带 `think:false` 都一样 ——
该端点**忽略** `think` 参数）；走 `/api/generate` + `think=false` 则正常。

本项目专精模型基座是 **Qwen3-4B-Base（非思考模型）**，不受影响。
若以后要支持思考型模型，需要改 KS 的 `ai/client.py`。

### 不要"同步" KS 的 regions.match_time

KS 侧（手机/模拟器客户端画面）的 `match_time` 现在是窄条区域
`[0.663, 0.004, 0.040, 0.029]`（16:9 档）/ `[0.498, 0.0, 0.028, 0.076]`（20:9 档），
用它去裁 16:9 的 KPL 回放帧**实测读不出任何文本**（空）。

本项目的 `[0.435, 0.0, 0.130, 0.105]` 是**转播画面里那块大计时器区域**，是本项目自己标定的。
**改任何一边都会砸掉另一边的时钟识别。**

---

## 11. 已知的遗留问题（诚实记录，未解决）

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | **D 类样本的 state 是整局最终快照 —— 且同局所有帧的 prompt 完全相同** | 不只是泄漏，是**纯噪声**：实测 1863778840_31_1700132379 一局 169 帧，`build_user_prompt` 出来的 prompt 只有 **1 种**（MD5 全同）；第 1 秒的帧和最后一帧都拿到终局数据（击杀 13 / 经济 61642 / 时长 1184s），且 prompt 里**没有任何时间信息**。输入一样而标签不同 = 模型只能学到随机输出。**已从训练集隔离**（`build_dataset.py --exclude D`） | 已隔离；真修复需从转播 HUD 读逐时刻面板（金币/击杀/推塔），属新范围 |
| 2 | 插播帧被读成**未超 game_duration** 的值 | 仍会混入 D 类样本 | 需加邻域一致性判据，有误杀风险，需人工抽检 |
| 3 | `推塔` 是最常见的非法 action（4/13） | 语义等同 `推线` 但不含合法子串 | 同义词映射属**业务决策**，未加 |
| 4 | A 类 n-gram 门槛 0.25 偏严 | 40 条 A 只过 9 条 | 未动（规格未要求） |
| 5 | 教师标注 3000 条约 18–56 小时 | 工期长 | 已用断点续跑 + 并发缓解；**真实资料尚未到位** |
| 6 | 英雄词表只覆盖 83 个英雄 | 词表外的英雄名不被检查 | 词表随赛季漂移，数据驱动本身可接受 |

---

## 12. 项目结构与复现命令

```
hok-model/
|-- hok/                     核心包
|   |-- config.py            路径与常量唯一真源
|   |-- hok_api.py           KPL 官方 API 客户端（唯一网络出口）
|   |-- clock.py             OCR 读对局时钟
|   |-- align.py             帧 <-> 战况时间对齐
|   |-- prompts.py           A/B/C/D 四套提示词
|   |-- teacher.py           教师模型调用 + JSON 提取
|   |-- dataset.py           质检 + 配比 + 划分 + LLaMA-Factory 格式
|   |-- evaluate_lib.py      评测指标计算
|   |-- models.py            GGUF 导出 + Ollama 装载
|   `-- ks_integration.py    KS 配置校验 + 连通性探测
|-- scripts/                 CLI 入口（10 个）
|-- train/                   两个 QLoRA YAML
|-- tests/                   14 个测试文件
`-- data/                    (gitignored) 运行时产物
```

### 复现命令

```bash
cd <LOCAL_PATH>

C:/Python311/python.exe scripts/collect_kpl.py --league 20230004 --limit 2
C:/Python311/python.exe scripts/download_frames.py --battle-id <battle_id>
C:/Python311/python.exe scripts/build_aligned.py
C:/Python311/python.exe scripts/run_teacher.py --teacher ollama --workers 3
C:/Python311/python.exe scripts/build_dataset.py
C:/Python311/python.exe scripts/train_text.py
C:/Python311/python.exe scripts/evaluate.py
C:/Python311/python.exe scripts/deploy.py --adapter models/hok-text-lora
```

---

## 13. 项目工程约定（照做能省很多事）

1. **删除一律用回收站工具**：`<LOCAL_PATH> <path>`，
   **禁止** `Remove-Item` / `rm` / `del`。
2. **UTF-8 无 BOM**。Windows PowerShell 5.1 的 `Set-Content -Encoding UTF8` **会带 BOM**，
   不要用它写代码文件（用编辑工具或 Python）。BOM 会让 `json.loads` 直接抛
   `Unexpected UTF-8 BOM`。
3. **所有 `subprocess` 必须带** `creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)`，
   **禁用 `shell=True`**（历史上因此产生过 917 个游离 Terminal 窗口）。
4. **路径常量集中在 `hok/config.py`**，唯一真源，不在别处硬编码。
5. **所有命令用绝对路径** `C:\Python311\python.exe`，不依赖 PATH（PATH 上的 python 可能不是 3.11.9）。
6. **PowerShell 5.1 不支持 `&&`**，用 `;`；且 `.ps1` 注释只能 ASCII
   （PS 5.1 按 ANSI 读 .ps1，中文注释会吃掉换行导致行号错乱）。
7. **注释与文档字符串用中文**，Git 提交信息用中文（`feat: xxx` / `fix: xxx`）。
8. **验收数字要带分母**，并在真实数据上跑。

---

## 14. 给下一个 AI 的建议执行顺序

```
1. 先读本文件的第 2/7/8/11 节（约束、质检、契约、遗留）
2. 环境自检：torch.cuda.is_available()、三个 ABI 版本对齐、基座文件齐全
3. 跑测试套件确认基线：C:/Python311/python.exe -m pytest tests/ -q
   （test_collect_scripts.py 会打真实 API，很慢）
4. 数据层：collect_kpl -> download_frames（并发+续跑）-> build_aligned
5. 教师层：run_teacher（断点续跑，后台跑，几小时）
6. 质检层：build_dataset -> 核对分能力条数（B/C/D 不该被筛光）
7. 训练层：train_text（先清显存）
8. 评测层：evaluate -> 与基座对比
9. 部署层：deploy -> verify_ks_integration --probe
10. 每一层都先看真实产出再进下一层，不要只看"脚本跑完没报错"
```

**最该记住的一条**：这个项目里几乎所有"看起来在跑但结果是错的"问题
（时钟读成比分、接地率筛光全类、编造值漏放、ABI 不匹配导致训练起不来）
**都只能靠实测真实数据发现**。测试全绿不等于验收成立。

---

## 15. 2026-11-22 接手：已完成的修复与当前状态

### 15.1 训练链路首次真正跑通

原状态是"训练脚本就绪但 LoRA 未跑"。实测下来卡在四处，逐个修掉：

| # | 故障 | 根因 | 修复 |
|---|---|---|---|
| 1 | 闸门误杀真实值 | 样本 `1863778840_106_1700574494__B` 的 target 写"113万"，state 里 `hurt_total=1135971`，换算 113.5971万≈113万，但万位写法容差没覆盖截断精度 | `_Claim` 增加 `unit_precision`，`_claim_tolerance` 返回 `max(1000, value*0.005, unit_precision)`。`pytest` 329 全绿 |
| 2 | 训练 0 条样本 | `dataset_info.json` 只声明了 `columns`，LLaMA-Factory 按默认标签找不到 `human/gpt`，24 条全被 Dropped | 补 `formatting=sharegpt` + `tags`（role_tag=from / content_tag=value / user_tag=human / assistant_tag=gpt） |
| 3 | **修复 2 会被覆盖** | `build_dataset.py` 每次重建数据集都会重写 `dataset_info.json`，把修复冲掉 | 把 sharegpt 声明写进生成逻辑本身，加了回归测试 `test_dataset_info_declares_sharegpt_formatting` |
| 4 | 数据加载字段对不上 | 同 2 | 同 2 |

训练结果：24 examples / 3 epochs / 6 steps / 33,030,144 可训练参数，
约 7 分钟，`train_loss=2.4495`，产出 `models/hok-text-lora`（adapter 126MB）。
**这条链路通了，但 24 条样本训出来的模型没有实用价值，loss 2.4495 也说明远未收敛。**

### 15.2 D 类必须隔离（本次最重要的结论）

见第 11 节问题 1 的实测证据。一句话：**D 类现在进训练集只会注入噪声，不会带来任何能力。**

处理方式：`build_dataset.py` 新增 `--exclude D`，构建时显式排除。
代码路径、提示词、检查函数全部保留 —— 等 HUD 逐时刻面板数据到位后可以直接接回来。

### 15.3 A 类按英雄去重（标注量从 3440 降到 618）

A 类 3050 条样本只有 **83 个唯一英雄**，同一英雄最多重复 119 次，输入只差各局战绩数字。
全量标注是纯烧算力，还会让训练集被这 83 个英雄灌满。

`run_teacher.py` 新增 `--a-per-hero N`（每英雄最多 N 条，已完成条数计入配额）。
当前用 `--a-per-hero 2`：A 3407→618 条待标（含 B/C 全量 610）。

### 15.4 标注吞吐实测（推翻文档旧估算）

旧文档按"3 并发 22 秒/条"估 3000 条要 18–56 小时。实测：

| 批次 | 条数 | 并发 | 实测吞吐 |
|---|---|---|---|
| B/C 探针 | 12 | 3 | **4.6 秒/条**（约 780 条/小时，零失败） |
| A 类（2026-11-22 实跑） | 数十 | 3 | 明显更慢，A 类 prompt 带上整个技能列表，输出 200 字 |

结论：B/C 快、A 类慢，混跑总吞吐以 A 类为准。618 条预计 **3–5 小时**。

### 15.5 当前进度

```
已完成标注      266 条（原始 221 + 探针 12 + 去重批次进行中）
待标注          618 条（B 305 / C 305 / A 每英雄 2 条 约 8 条增量）
训练集规模      修复后应达到 500+ 条，跨过 1000 条建议下限仍需补数据
文本 LoRA       已跑通，待数据到位后重训
视觉 LoRA       未开始（D 类数据源未解决，视觉分支优先级下调）
```

### 15.6 下一步的优先级建议

1. **等 618 条标完** → `build_dataset.py --exclude D` → 核对分能力条数（A/B/C 都不该被筛光）
2. **重训文本 LoRA**（样本从 24 → 500+，epochs 保持 3，观察 loss 是否降到 1.5 以下）
3. **`evaluate` 与基座对比** —— 没有这步，无法判断微调是提升还是劣化
4. **补英雄覆盖**：只有 83 个英雄有样本，缺的 40 个英雄建议直接用官方英雄资料构造 A 类样本，不必走教师标注
5. **D 类真修复**（新范围）：从转播 HUD 读逐时刻金币/击杀/推塔，一套区域标定 + OCR，与 `clock.py` 的时钟 OCR 同一套工程

