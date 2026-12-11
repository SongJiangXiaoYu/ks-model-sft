# KS 接入本地专精模型（Task 14）

KS 模型（王者荣耀专精模型）最终要跑在 **KingsInsight 桌面软件**里。
本文写清楚两件事：怎么把模型接进去、怎么验证接对了。

**KS 侧不需要改代码。** `kingsinsight/ai/client.py` 已经支持 OpenAI 兼容协议
（`provider="openai"` → `POST {base_url}/chat/completions`），所以本任务只改配置 + 加校验。

---

## 1. 前置条件

| 项 | 值 | 出处 |
|---|---|---|
| Ollama | 已安装本机，版本 0.40.15 | `ollama --version` |
| Ollama 端点 | `http://127.0.0.1:11434` | `hok/config.py: OLLAMA_HOST` |
| KS 客户端 | `../KingsInsight`，OpenAI 兼容 | `kingsinsight/ai/client.py` |
| D 能力提示词 | 与 KS advisor 逐字节一致，SHA-256 `a75e10db…` | `hok/prompts.py: PROMPT_D` |

KS 的请求长什么样（`kingsinsight/ai/client.py` 的 `_chat_openai`）：

~~~http
POST {base_url}/chat/completions
Authorization: Bearer <api_key>
Content-Type: application/json

{"model": "...", "messages": [{"role":"system",...},{"role":"user",...}],
 "temperature": 0.6, "max_tokens": 600, "stream": false}
~~~

本项目的校验脚本 **照抄这个请求体** 打本地 Ollama，所以它过了，KS 的 advisor 就能拿到同样的响应。

---

## 2. 端到端流程

### 2.1 训练产出

~~~bash
cd <LOCAL_PATH>
C:/Python311/python.exe scripts/train_text.py
~~~

- 基座：Qwen3-4B-Base，QLoRA 4bit，配置 `train/qwen3_4b_qlora.yaml`
- 产出：`models/hok-text-lora`（LoRA 适配器）
- 能力：A 资料问答 / B 复盘 / C BP 决策 / **D 战术指令**
- 评测：`C:/Python311/python.exe scripts/evaluate.py`（Task 12）

### 2.2 合并 LoRA → 导出 GGUF

Task 13 的产出。流程是「合并 LoRA → llama.cpp 转 GGUF → 量化」：

~~~bash
# 1) 合并 LoRA 到基座
C:/Python311/python.exe -m llamafactory.cli export   --model_name_or_path models/Qwen3-4B-Base   --adapter_name_or_path models/hok-text-lora   --template qwen3 --finetuning_type lora --export_dir models/hok-text-merged

# 2) 转 GGUF（llama.cpp 的 convert_hf_to_gguf.py）
python llama.cpp/convert_hf_to_gguf.py models/hok-text-merged   --outfile models/hok-text-q4_k_m.gguf --outtype q4_K_M
~~~

> ⚠️ **GGUF 必须带上 chat template。** Qwen3-4B-Base 是基座模型，
> 如果合并后的 `tokenizer_config.json` 里没有 `chat_template`，
> Ollama 导入后调用 `/v1/chat/completions` 会直接 400
> （`registry does not have a template`）。
> `convert_hf_to_gguf.py` 会把 `tokenizer_config.json` 里的 `chat_template`
> 写进 GGUF metadata，Ollama 导入时会自动识别 —— 导出后务必用 `ollama create` +
> `/api/chat` 实测一次。

### 2.3 注册到 Ollama

~~~bash
# Modelfile
FROM ./models/hok-text-q4_k_m.gguf
PARAMETER temperature 0.6
PARAMETER num_ctx 4096
PARAMETER num_predict 600

# 注册（名字随便起，但要和 KS 的 ai.model 完全一致）
ollama create hok-qa -f Modelfile
ollama list
~~~

> **不要在 Modelfile 里写 `SYSTEM`。** KS 每次请求都自带 `SYSTEM_PROMPT`，
> 再写一份会让模型看到两段系统提示，训练/推理分布就错位了。

### 2.4 改 KingsInsight 的 config.json

见下一节（第 3 节）的完整示例。**只改 `ai` 段，其余段一个字都别动。**

### 2.5 验证

~~~bash
cd <LOCAL_PATH>

# 1) 配置体检（只读，不联网）
C:/Python311/python.exe scripts/verify_ks_integration.py

# 2) 端到端：真打一次本地 Ollama，校验返回是不是合法 D 契约
C:/Python311/python.exe scripts/verify_ks_integration.py --probe
~~~

退出码：`0` = 全过；`1` = 有错误级问题（或探测失败）；`2` = 配置文件读不了。

---

## 3. KingsInsight `config.json` 的 `ai` 段（完整示例）

~~~json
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
~~~

逐字段说明：

| 字段 | 填什么 | 为什么 |
|---|---|---|
| `enabled` | `true` | `app.py` 只在 `ai.enabled` 为真时才起 advisor 线程；关掉就一条建议都没有 |
| `base_url` | `http://127.0.0.1:11434/v1` | **必须带 `/v1`**。KS 把 `ai.base_url` 原样拼成 `{base_url}/chat/completions`，而 Ollama 的 OpenAI 兼容端点在 `/v1/chat/completions` |
| `api_key` | 任意非空字面量，如 `"ollama"` | Ollama 根本不校验 key，但 KS 的 `LLMClient.configured()` 要求 `api_key` **和** `base_url` 都非空；空的话界面永远显示「未配置」 |
| `model` | 与 `ollama create` 的名字**逐字一致** | 不一致直接 404 model not found |
| `timeout` | `180`（≥120） | 这个值直接当 `requests` 的超时用。本地 26B 模型冷启动实测 67s+，GPU 被占用时更久 |
| `advice_interval` | `60` | advisor 线程轮询间隔。线程是串行的，实际出建议的节奏会被推理耗时拉长 |
| `advice_actions` | `3` | 每次给几条建议。KS 会把动作数截到 `action_count`，所以模型多吐几条无害 |
| `max_history` | `12` | **目前不生效**：`app.py` 构造 Advisor 时只传了 `interval` 和 `action_count`，没传 `max_history`，实际用的是 Advisor 自己的默认值 12 |
| `provider` | `"openai"` | `anthropic` 会让 KS 改打 `{base_url}/messages`，Ollama 没这个端点 |

---

## 4. 哪些**不要**改

### 4.1 `regions` 整段 —— 尤其是 `regions.match_time`

**不要把 KS 的 `regions.match_time` 和 `hok/config.py` 的 `MATCH_TIME_REGION` 同步成一致。**

当前两边的实际取值（2026-11-18 实测）：

| 位置 | `match_time` | 服务于 |
|---|---|---|
| KS `config.json` → `regions.match_time` | `[0.663, 0.004, 0.04, 0.029]` | KS 客户端 16:9 档（与 KS 代码默认值一致） |
| KS `config.json` → `regions.profiles.wide.match_time` | `[0.498, 0.0, 0.028, 0.076]` | KS 客户端 20:9 档（手机画面） |
| `hok/config.py` → `MATCH_TIME_REGION` | `[0.435, 0.0, 0.130, 0.105]` | **KPL 转播回放帧**（16:9 broadcast） |

两边服务于**不同的画面布局**：

- KS 客户端采的是**手机画面**（20:9 为主），HUD 计时器是个窄条，框窄一点才框得住；
- 本项目的时钟识别跑在 **16:9 的 KPL 转播回放帧**上，回放画面里的计时器是一块大区域，
  用 KS 的窄条去裁，实测**读出 0 个文本块**（见 `.superpowers/.../progress.md` 的实测记录）。

所以：**谁也别动**。改 KS 的会砸掉 KS 客户端的计时器识别；改本项目的会砸掉 KPL 回放帧的时钟读取。

> 📌 附带一条历史说明（避免以后有人「顺手对齐」）：
> `hok/config.py` 里 `MATCH_TIME_REGION` 的注释写着「取值 = KingsInsight 代码默认值」，
> 这条注释已经**过时**了 —— KS 的代码默认值现在是 `[0.663, 0.004, 0.040, 0.029]`，
> 和 KS 运行时 `config.json` 一致；`[0.435, 0.0, 0.130, 0.105]` 是本项目**自己**标定的转播帧区域。
> 值本身是对的、没动过，只是注释里的来历描述过时了。

### 4.2 其余 KS 配置段

`device` / `capture` / `ocr` / `radar` / `items` / `draft` / `server` / `push_server` /
`replay` / `match` —— 本任务一概不碰。

---

## 5. 校验脚本

### `scripts/verify_ks_integration.py`

只读，**绝不改 KS 的配置**。

~~~bash
# 只体检配置（不联网，秒回）
C:/Python311/python.exe scripts/verify_ks_integration.py

# 指定别的配置文件（比如备份对比）
C:/Python311/python.exe scripts/verify_ks_integration.py --config C:/path/to/config.json

# 真打一次本地 Ollama
C:/Python311/python.exe scripts/verify_ks_integration.py --probe
C:/Python311/python.exe scripts/verify_ks_integration.py --probe --model gemma4:26b

# 走 Ollama 原生端点(/api/generate + think=false)做对照,
# 用来区分「模型不行」和「KS 的请求形态不行」
C:/Python311/python.exe scripts/verify_ks_integration.py --probe --native --model gemma4:26b

# 打印推荐的 ai 段（直接抄进 config.json）
C:/Python311/python.exe scripts/verify_ks_integration.py --print-example
~~~

结论分三档：**错误**（不改就跑不起来）/ **警告**（能跑但大概率出问题）/ **提示**（不影响运行，但值得知道）。

### `hok/ks_integration.py`

可复用模块，三个入口：

| 函数 | 作用 |
|---|---|
| `check_ai_config(cfg)` | 只看配置，列出问题清单（不发网络请求） |
| `check_d_contract(payload)` | 校验 D 能力契约：action 在 10 个合法词表内、priority 在 P1/P2/P3 内、reason 非空 |
| `probe_ollama(...)` | 用 KS 同构请求体打一次 Ollama，输出交给 `hok.teacher.extract_json` 解析，再过 D 契约 |
| `probe_ollama_native(...)` | 走 Ollama 原生端点（`/api/generate` + `think=false`，与教师标注同一条路），作为对照 |

---

## 6. 常见故障排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `connection refused` / 连不上 | Ollama 没起 | `ollama list` 能列出模型才算起好了 |
| HTTP 404（路径） | `base_url` 少了 `/v1` | 改成 `http://127.0.0.1:11434/v1` |
| HTTP 404（model not found） | `ai.model` 和 `ollama create` 的名字不一致 | `ollama list` 对一遍名字 |
| HTTP 400 `registry does not have a template` | 导出的 GGUF 没带 chat template | 见 2.2 的警告；重导 GGUF 或补 `TEMPLATE(...)` |
| 界面显示「未配置」，一条建议都没有 | `ai.api_key` 为空 | 填任意非空字符串（`"ollama"`） |
| 界面显示「未配置」，但 api_key 看着有值 | api_key 以 `@` 开头，被 KS 当成「去本机取 token 的别名」 | 改成字面量，不要用 `@minimax-local` |
| 一直 `LLM 请求异常` / 超时 | `timeout` 太小，或模型冷启动 | `timeout` ≥ 120；本地 26B 冷启动 67s+；GPU 被别的任务占着时会排队更久 |
| 请求超时且 GPU 满 | Ollama 一次只加载一个模型，教师标注任务正占着 | 等教师标注跑完，或先停掉它 |
| 模型返回了**空内容**（界面没建议但日志无错） | 思考型模型把 `max_tokens` 预算烧在思考链上 | KS 的客户端**不会**发 `think=false`，只有非思考模型能直接用；思考型模型要改 KS 客户端（超出本任务范围） |
| 返回的不是 JSON | 模型没按格式输出 | D 类训练样本必须全是 JSON；KS 的 `chat_json` 解析不了就返回 None |
| `action` 不在词表内 | 模型自由发挥 | 训练侧用 `hok.teacher._normalize_d_actions` 归一化过，推理侧靠训练分布 |

---

## 7. 已知限制

1. **思考型模型接不进 KS（实测）。** KS 的 `LLMClient` 不发 `think=false`，而 `gemma4:26b` 这类
   思考模型默认开着思考链，会把 `max_tokens=600` 烧光、返回**空 content**。
   本项目的专精模型基座是 Qwen3-4B-Base（基座模型，非思考模型），没有这个问题。

   2026-11-18 在本机实测（`gemma4:26b`，GPU 被教师标注任务占着）：

   | 路径 | 请求 | 结果 |
   |---|---|---|
   | `/v1/chat/completions` | KS 同构请求体 | HTTP 200，耗时 250.7s，**content 为空**，思考链全写进了 `reasoning` |
   | `/v1/chat/completions` | 同上 + `"think": false` | HTTP 200，耗时 381.3s，**content 仍为空** —— 该端点**忽略** `think` 字段 |
   | `/api/generate` | 原生端点 + `think=false` | HTTP 200，耗时 138.5s，**通过** —— 合法 D 契约 JSON（3 条，action/priority 全合法）|

   结论：**KS 的 OpenAI 兼容路径接不了思考型模型**，不是模型不会做题，是请求形态把预算烧在了思考链上。
   要用思考型模型就得改 KS 的 `ai/client.py`（超出本任务范围）；本项目的专精模型（非思考基座）不受影响。

   原生端点实测输出（`--native`，`gemma4:26b`）：

   ~~~json
   {"actions": [{"priority": "P1", "action": "抓人", "reason": "敌方开龙露破绽，趁机反打拿掉对方龙坑节奏！"},
                {"priority": "P2", "action": "开龙", "reason": "趁对方龙坑空虚，直接抢龙反向压制！"},
                {"priority": "P3", "action": "支援", "reason": "打野刚拿人头，全员迅速靠拢形成多打少局面！"}]}
   ~~~
2. **`ai.max_history` 写什么都不生效**（见 3. 表格）。
3. **本项目没有改 KS 仓库的任何代码或配置**，只产出对接说明与校验脚本。
4. KS 的 advisor 与本项目的 D 训练**只有 system 提示词逐字节一致**
   （SHA-256 `a75e10db…`）；user 消息两边形态不同 —— KS 自己拼实时对局 JSON，
   本项目训练时用 `hok.prompts.build_user_prompt`。这符合原设计（Prompt 契约只锁 system）。
