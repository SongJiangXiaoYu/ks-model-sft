# hok-model —— 王者荣耀专精模型（KS 模型）

为 ../KingsInsight/ 训练王者荣耀领域专精模型。

## 组成
- **文本模型** Qwen3-4B-Base + QLoRA → A(知识问答) / B(复盘) / C(BP决策) / D(战术指令)
- **视觉模型** Qwen3-VL-2B-Instruct + QLoRA → 画面理解（技能释放/走位/视野）

## 数据来源
- KPL 官方接口：hok.config.HOK_API_BASE（无需登录）
- 腾讯视频回放：yt-dlp 720P → ffmpeg 抽帧 → 原视频立即删除
- KS 自采真实对局

## 快速复现
~~~bash
cd <LOCAL_PATH>
C:/Python311/python.exe scripts/collect_kpl.py --league 20230004
C:/Python311/python.exe scripts/download_frames.py
C:/Python311/python.exe scripts/build_aligned.py
C:/Python311/python.exe scripts/run_teacher.py --teacher ollama
C:/Python311/python.exe scripts/build_dataset.py
C:/Python311/python.exe scripts/train_text.py
C:/Python311/python.exe scripts/train_vision.py
C:/Python311/python.exe scripts/evaluate.py
C:/Python311/python.exe scripts/deploy.py
~~~

## 接入 KingsInsight
KS 侧不用改代码（ai/client.py 已支持 OpenAI 兼容协议），只改 KingsInsight 的 config.json 的 ai 段。
端到端流程、配置示例与故障排查见 **[docs/ks_integration.md](docs/ks_integration.md)**。

~~~bash
C:/Python311/python.exe scripts/verify_ks_integration.py            # 配置体检（只读）
C:/Python311/python.exe scripts/verify_ks_integration.py --probe    # 真打一次本地 Ollama
~~~

## 环境约束
- 显存 8GB（8188 MiB），训练前必须关闭 Chrome/Edge/LDPlayer/Word/微信
- ffmpeg 必须用 KS 自带版本，见 hok.config.FFMPEG_DIR
- 删除文件用 mavis-trash.cmd，禁止 Remove-Item

---

## 关于本仓库

本仓库是**个人独立开发**项目的公开发布版本（作者：张越，GitHub：@SongJiangXiaoYu）。

发布版本相对本地开发仓做了收敛，便于他人复现与审阅：剔除模型权重、原始数据集、依赖与构建产物、
本机绝对路径与任何凭据私钥；不保留历史提交，仅提供当前可验证快照。

- 产品主页：https://a8chcdl4jka39.space.mcode.cn
- 许可证：MIT（见 [LICENSE](LICENSE)）
