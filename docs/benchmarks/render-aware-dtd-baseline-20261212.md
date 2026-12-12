# Render-Aware DTD 双讲打断基线（2026-12-12）

**当前基线为 `d555e8e`。声学误触发减少，但中文端到端打断召回率下降，严格对比结果为 `Regressed`。** 1,349 条声学用例和 164 条端到端用例全部完成，执行错误为 0。本记录用于后续回归比对，当前版本未通过发布验收。

对照选用同日优化前的 [B2 最终实测版](./render-aware-dtd-learned-echo-bugfix-plan.md#62-2026-12-12-实测结果)，原始证据位于 `artifacts/ab-learned-echo-20261212/candidate-b2/`。两次运行的数据集、命令参数、执行后端、环境和共享模型通过一致性检查。[10 月基线](./render-aware-dtd-baseline-20261012.md)保留作历史参考，本机缺少该次原始报告，未用于逐条对比。

## 声学判定

`prepared-phase1`（schema 2.1）以 16 kHz、每回调 256 个采样点运行。1,349 条录音含 461 条双讲正样本、888 条远端单讲负样本，共 1,022 个独立簇。延迟只对 96 条有近端起点标注的合成样本计算，漏检按右删失处理。

| 指标 | 优化前 B2 | 当前基线 |
|---|---:|---:|
| TP / FN / FP / TN | 432 / 29 / 29 / 859 | 436 / 25 / 15 / 873 |
| 召回率（95% 置信区间） | 93.71%（91.11%–95.86%） | 94.58%（92.12%–96.60%） |
| 精确率 / 特异度 | 93.71% / 96.73% | 96.67% / 98.31% |
| 远端误触发次数/小时（单侧 95% 上界） | 6.908（9.419） | 3.507（5.400） |
| 负样本累计时长 | 4.198 小时 | 4.277 小时 |
| 合法起点至判定 P50 / P95 | 396 / 2,192 ms | 286 / 2,139 ms |
| 延迟观测 / 删失 | 95 / 1 | 93 / 3 |
| 全部移动双讲检出 | 165/183 | 170/183 |
| 噪声集普通双讲 / 移动双讲检出 | 28/30、25/30 | 26/30、26/30 |

原有 29 条误触发中消除了 18 条，新增 4 条。原有 29 条漏检中找回了 10 条，新增 6 条，分别来自噪声集 3 条、合成集 2 条、ICASSP 2022 移动双讲 1 条。两次均无提前触发。在两轮都检出的 93 条合成样本中，70 条判定提前，20 条延后，3 条不变。

低 SER（−10 至 −6 dB）检出从 23/24 降至 22/24，2 条删失使该分组的 P95 无法给出有限值。

23 项门禁中 3 项通过、4 项失败、16 项证据不足。总体召回率通过。误触发率上界超过每小时 1 次，判定 P95 超过 700 ms，噪声集普通双讲和移动双讲的召回率均为 86.67%，低于 90% 目标。其中普通双讲从证据不足降为失败。

## 中文端到端打断

`nightly-e2e`（schema 3.0）包含 164 条用例，每回调 160、256、480 个采样点的用例分别有 53、59、52 条。按来源合并后得到 141 个独立簇，含 87 个正样本簇和 54 个负样本簇。延迟只统计有观测的簇，提前触发不计为成功，漏检和提前触发另计删失。

| 指标 | 优化前 B2 | 当前基线 |
|---|---:|---:|
| 听到、接受、停播召回率（三项相同） | 74/87（85.06%） | 70/87（80.46%） |
| 听到延迟 P50 / P95 | 390 / 1,468 ms | 490 / 1,975 ms |
| 听到延迟删失簇数 | 13 | 17 |
| 控制停播 / 设备排空 P95 | 1,468 / 1,471.5 ms | 1,975 / 1,985 ms |
| 含房间混响的可听停播 P95 | 2,211.4 ms | 2,722.1 ms |
| 纯回声触发 / 误接受簇数 | 6 / 6 | 3 / 3 |
| 误接受次数/小时（负样本 0.203 小时） | 29.60 | 14.80 |
| 提前触发簇数 | 3 | 1 |
| 综合字错率 / 完全匹配率 | 48.33% / 24.14% | 53.71% / 21.84% |

原先成功的正样本簇中有 6 个变为漏检，1 个变为提前触发。原先提前触发的 3 个簇本次均成功打断。指令场景（`valid-command`）从 31/31 降至 28/31，新增漏检为 `e2e-005`、`e2e-030`、`e2e-034`。自然问句从 27/32 升至 29/32，但听到延迟 P95 从 1,337.2 ms 增至 2,644 ms。纯回声误触发消除 4 个簇，新增 1 个簇。

5 项门禁中，执行完整性和设备排空 P95（上限 2,035 ms）通过。听到召回率低于 85%，由通过降为失败。听到延迟 P95 超过 1,000 ms，误接受率超过每小时 1 次。

## 复核与原始证据

- 评测提交为 `d555e8eda848a20c63058eb6081570050401d333`。运行时已跟踪文件无差异。工作区含与评测无关的未跟踪目录，声学报告因此记录为 `dirty`。
- 使用 `VoiceBox-Assistant-Evaluation-v2` 固定集，manifest SHA-256 为 `0C9219CEE1F14FD4046A20C483DB6F91BB205F53093181240716260D0B8F0666`。
- DTD 仍用 v6 candidate-01（epoch 147，阈值 0.55，CPU），ONNX SHA-256 为 `3EB35D158CCAD47A072BFD57DBD99467E522F41A4D9FF414E4C6399F6245F156`。WebRTC APM 使用 CPU，声学阶段关闭 NS，端到端阶段开启 NS，均关闭 AGC2。
- Qwen3-ASR 1.7B FP16 和 FireRed VAD 使用 CUDA，VoxCPM 0.5B INT8 使用 CPU，种子为 23。未开启声纹验证或流重启。
- Windows 11 企业版 LTSC 10.0.26300，.NET SDK 11.0.100，运行时 .NET 10.0.15，Ryzen 9 9950X，RTX 5070 Ti（驱动 621.47）。

Release 构建 0 警告、0 错误，评测器自检通过，`VoiceBox.Assistant.Tests` 通过 126/126。声学阶段耗时 394.0 秒（RTF 0.0202），端到端阶段耗时 194.3 秒（RTF 0.1074）。运行前后 manifest 和模型哈希一致，清单中 3,205 个文件的 SHA-256 全部校验通过。

本机将完整证据保存在 Git 忽略的 `artifacts/baseline-20261212-current-model/`。后续候选按[评测说明](../../src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark/README.md#基线与候选严格对比)使用该目录作为 `--baseline-evidence`。本次两个阶段均未传入 `--enforce-gates`，性能判定以 JSON 中的 `gates` 为准。联合对比使用 `--enforce-comparison`，退出码为 1。

- [声学报告](../../artifacts/baseline-20261212-current-model/acoustic.json) · [逐条结果](../../artifacts/baseline-20261212-current-model/acoustic.cases.csv) · [分类与延迟变化](../../artifacts/baseline-20261212-current-model/acoustic-diff.csv)
- [端到端报告](../../artifacts/baseline-20261212-current-model/e2e.json) · [逐条结果](../../artifacts/baseline-20261212-current-model/e2e.cases.csv) · [按簇判定与逐条延迟](../../artifacts/baseline-20261212-current-model/e2e-diff.csv)
- [联合对比](../../artifacts/baseline-20261212-current-model/comparison.json) · [分组差异](../../artifacts/baseline-20261212-current-model/comparison.csv) · [运行状态](../../artifacts/baseline-20261212-current-model/run-status.json) · [输入校验](../../artifacts/baseline-20261212-current-model/assets-verified.json)
- [基线自比](../../artifacts/baseline-20261212-current-model/self-comparison.json)通过，4,259 项指标一致。复测可查阅[原始命令](../../artifacts/baseline-20261212-current-model/commands.txt)和[本机复跑脚本](../../artifacts/baseline-20261212-current-model/replay.ps1)。
- 对比器读取 `dataset-manifest.sha256.txt`、`commands.txt`、`execution-backends.txt`、`model-files.sha256.csv`、`dotnet-info.txt`、`os.txt`、`cpu.txt` 和 `nvidia-smi-q.txt`。另存 `packaged-models.sha256.csv`，逐个核对独立构建目录与项目 Release 目录的模型。
