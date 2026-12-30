# VoiceBox.Assistant.Speaker.Benchmark

面向 `VoiceBox.Assistant` 在线声纹认证链路的客观基准评测工具，支持**双层评测（L1 组件层 + L2 真实 `VoiceAssistant` 端到端链路）**，面向真因果流式说话人验证模型（`IStreamingSpeakerService`，默认 `VoiceBox.Speaker.Streaming`）进行跨版本、跨配置、跨阈值对比：

1. 默认提供方：`--provider streaming`（`VoiceBox.Speaker.Streaming`，256 维真因果流式编码器 + 内置 AS-Norm 背景库，默认常规阈值 `3.00` / 高置信 `3.80`）
2. 自定义模型与消融：支持 `--model-dir`、`--cohort`、`--window-ms`、`--threshold`、`--high-threshold`、`--disable-prior`、`--disable-session-adapt`
3. L2 联动验证：在同时启用声纹与打断时自动挂载说话人条件 DTD（`speaker_conditioned_dtd.onnx`）并校验编码器契约

## 两层评测模式

- **L1 组件级（`--eval-level component`，默认）**：精确测量 `WebRtcApmService` + `RenderAwarePlaybackBargeInDetector` + `SpeakerVerifier` 的声纹辨别与双讲策略；每条 trial 独立全新实例化 APM / DTD / VirtualClock 并同步排空后台推理队列，保证跨 trial 零污染、完全顺序无关。
- **L2 端到端（`--eval-level e2e`）**：通过 `VoiceAssistant.CreateBuilder().BuildForBenchmark(...)` 接入真实 `FireRedVAD` + `SherpaOnnxKws`（`"嗨小问"` / `"你好问问"`）+ `WebRtcApmService` + `RenderAwarePlaybackBargeInDetector` + `SpeakerVerifier`（含真实 `InferenceTimeoutMs` 超时与状态机门控），直接输出联合 `GatedTPR` / `GatedFAR` 与上游唤醒/VAD 检出率。

## 冻结数据集 v2（`VoiceBox-Speaker-Evaluation-v2`）

- 严格按说话人/会话连通分量划分独立 `dev`（~30%，含 `smoke`）与锁定 `test`（~70%）集合，调参只在 `dev` 进行，最终汇报使用 `test`。
- 统一规范说话人标识（`corpus:raw_id`），解码级 PCM16 SHA-256 查重与防泄露拦截，构建时强断言校验并输出 `manifest.json`、`source_map.json`、`eval_exclusion_manifest.json` 与 `dataset_summary.json`。
- 自动裁剪超长注册/测试音频（≤ 4.8s），避免因超过 `SpeakerVerifier` 6s 过期窗口产生无效超时。

## 评测场景（S1–S8 + 可选 S9）

| 场景 | 内容 | 目的 |
| --- | --- | --- |
| `SingleTalkCore` (S1) | CN-Celeb1 严格单一体裁注册 -> 未见体裁测试、MagicData-RAMC、AISHELL-1/3，分离同语料与跨语料冒充 | 单讲基本盘（TPR/FAR、条件 Score-EER、Cluster Bootstrap CI） |
| `SingleTalkShort` (S2) | MagicData-RAMC 真实短句（按实测音频时长严格区分 `<450ms` vs `450–800ms`）+ 同房间搭档冒充 | 短语音响应速度与防误接受 |
| `NoisyReverb` (S3) | 9 组**同源干声控制变量配对因子实验**（洁净基线 / 纯混响 / 纯噪声 / 混响+环境噪 15/5/0 dB / 音乐 / 多人中文 Babble），强制跨物理房间 RIR | 精确分解混响、稳态噪、音乐与 Babble 衰减 |
| `BargeInDoubleTalk` (S4) | 播放期双讲打断（SER +6/0/-3/-6 dB、多样化起始偏移、双讲期间回声路径突变、跨房间回声、扬声器非线性失真与 ±50ppm 漂移） | 双讲打断通过率、联合 `GatedTPR/FAR`、TTV |
| `BargeInPureEcho` (S5) | 320 条 × 18s（16s 暴露）合成高压纯回声 + 真实硬件 AEC-Challenge 纯回声（实测暴露时长 ≥ 3.0h） | 纯回声误接受率（独立 2s 不应期事件 `EvFA/h` 与 95% Poisson 上界） |
| `WakeupSameWord` (S6) | Mobvoi `p_test` 真实 1m/3m/5m 远近场同词唤醒（含双唤醒词注册、5m 冒充补齐、同句 `normal_kws` vs `strong_kws` 配对） | 同词同性别唤醒防冒充与强 KWS 路径收益 |
| `WarmSessionSecurity` (S7) | 双轮连续对话（Turn 1 主人匹配后 Turn 2 主人短句 vs 搭档/冒充劫持），支持 `--disable-prior` / `--disable-session-adapt` 消融 | `RecentOwnerPrior` 与 `SessionOwnerAdaptation` 收益与安全性 |
| `RealMultiDomain3DSpeaker` (S8a) | 3D-Speaker Test 单因子细分（纯跨设备 / 纯跨距离 / 纯跨方言 / 多因子偏移）与近远场冒充 | 真实域偏移与信道均值先验退化验证 |
| `RealMeetingAliMeeting` (S8b) | AliMeeting Test 近场注册 -> 远场单讲、跨会议室冒充与真实双人重叠冒充 | 真实远场会议与真实重叠说话人 |
| `CustomRealHome` (S9, 可选) | 通过 `--custom-real <dir>` 接入真实家庭实录（`<owner>/enroll\|positive\|negative/*.wav`） | 实机零合成闭环验收 |

## 常用命令

```powershell
# 1. 自检（含合成器、条件 ROC 指标、以及跨 trial 顺序无关性检验）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- --self-test

# 2. 生成并冻结 v2 基准评测集（数据源默认位于 D:\Temp\voicebox_speaker\datasets）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- --prepare-dataset

# 3. 在当前分支运行 smoke / dev / test / full 评测（L1 组件层，默认 --provider streaming）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- `
  --suite test --provider streaming --output artifacts/cur_streaming.json --csv artifacts/cur_streaming.csv --md artifacts/cur_streaming.md

# 4. 在 dev 集执行真实策略重放阈值扫描（不依赖离线分数近似）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- `
  --mode sweep --suite dev --provider streaming --sweep-range 2.2:4.0:0.2 --sweep-md artifacts/sweep_streaming.md

# 5. L2 真实 VoiceAssistant 端到端评测（FireRedVAD + SherpaOnnxKws + Speaker-Conditioned DTD + SpeakerVerifier）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- `
  --eval-level e2e --suite smoke --provider streaming --md artifacts/e2e_smoke.md

# 6. 一键跨分支对比（自动为 main 拉取临时只读 worktree，绝不改动 main 分支）
pwsh scripts/compare-speaker-branches.ps1 -Suite smoke
pwsh scripts/compare-speaker-branches.ps1 -Suite test -ExecutionProvider cuda
```
