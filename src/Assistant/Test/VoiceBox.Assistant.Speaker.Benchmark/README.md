# VoiceBox.Assistant.Speaker.Benchmark

面向 `VoiceBox.Assistant` 在线声纹认证链路（`WebRtcApmService` + `RenderAwarePlaybackBargeInDetector` + `SpeakerVerifier`）的端到端客观基准评测工具，用于跨分支、跨算法、跨模型公平对比：

1. `main` 分支（旧版原始余弦相似度）
2. 当前分支（AS-Norm Z-score）
3. 未来真正流式声纹模型（支持自定义 `--model-dir` / `--cohort` / `--window-ms` / `--hop-ms`）

## 评测场景（S1–S8 + 可选 S9）

| 场景 | 内容 | 目的 |
| --- | --- | --- |
| `SingleTalkCore` (S1) | CN-Celeb1 跨体裁、MagicData-RAMC、AISHELL-1/3，含同性别强冒充 | 单讲基本盘（EER / FRR@FAR=1% / TTV） |
| `SingleTalkShort` (S2) | MagicData-RAMC 真实短句（250–800ms）+ 同房间搭档冒充 | 短语音响应速度与防误接受 |
| `NoisyReverb` (S3) | 独立测试房 RIR（BUT_ReverbDB / DNS）+ 环境噪 / 音乐 / 多人中文 Babble（15/5/0 dB） | 远场混响与嘈杂环境鲁棒性 |
| `BargeInDoubleTalk` (S4) | 播放期双讲打断（SER +6/0/-6 dB、扬声器非线性失真、±50ppm 时钟漂移、完整 DTD + LinearAEC 链路） | 双讲打断通过率、TTV、冒充拦截 |
| `BargeInPureEcho` (S5) | 合成高压纯回声（含回声路径突变）+ AEC-Challenge 真实硬件纯回声（≥1.8h 暴露时长） | 纯回声误接受率（FA/h 与 95% Poisson 上界） |
| `WakeupSameWord` (S6) | Mobvoi `p_test` 真实 1m/3m/5m 远近场同词唤醒（正常 KWS vs 强 KWS 一票路径） | 同词同性别唤醒防冒充 |
| `WarmSessionSecurity` (S7) | 双轮连续对话（Turn 1 主人匹配后，Turn 2 主人短句续讲 vs 搭档/冒充劫持） | `RecentOwnerPrior` 与 `SessionOwnerAdaptation` 收益与安全性 |
| `RealMultiDomain3DSpeaker` (S8a) | 3D-Speaker Test 真实跨设备、跨距离、跨方言 | 真实域偏移与信道均值先验退化验证 |
| `RealMeetingAliMeeting` (S8b) | AliMeeting Test 近场注册 -> 远场单讲 & 真实多人重叠会议语音 | 真实远场会议与真实重叠说话人 |
| `CustomRealHome` (S9, 可选) | 通过 `--custom-real <dir>` 接入真实家庭实录（`<owner>/enroll|positive|negative/*.wav`） | 实机零合成闭环验收 |

## 常用命令

```powershell
# 1. 自检（无需外部数据集，几秒跑完）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- --self-test

# 2. 生成并冻结基准评测集（同时输出 eval_exclusion_manifest.json 供未来训练防泄露）
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- --prepare-dataset

# 3. 在当前分支运行 smoke / full 评测
dotnet run -c Release --project src/Assistant/Test/VoiceBox.Assistant.Speaker.Benchmark -- `
  --suite smoke --provider wespeaker --output artifacts/cur_ws.json --csv artifacts/cur_ws.csv --md artifacts/cur_ws.md

# 4. 一键跨分支对比（自动为 main 拉取临时只读 worktree，绝不改动 main 分支）
pwsh scripts/compare-speaker-branches.ps1 -Suite smoke
pwsh scripts/compare-speaker-branches.ps1 -Suite full -ExecutionProvider cuda
```
