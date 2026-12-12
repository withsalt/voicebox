# Render-Aware DTD `learnedEcho` DSP Bug 修复与 A/B 评测实施方案

> **2026-12-12** 已复现并修复残余率上限和保护期概率学习问题。实测结果见第 6.2 节。以下保留修复前代码和原始评测假设，便于复核。
> **前置基线**：`VoiceBox.Assistant` 全量架构重构已完成并通过全部门禁（全解决方案 0 错误、`VoiceBox.Assistant` 0 警告、`VoiceBox.Assistant.Tests` 78/78 通过、`AecChallenge.Benchmark --self-test` 通过）；`RenderAwareDtdEvidencePolicy.cs` 保持重构前 0 行改动（精确 Baseline A）。

---

## 1. 背景与目标

在 `VoiceBox.Assistant` 源码审计中，发现 `RenderAwareDtdEvidencePolicy.cs` 的 `learnedEcho` 分支存在一处高危 DSP 逻辑缺陷（区间上下界写反）。为确保架构重构期间声学行为位级不变，该 Bug 在重构阶段被刻意冻结，并在 [RenderAwareAcousticGoldenTests.cs](../../src/Assistant/Test/VoiceBox.Assistant.Tests/RenderAwareAcousticGoldenTests.cs) 场景 #4 中显式锁定为 Baseline A 行为。

本专项的目标：
1. 在配备官方语料的环境中，先冻结当前代码的 **Baseline A**（Phase 1 声学 + 可选 Phase 2 E2E）报告；
2. 修复 `RenderAwareDtdEvidencePolicy.cs` 中 `learnedEcho` 逻辑缺陷，并补齐单元测试与 Golden Tests 边界覆盖；
3. 在完全一致的数据集、回调粒度、模型与执行后端下运行 **Candidate B**，通过逐切片与逐 case 对比验证：**远端单讲误触发（FP/h）有效下降，同时双讲召回率（特别是低 SER / noisy / movement 切片）与合法起点到判定延迟（P50/P95）无不可接受退化**。

---

## 2. 缺陷根因与信号链级联分析

### 2.1 修复前的代码（Baseline A）

位置：[RenderAwareDtdEvidencePolicy.cs](../../src/Assistant/VoiceBox.Assistant/Modules/BargeIn/RenderAware/Policies/RenderAwareDtdEvidencePolicy.cs)（第 11–22 行、第 81–96 行、第 112–122 行）：

```csharp
private const double BootstrapEchoResidualRatio = 0.20;
private const double TrustedEchoResidualCeiling = 0.65;
private const double LearnedPostAecMargin = 1.60;
private const double LearnedCaptureMargin = 1.80;
private const double LearnedResidualMargin = 1.50;
private const float PureEchoModelMargin = 0.12f;
...
if (profile.IsReliable)
{
    double postAecUpper = profile.PredictedPostAecRms * LearnedPostAecMargin;
    double captureUpper = profile.PredictedCaptureRms * LearnedCaptureMargin;
    double residualUpper = Math.Max(BootstrapEchoResidualRatio, profile.PredictedResidualRatio * LearnedResidualMargin);
    float learnedSmoothedUpper = Math.Max(
        _decisionThreshold + PureEchoModelMargin,
        profile.PureEchoSmoothedProbabilityUpper + PureEchoModelMargin);
    bool learnedEcho = evidence.PostAecRms <= postAecUpper &&
        evidence.CaptureRms <= captureUpper &&
        evidence.PostAecResidualRatio >= TrustedEchoResidualCeiling && // <--- BUG：方向写反
        evidence.PostAecResidualRatio <= residualUpper &&
        evidence.SmoothedProbability <= Math.Min(1, learnedSmoothedUpper);
    if (learnedEcho)
        echoSupport = Math.Max(echoSupport, 0.90);
}
...
double score = modelSupport * (1.0 - 0.85 * echoSupport) + preservedSupport * (1.0 - modelSupport * 0.25);
bool trustedEcho = evidence.EchoLearningEnabled &&
    hasUsablePostAec &&
    !evidence.IsNearEndSpeech &&
    evidence.AlignmentConfidence >= MinimumTrustedAlignmentConfidence &&
    evidence.RenderRms > 1e-5 &&
    evidence.CaptureRms > 1e-4 &&
    evidence.PostAecResidualRatio <= TrustedEchoResidualCeiling &&
    modelSupport <= 0.40 &&
    Math.Max(inputCorrelation, outputCorrelation) >= MinimumLearningCorrelation;
```

### 2.2 数学矛盾证明

1. **常规学习样本的残余率上限为 0.65**。`trustedEcho` 要求 `PostAecResidualRatio <= TrustedEchoResidualCeiling`。预测值来自分桶直方图的分位数，还会受第 2.3 节所述保护期样本影响。
2. **正常收敛区间内 `learnedEcho` 恒为 `false`**：
   - `residualUpper = max(0.20, 1.50 * PredictedResidualRatio)`。
   - 当 `PredictedResidualRatio < 0.65 / 1.50 ≈ 0.4333` 时，`residualUpper < 0.65`。
   - 第 91–92 行要求 `PostAecResidualRatio >= 0.65 && PostAecResidualRatio <= residualUpper`，对应区间 `[0.65, residualUpper]` **为空集**，`learnedEcho` 永远无法触发！
3. **高残余区间内行为完全倒置**：
   - 当 `PredictedResidualRatio >= 0.65 / 1.50` 时，旧区间才非空。例如预测值为 0.60 时，旧区间为 `[0.65, 0.90]`，会漏掉 0.30 的回声，也可能拦截 0.72 的近端语音。

### 2.3 为何不能直接删掉 `TrustedEchoResidualCeiling` 检查，而必须保留为上限（`<= 0.65`）

两个独立原因决定 `residualUpper` **必须**以 `TrustedEchoResidualCeiling (0.65)` 封顶：
1. 当 `PredictedResidualRatio ∈ (0.4333, 0.65]` 时，`PredictedResidualRatio * LearnedResidualMargin (1.50)` 最高可达 `0.975`，超过 `TrustedEchoResidualCeiling (0.65)`。
2. [RenderAwarePlaybackBargeInDetector.cs](../../src/Assistant/VoiceBox.Assistant/Modules/BargeIn/RenderAware/Controllers/RenderAwarePlaybackBargeInDetector.cs) 第 547–565 行的 `guardedEchoLearning` 路径在 `AcousticPathChangeGuard` 保护期内写入 `RuntimeEchoProfile` 时，**没有**校验 `residualRatio <= TrustedEchoResidualCeiling`。路径突变导致 WebRTC AEC 短暂发散时，`PredictedResidualRatio` 可能短期大于 `0.65`。

因此 `TrustedEchoResidualCeiling` 的真实语义正如其名——是 `learnedEcho` 允许判为可信回声的**硬上限（Ceiling）**，而非下限。

### 2.4 下游决策与累积器级联效应（A/B 重点关注点）

当 `learnedEcho` 从 `false` 变为 `true` 时，沿信号链会产生两层叠加效应：

1. **单帧因果评分否决**（`RenderAwareDtdEvidencePolicy.cs:46-54, 94-95, 112`）：
   - `echoSupport = Math.Max(echoSupport, 0.90)`。
   - 在未触发 `preservedNearEnd`（`preservedSupport == 0`）时：
     `score = modelSupport * (1 - 0.85 * 0.90) = 0.235 * modelSupport <= 0.235 < 0.50` -> `Accepted = false`。
   - 只要 `modelSupport < 0.90`，就有 `echoSupport (0.90) > modelSupport` -> `EchoLike = true`，`Reason = "render-aware-dtd-causal-echo-veto"`。
2. **决策累积器衰减级别升级**（`RenderAwarePlaybackBargeInDetector.cs:526`）：
   ```csharp
   double rejectDecay = evidenceDecision.EchoLike || pathChangeGuarded ? CausalEchoRejectDecay : EvidenceAbsentRejectDecay;
   ```
   - [BargeInDecisionAccumulator.cs](../../src/Assistant/VoiceBox.Assistant/Modules/BargeIn/Policies/BargeInDecisionAccumulator.cs) 对拒绝帧执行 `scoreMs = Math.Max(0, scoreMs - durationMs * rejectDecay)`。20 ms 的普通拒绝帧扣 7 ms，回声帧或路径保护期内的拒绝帧扣 20 ms。例如原有 60 ms 积分，扣除一个回声帧后还剩 40 ms。

**由此推导出本次 A/B 对比的核心观察假设**：
- **预期收益**：显著压低远端单讲误触发（参考 [2026-10-12 基线](./render-aware-dtd-baseline-20261012.md)：Phase 1 基线有 **33 条 FP / 7.903 次/小时**，E2E 基线有 **6 条 echo-only heard/accepted / 29.60 次/小时**），尤其针对非线性失真、强混响或 WebRTC AEC 残余率落在 `0.20–0.65` 的远端单讲片段。
- **重点盯防的退化风险**：
  - **低 SER 轻声双讲 / 强噪声双讲 / `double-talk-with-movement`**（2026-10-12 基线中 `noisy` 与 `double-talk-with-movement` 召回率均为 86.67%）。如果起音帧或词间短间隙满足回声条件，较快的积分衰减可能拉长判定延迟，甚至导致双讲漏检。

---

## 3. 代码修复方案

### 3.1 主候选方案（Candidate B1 — 最小原意修复，首选执行）

修改 [RenderAwareDtdEvidencePolicy.cs](../../src/Assistant/VoiceBox.Assistant/Modules/BargeIn/RenderAware/Policies/RenderAwareDtdEvidencePolicy.cs) 第 81–96 行：

```diff
             if (profile.IsReliable)
             {
                 double postAecUpper = profile.PredictedPostAecRms * LearnedPostAecMargin;
                 double captureUpper = profile.PredictedCaptureRms * LearnedCaptureMargin;
-                double residualUpper = Math.Max(BootstrapEchoResidualRatio, profile.PredictedResidualRatio * LearnedResidualMargin);
+                double residualUpper = Math.Clamp(
+                    profile.PredictedResidualRatio * LearnedResidualMargin,
+                    BootstrapEchoResidualRatio,
+                    TrustedEchoResidualCeiling);
                 float learnedSmoothedUpper = Math.Max(
                     _decisionThreshold + PureEchoModelMargin,
                     profile.PureEchoSmoothedProbabilityUpper + PureEchoModelMargin);
                 bool learnedEcho = evidence.PostAecRms <= postAecUpper &&
                     evidence.CaptureRms <= captureUpper &&
-                    evidence.PostAecResidualRatio >= TrustedEchoResidualCeiling &&
                     evidence.PostAecResidualRatio <= residualUpper &&
                     evidence.SmoothedProbability <= Math.Min(1, learnedSmoothedUpper);
                 if (learnedEcho)
                     echoSupport = Math.Max(echoSupport, 0.90);
             }
```

> **等价性说明**：对于所有非负有限数，上述写法与单字符修复（第 91 行 `>=` 改为 `<=`）在数学上 **100% 位级等价**；将 `TrustedEchoResidualCeiling` 折入 `residualUpper` 可直接消除冗余比较并清晰表达上限语义。每行长度均严格遵守仓库 `AGENTS.md`（≤160 字符单行、>160 字符每项一行）。

### 3.2 原备选方案（未采用）

> **纪律要求**：严禁在未拿到 B1 完整 A/B 报告前提前叠加任何参数调整。仅当 B1 逐 case CSV 证明出现系统性 TP → FN 或 P95 劣化时，再针对对应失败模式单变量验证以下候选：

| 候选编号 | 触发前提（来自 B1 逐 case CSV 证据） | 单变量改动假设 |
|---|---|---|
| **Candidate B2** | B1 误杀集中于 `SmoothedProbability ∈ [0.55, 0.67]` 的低 SER 双讲起音帧（DTD 已经高置信判为近端，但因 `_decisionThreshold + 0.12 = 0.67` 的保底上限被 `learnedEcho` 强行否决） | 收紧 `learnedSmoothedUpper`：去掉 `_decisionThreshold + PureEchoModelMargin` 保底（仅使用 `profile.PureEchoSmoothedProbabilityUpper + PureEchoModelMargin`，或将保底上限下调至 `_decisionThreshold`） |
| **Candidate B3** | B1 中双讲短间隙内的积分衰减导致 P95 延迟上升 | 提高 `learnedEcho` 的相关性门槛（如要求 `Math.Max(inputCorrelation, outputCorrelation) >= MinimumLearningCorrelation (0.25)` 或更高），或区分 bootstrap 极低残余与 learned 残余的 `echoSupport` 权重 |

### 3.3 最终修复保留保护期的声学学习，仅用可信回声校准模型概率

单独修正残余率上限后，B1 漏掉了短指令“雪落”（`e2e-029-aishell3-test-SSB05340133`）。单条重放也能复现。该样本在 4,140 ms 处的残余率为 0.587，平滑近端概率约为 0.999。保护期样本把 `PureEchoSmoothedProbabilityUpper` 推到 1.0，进而使这帧满足回声否决条件。即使 `EchoLike` 为假，`echoSupport` 仍可使分数低于接收阈值。合成双讲样本 `synthetic-320` 等也出现了相同现象。

最终版在 B1 基础上修改了 [RuntimeEchoProfile.cs](../../src/Assistant/VoiceBox.Assistant/Modules/BargeIn/RenderAware/Estimation/RuntimeEchoProfile.cs) 的采样条件。保护期内仍可更新声学包络，只有 `TrustedEcho` 帧才更新纯回声概率直方图。模型阈值、相关性门槛和累积器衰减系数均保持不变。本机产物目录 `candidate-b2` 对应该实测版本，第 3.2 节的降阈值方案未执行。

---

## 4. 单元测试更新方案

修改 [RenderAwareAcousticGoldenTests.cs](../../src/Assistant/Test/VoiceBox.Assistant.Tests/RenderAwareAcousticGoldenTests.cs)：

1. **更新场景 #4**（原第 81–100 行，解除重构期冻结断言）：`PostAecResidualRatio = 0.30` 落在 `[0.20, min(0.65, 0.25 * 1.50 = 0.375)]` 内，现在应被 `learnedEcho` 判定为 `EchoLike = true`、`Reason = "render-aware-dtd-causal-echo-veto"`。
2. **参数化测试** `LearnedEchoRespectsResidualLimitsAndConfidence` 覆盖 0.20、0.375、0.376、0.65 等边界和以下场景。
   - **边界 A（核心误报拦截）**：可靠 profile（`PredictedResidualRatio = 0.25`）+ DTD 误报（`IsNearEndSpeech = true, Probability = 0.60, SmoothedProbability = 0.58 <= 0.67`）+ 包络内回声（`PostAecResidualRatio = 0.30`）-> `Accepted = false, EchoLike = true, Reason = "render-aware-dtd-causal-echo-veto"`。
   - **边界 B（`TrustedEchoResidualCeiling = 0.65` 封顶防误杀）**：高残余 profile（`PredictedResidualRatio = 0.60`，使 `1.5 * 0.60 = 0.90 > 0.65`）+ 帧 `PostAecResidualRatio = 0.72` + `IsNearEndSpeech = true` -> 受 `0.65` 上限拦截，`learnedEcho = false`，**不被误杀**（`Accepted = true, EchoLike = false`）。
   - **边界 C（`guardedEchoLearning` 污染防护）**：路径突变后 profile `PredictedResidualRatio = 0.85` + 帧 `PostAecResidualRatio = 0.70` -> 同样被 `0.65` 上限拦截，`Accepted = true, EchoLike = false`。
   - **边界 D（强模型置信度突破 `learnedSmoothedUpper` 放行）**：可靠 profile + 包络内残余，但 `SmoothedProbability = 0.85 > 0.67` -> `learnedEcho = false`，强近端语音放行（`Accepted = true, EchoLike = false`）。
   - **边界 E（不可靠 profile 门控）**：`Reliability = 0.50 < 0.75`（`IsReliable == false`）+ 同边界 A 帧 -> `learnedEcho` 不介入（`Accepted = true, EchoLike = false`）。

3. **流式测试** `SpeechDuringPlaybackGainGuardDoesNotRaiseThePureEchoProbabilityLimit` 在播放增益上升时持续输入高置信度近端语音，验证保护期内声学学习生效且保护期结束后语音能通过判定。此测试在 B1 失败，在最终版通过。

以下保留最初的测试向量示例。实际测试按采集 RMS 与残余率计算 AEC 后 RMS。

```csharp
        // 4. Reliable profile vetoes learned residual echo inside [0.20, min(0.65, 1.5 * PredictedResidualRatio)].
        var highResidualEcho = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: false,
            Probability: 0.25f,
            SmoothedProbability: 0.24f,
            CaptureRms: 0.08,
            RenderRms: 0.12,
            RenderCorrelation: 0.75,
            AlignmentConfidence: 0.90,
            HasPostAecEvidence: true,
            PostAecRms: 0.024,
            PostAecResidualRatio: 0.30,
            PostAecRenderCorrelation: 0.55);
        RenderAwareDtdEvidenceDecision d4 = policy.Evaluate(in highResidualEcho, in reliable);
        Assert.False(d4.Accepted);
        Assert.True(d4.EchoLike);
        Assert.True(d4.TrustedEcho);
        Assert.Equal("render-aware-dtd-causal-echo-veto", d4.Reason);
```

```csharp
    [Fact]
    public void RenderAwareDtdEvidencePolicy_LearnedEcho_EnforcesResidualCeilingAndMargins()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var reliable = new RuntimeEchoProfileSnapshot(
            Reliability: 0.90,
            TrustedEchoDurationMs: 600,
            RelevantEchoDurationMs: 600,
            PredictedCaptureRms: 0.08,
            PredictedPostAecRms: 0.02,
            PredictedResidualRatio: 0.25,
            PureEchoSmoothedProbabilityUpper: 0.22f);

        // A. Learned echo vetoes a moderate-confidence DTD false positive inside the learned envelope.
        var learnedEchoFalsePositive = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: true,
            Probability: 0.60f,
            SmoothedProbability: 0.58f,
            CaptureRms: 0.10,
            RenderRms: 0.12,
            RenderCorrelation: 0.75,
            AlignmentConfidence: 0.90,
            HasPostAecEvidence: true,
            PostAecRms: 0.028,
            PostAecResidualRatio: 0.30,
            PostAecRenderCorrelation: 0.50);
        RenderAwareDtdEvidenceDecision vetoed = policy.Evaluate(in learnedEchoFalsePositive, in reliable);
        Assert.False(vetoed.Accepted);
        Assert.True(vetoed.EchoLike);
        Assert.False(vetoed.PreservedNearEnd);
        Assert.Equal("render-aware-dtd-causal-echo-veto", vetoed.Reason);

        // B. TrustedEchoResidualCeiling (0.65) caps residualUpper even when 1.5 * PredictedResidualRatio exceeds 0.65.
        RuntimeEchoProfileSnapshot highResidualProfile = reliable with
        {
            PredictedPostAecRms = 0.06,
            PredictedResidualRatio = 0.60,
        };
        RenderAwareDtdFrameEvidence aboveCeilingSpeech = learnedEchoFalsePositive with
        {
            PostAecRms = 0.072,
            PostAecResidualRatio = 0.72,
        };
        RenderAwareDtdEvidenceDecision aboveCeiling = policy.Evaluate(in aboveCeilingSpeech, in highResidualProfile);
        Assert.True(aboveCeiling.Accepted);
        Assert.False(aboveCeiling.EchoLike);

        // C. Guarded echo learning with PredictedResidualRatio > 0.65 still cannot veto frames above 0.65.
        RuntimeEchoProfileSnapshot pathGuardPollutedProfile = highResidualProfile with
        {
            PredictedPostAecRms = 0.08,
            PredictedResidualRatio = 0.85,
        };
        RenderAwareDtdFrameEvidence guardedAboveCeiling = aboveCeilingSpeech with
        {
            PostAecRms = 0.070,
            PostAecResidualRatio = 0.70,
        };
        RenderAwareDtdEvidenceDecision guardedResult = policy.Evaluate(in guardedAboveCeiling, in pathGuardPollutedProfile);
        Assert.True(guardedResult.Accepted);
        Assert.False(guardedResult.EchoLike);

        // D. Strong DTD confidence exceeding learnedSmoothedUpper (0.67) is not vetoed by learnedEcho.
        RenderAwareDtdFrameEvidence strongConfidence = learnedEchoFalsePositive with
        {
            Probability = 0.88f,
            SmoothedProbability = 0.85f,
        };
        RenderAwareDtdEvidenceDecision strongResult = policy.Evaluate(in strongConfidence, in reliable);
        Assert.True(strongResult.Accepted);
        Assert.False(strongResult.EchoLike);

        // E. Unreliable profile (Reliability < 0.75) does not activate learnedEcho.
        RuntimeEchoProfileSnapshot unreliableProfile = reliable with
        {
            Reliability = 0.50,
        };
        RenderAwareDtdEvidenceDecision unreliableResult = policy.Evaluate(in learnedEchoFalsePositive, in unreliableProfile);
        Assert.True(unreliableResult.Accepted);
        Assert.False(unreliableResult.EchoLike);
    }
```

---

## 5. 标准 A/B 评测执行步骤（含完整命令）

> **原则**：建议在**同一台机器、同一时间、同一工作区**上，基于当前重构后代码先跑 **Baseline A**，再合入修复跑 **Candidate B1**。这可以彻底消除 OS / .NET SDK / GPU 驱动 / 历史重构差异带来的干扰，确保 A/B 差异 100% 归因于 `learnedEcho` 修复。

先在 PowerShell 中定义路径变量（按本机实际目录调整）：

```powershell
$DatasetRoot = "E:\ML\Audio\benchmark\VoiceBox-Assistant-Evaluation-v2"
$OutRoot     = "artifacts\ab-learned-echo-202612"
$BenchProj   = "src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark"

# 若同时跑 Phase 2 E2E，补充以下两个模型路径：
$AsrModel    = "D:\ML\Audio\voicebox_models\v1\asr\qwen3\qwen3-asr-1.7B-onnx-fp16"
$TtsModel    = "D:\ML\Audio\voicebox_models\v1\tts\voxcpm\voxcpm-0.5b-onnx-int8"
```

### Step 0：验证基线干净与评测器自检

```powershell
# 确认 RenderAwareDtdEvidencePolicy.cs 当前无本地改动（精确 Baseline A）
git diff -- src/Assistant/VoiceBox.Assistant/Modules/BargeIn/RenderAware/Policies/RenderAwareDtdEvidencePolicy.cs

dotnet build src/VoiceBox.All.slnx -c Release
dotnet test src/Assistant/Test/VoiceBox.Assistant.Tests -c Release --no-build
dotnet run -c Release --no-build --project $BenchProj -- --self-test
```

### Step 1：冻结 Baseline A（修复前）

**1A. Phase 1 声学全量集（`prepared-phase1`，1,349 cases，callback 256，必跑）**：

```powershell
dotnet run -c Release --no-build --project $BenchProj -- `
  --dataset $DatasetRoot `
  --suite prepared-phase1 `
  --callback-samples 256 `
  --output "$OutRoot\baseline-a\acoustic.json"
```

*(可选：若需额外检查多回调粒度或原始 AEC-Challenge 集，可分别补跑 `--callback-samples 160,256,320` 或 `--dataset F:\Temp\AEC-Challenge --suite standard` / `device-sample`)*。

**1B. Phase 2 中文端到端（可选但强烈推荐；`release-e2e` 82 cases / `nightly-e2e` 164 cases）**：

```powershell
dotnet run -c Release --no-build --project $BenchProj -- `
  --mode e2e `
  --dataset $DatasetRoot `
  --suite nightly-e2e `
  --asr-model $AsrModel `
  --tts-model $TtsModel `
  --provider cuda `
  --output "$OutRoot\baseline-a\e2e.json"
```

### Step 2：合入 Candidate B1 修复与单元测试

1. 按第 3.1 节修改 `src/Assistant/VoiceBox.Assistant/Modules/BargeIn/RenderAware/Policies/RenderAwareDtdEvidencePolicy.cs`。
2. 按第 4 节修改 `src/Assistant/Test/VoiceBox.Assistant.Tests/RenderAwareAcousticGoldenTests.cs`。
3. 重新编译并验证全套单测与评测器自检：

```powershell
dotnet build src/VoiceBox.All.slnx -c Release
dotnet test src/Assistant/Test/VoiceBox.Assistant.Tests -c Release --no-build
dotnet run -c Release --no-build --project $BenchProj -- --self-test
```

确认输出：0 错误、`VoiceBox.Assistant` 0 警告、单元测试全绿、`[PASS] Deterministic evaluator self-checks passed.`。

### Step 3：运行 Candidate B1（修复后）

使用与 Step 1 **完全相同**的参数运行：

```powershell
# Phase 1 声学全量集
dotnet run -c Release --no-build --project $BenchProj -- `
  --dataset $DatasetRoot `
  --suite prepared-phase1 `
  --callback-samples 256 `
  --output "$OutRoot\candidate-b1\acoustic.json"

# Phase 2 E2E（如 Step 1B 已跑）
dotnet run -c Release --no-build --project $BenchProj -- `
  --mode e2e `
  --dataset $DatasetRoot `
  --suite nightly-e2e `
  --asr-model $AsrModel `
  --tts-model $TtsModel `
  --provider cuda `
  --output "$OutRoot\candidate-b1\e2e.json"
```

### Step 4：执行 A/B 对比与逐 Case 诊断

#### 路径 4A：Phase 1 声学快速深度 A/B 对比脚本（零外部依赖，立即可用）

> [ComparisonProgram.cs](../../src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark/ComparisonProgram.cs) 已修复仅比较声学报告时仍要求 E2E 输入的问题。具备两份 evidence 目录时，可在路径 4B 的命令中添加 `--acoustic-only` 并移除两个 E2E 报告参数。下方脚本适用于只有 `acoustic.json` 或需要核查逐样本回声帧数的情况。

```powershell
$base = Get-Content "$OutRoot\baseline-a\acoustic.json"   -Raw | ConvertFrom-Json
$cand = Get-Content "$OutRoot\candidate-b1\acoustic.json" -Raw | ConvertFrom-Json

Write-Host "=== 1. Overall Acoustic A/B ===" -ForegroundColor Cyan
$metrics = @(
    @{ Name = "TP";            A = $base.overall.truePositive;            B = $cand.overall.truePositive },
    @{ Name = "FN";            A = $base.overall.falseNegative;           B = $cand.overall.falseNegative },
    @{ Name = "FP";            A = $base.overall.falsePositive;           B = $cand.overall.falsePositive },
    @{ Name = "TN";            A = $base.overall.trueNegative;            B = $cand.overall.trueNegative },
    @{ Name = "EarlyFP";       A = $base.overall.earlyFalseTrigger;       B = $cand.overall.earlyFalseTrigger },
    @{ Name = "Errors";        A = $base.overall.errorCount;              B = $cand.overall.errorCount },
    @{ Name = "Recall";        A = $base.overall.recall;                  B = $cand.overall.recall },
    @{ Name = "RecallLow95";   A = $base.overall.recallLower95;           B = $cand.overall.recallLower95 },
    @{ Name = "Precision";     A = $base.overall.precision;               B = $cand.overall.precision },
    @{ Name = "Specificity";   A = $base.overall.specificity;             B = $cand.overall.specificity },
    @{ Name = "FP/h";          A = $base.overall.falseTriggersPerHour;    B = $cand.overall.falseTriggersPerHour },
    @{ Name = "FP/h Up95";     A = $base.overall.falseTriggersPerHourUpper95; B = $cand.overall.falseTriggersPerHourUpper95 },
    @{ Name = "Lat P50 (ms)";  A = $base.overall.latencyP50Ms;            B = $cand.overall.latencyP50Ms },
    @{ Name = "Lat P95 (ms)";  A = $base.overall.latencyP95Ms;            B = $cand.overall.latencyP95Ms },
    @{ Name = "Lat Censored";  A = $base.overall.latencyCensored;         B = $cand.overall.latencyCensored }
)
$metrics | ForEach-Object {
    $delta = if ($null -ne $_.A -and $null -ne $_.B) { [math]::Round([double]$_.B - [double]$_.A, 4) } else { "n/a" }
    [pscustomobject]@{ Metric = $_.Name; BaselineA = $_.A; CandidateB = $_.B; Delta = $delta }
} | Format-Table -AutoSize

Write-Host "=== 2. Slice Diff (Changed Recall / FP/h / P95) ===" -ForegroundColor Cyan
$baseSlices = @{}; $base.slices | ForEach-Object { $baseSlices[$_.name] = $_ }
$cand.slices | ForEach-Object {
    $a = $baseSlices[$_.name]
    if ($null -eq $a) { return }
    if ($a.truePositive -ne $_.truePositive -or $a.falsePositive -ne $_.falsePositive -or $a.latencyP95Ms -ne $_.latencyP95Ms) {
        [pscustomobject]@{
            Slice    = $_.name
            TP_A     = $a.truePositive;      TP_B   = $_.truePositive
            FN_A     = $a.falseNegative;     FN_B   = $_.falseNegative
            FP_A     = $a.falsePositive;     FP_B   = $_.falsePositive
            Rec_A    = if ($null -ne $a.recall) { [math]::Round($a.recall, 4) } else { $null }
            Rec_B    = if ($null -ne $_.recall) { [math]::Round($_.recall, 4) } else { $null }
            FPh_A    = if ($null -ne $a.falseTriggersPerHour) { [math]::Round($a.falseTriggersPerHour, 3) } else { $null }
            FPh_B    = if ($null -ne $_.falseTriggersPerHour) { [math]::Round($_.falseTriggersPerHour, 3) } else { $null }
            P95_A    = $a.latencyP95Ms;      P95_B  = $_.latencyP95Ms
        }
    }
} | Format-Table -AutoSize

Write-Host "=== 3. Per-Case Outcome Flips & EchoLike Frame Surge ===" -ForegroundColor Cyan
$baseCases = @{}; $base.cases | ForEach-Object { $baseCases["$($_.id)|$($_.callbackSamples)"] = $_ }
$flips = foreach ($b in $cand.cases) {
    $a = $baseCases["$($b.id)|$($b.callbackSamples)"]
    if ($null -eq $a) { continue }
    $flip = ""
    if ($a.falsePositive -and -not $b.falsePositive)      { $flip = "FP->TN (IMPROVED)" }
    elseif (-not $a.falsePositive -and $b.falsePositive)  { $flip = "TN->FP (REGRESSED)" }
    elseif ($a.truePositive -and $b.falseNegative)        { $flip = "TP->FN (REGRESSED)" }
    elseif ($a.falseNegative -and $b.truePositive)        { $flip = "FN->TP (IMPROVED)" }
    elseif ($a.earlyFalseTrigger -ne $b.earlyFalseTrigger){ $flip = "EarlyFP $($a.earlyFalseTrigger)->$($b.earlyFalseTrigger)" }
    if ($flip -ne "") {
        [pscustomobject]@{
            Flip       = $flip
            Id         = $b.id
            Scenario   = $b.scenario
            SerDb      = $b.signalToEchoRatioDb
            PeakSmProb = [math]::Round($b.peakSmoothedNearEndProbability, 3)
            EchoFr_A   = $a.decisionEchoLikeFrameCount
            EchoFr_B   = $b.decisionEchoLikeFrameCount
            Reason_A   = $a.decisionReason
            Reason_B   = $b.decisionReason
        }
    }
}
$flips | Sort-Object Flip, Scenario, Id | Format-Table -AutoSize

Write-Host "=== 4. Top Latency Regressions on Still-TP Cases (Delta > +100 ms) ===" -ForegroundColor Cyan
$latReg = foreach ($b in $cand.cases) {
    $a = $baseCases["$($b.id)|$($b.callbackSamples)"]
    if ($null -eq $a -or $null -eq $a.eligibleLatencyMs -or $null -eq $b.eligibleLatencyMs) { continue }
    $d = [math]::Round($b.eligibleLatencyMs - $a.eligibleLatencyMs, 1)
    if ($d -gt 100) {
        [pscustomobject]@{
            Id       = $b.id
            Scenario = $b.scenario
            SerDb    = $b.signalToEchoRatioDb
            Lat_A    = [math]::Round($a.eligibleLatencyMs, 1)
            Lat_B    = [math]::Round($b.eligibleLatencyMs, 1)
            DeltaMs  = $d
            EchoFr_A = $a.decisionEchoLikeFrameCount
            EchoFr_B = $b.decisionEchoLikeFrameCount
        }
    }
}
$latReg | Sort-Object DeltaMs -Descending | Select-Object -First 25 | Format-Table -AutoSize
```

#### 路径 4B：完整 Phase 1 + Phase 2 官方 `--mode compare`（发布级归档）

若在配备完整 evidence 目录（与 [2026-10-12 基线](./render-aware-dtd-baseline-20261012.md) 相同结构：`dataset-manifest.sha256.txt`、`commands.txt`、`execution-backends.txt`、`model-files.sha256.csv`、`dotnet-info.txt`、`os.txt`、`cpu.txt`、`nvidia-smi-q.txt`）的环境中完成了 Phase 1 + Phase 2 全套评测，运行官方严格对比器：

```powershell
dotnet run -c Release --no-build --project $BenchProj -- `
  --mode compare `
  --baseline-acoustic "$OutRoot\baseline-a\acoustic.json" `
  --candidate-acoustic "$OutRoot\candidate-b1\acoustic.json" `
  --baseline-e2e "$OutRoot\baseline-a\e2e.json" `
  --candidate-e2e "$OutRoot\candidate-b1\e2e.json" `
  --baseline-evidence "$OutRoot\baseline-a" `
  --candidate-evidence "$OutRoot\candidate-b1" `
  --output "$OutRoot\candidate-b1\comparison.json" `
  --csv "$OutRoot\candidate-b1\comparison.csv" `
  --enforce-comparison
```

---

## 6. 验收门禁与 Go / No-Go 决策标准

### 6.1 必过验收项

| 类别 | 检查项 | 通过条件 |
|---|---|---|
| 构建与单测 | `VoiceBox.All.slnx`（Release） | 0 错误，`VoiceBox.Assistant` 0 警告 |
| 构建与单测 | `VoiceBox.Assistant.Tests` | 全量通过（含更新后的场景 #4 与新增 5 条 `learnedEcho` 边界断言） |
| 评测器自检 | `AecChallenge.Benchmark --self-test` | 退出码 0 |
| 执行完整性 | `overall.errorCount` | `0`（Baseline A 与 Candidate B 均无错误） |
| 误触发收益 | Phase 1 `FP` / `FP/h` / `FP/h Upper95` | 明确下降，且 **0 条新增 `TN -> FP`**、**0 条新增 `EarlyFalseTrigger`** |
| 双讲安全性 | Phase 1 `Overall Recall` 及 `noisy` / `double-talk-with-movement` / 低 SER 切片 | 无系统性退化（理想为 ΔRecall ≥ 0；若出现极个别 `TP -> FN`，必须逐 case 核查是否为真双讲误杀，决定是否进入 Candidate B2 消融） |
| 响应延迟 | Phase 1 `Latency P50` / `Latency P95` / `LatencyCensored` | P50/P95 无显著劣化，删失样本数不增加 |
| 端到端一致性 | Phase 2 E2E（若执行） | `echoOnlyHeard` / `echoOnlyAccepted` 下降；`heardRecall`、`playbackStopRecall`、`audibleStopLatencyP95Ms` 不退化 |

### 6.2 2026-12-12 实测结果

基于 `9b41d3e` 的 Release 构建，在修改策略前保留了基线二进制。三组分别执行 `prepared-phase1`（回调 256 样本，461 正、888 负）和 `nightly-e2e`（164 条，87 个正样本簇、54 个负样本簇），均无执行错误。数据集清单、模型哈希、运行环境及执行后端一致。DTD 使用 CPU，Qwen3 ASR 和 FireRed VAD 使用 CUDA，VoxCPM 使用 CPU。

| 指标 | 修复前 A | 仅改残余率 B1 | 最终版 |
|---|---:|---:|---:|
| 声学 TP / FN / FP / TN | 432 / 29 / 29 / 859 | 432 / 29 / 29 / 859 | 432 / 29 / 29 / 859 |
| 声学召回率（95% CI） | 93.71%（91.11%–95.86%） | 93.71%（91.11%–95.86%） | 93.71%（91.11%–95.86%） |
| 精确率 / 特异度 | 93.71% / 96.73% | 93.71% / 96.73% | 93.71% / 96.73% |
| 远端单讲 FP/h（单侧 95% 上界） | 6.908（9.419） | 6.908（9.419） | 6.908（9.419） |
| 合法起点延迟 P50 / P95，ms（删失数） | 398 / 2,192（1） | 396 / 2,533（1） | 396 / 2,192（1） |
| 低 SER（−10 至 −6 dB）召回率 / P95 | 95.83% / 1,933.8 ms | 95.83% / 2,544.4 ms | 95.83% / 1,933.8 ms |
| 噪声集 / 全部移动双讲召回率 | 53/60 · 165/183 | 53/60 · 165/183 | 53/60 · 165/183 |
| E2E 听到 / 停播召回率 | 85.06% / 85.06% | 83.91% / 83.91% | 85.06% / 85.06% |
| E2E 纯回声听到 / 接受 | 6 / 6 | 6 / 6 | 6 / 6 |
| E2E 听到延迟 P50 / P95，ms | 400 / 1,475 | 380 / 1,472 | 390 / 1,468 |
| E2E 可听停播延迟 P95，ms | 2,211.4 | 2,213.6 | 2,211.4 |
| E2E 综合字错率 | 48.12% | 49.20% | 48.33% |

**结论**　残余率边界和保护期概率学习已修复。最终版与 A 的声学分类逐条一致，E2E 也没有新增漏检、误触发或提前触发。两阶段误触发次数均未下降，未达到第 6.1 节的收益目标。严格对比结果为 **`Regressed`**，本次结果不支持发布验收。

- 声学判定窗口内的回声帧总数从 5,100 增至 5,963。29 条误触发中有 21 条在报告快照时的声学画像可靠度低于 0.75。样本 `noisy-T143ygIO5km1idcQIJkqfQ_farend_singletalk` 的触发时间从 3,712 ms 提前至 3,680 ms，负样本计时缩短 32 ms，FP/h 从 6.908112 微升至 6.908127。误触发率和上界在四个统计范围内共计 8 项退化。
- 最终版消除了 B1 新增的短指令漏检，“雪落”的判定延迟恢复到 952 ms。相比 A，带有效起点标注的声学样本中有 9 条判定提前，1 条延后 16 ms。
- E2E 严格对比另有 19 项字错率和 6 项可听停播或尾音延迟指标退化。使用 A 的相同二进制再跑一次，12 条识别文本变化，综合字错率由 48.12% 变为 48.18%，各条听到与停播时间保持一致。仅凭这组对比无法确定字错率差异的成因。
- Release 全解决方案构建 0 错误，`VoiceBox.Assistant` 0 警告，`WeTextProcessing.Tests` 有 10 条既有 NU1903 警告。Assistant 测试 88/88 通过，评测器自检通过。已验证仅声学、仅 E2E 及联合对比模式。

本机报告保存在 Git 忽略的 `artifacts/ab-learned-echo-20261212/` 目录。可查看 [B1 对比](../../artifacts/ab-learned-echo-20261212/candidate-b1/comparison.json)、[最终版对比](../../artifacts/ab-learned-echo-20261212/candidate-b2/comparison.json)、[逐条声学差异](../../artifacts/ab-learned-echo-20261212/candidate-b2/decision-diff.csv) 和 [基线重跑](../../artifacts/ab-learned-echo-20261212/baseline-a/e2e-repeat.json)。
