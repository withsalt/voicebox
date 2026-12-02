# VoiceBox.Assistant 架构重构设计文档（v3.1 定稿）

> **文档状态**：定稿（Approved Final Design） — 全部 ADR 已由项目负责人最终拍板，尚未修改任何代码
> **v3.1 定稿依据**：在完整吸收红队评审报告（`docs/voicebox-assistant-redesign-review.md`）全部已核实 P0 / O / U / C 问题的基础上，正式锁定最终 4 项 ADR：
> - **ADR-01（方案 1A）**：单专用线程 `TurnCoordinator` + 唯一权威不可变 `TurnState` + 极简纯函数 `TurnReducer.Reduce(TurnState, ControlMessage) -> TurnDecision` + 轻量 `TurnAction` 值类型，彻底淘汰 12 处分裂 Owner、19 个 Effect 文件、`TurnCommitter`、`EffectRunner` 与四阶段 Saga；
> - **ADR-02（方案 2C）**：离线声纹注册独立为 `VoiceBox.Assistant.SpeakerEnrollment`，单向引用 `VoiceBox.Assistant`，**禁用 `InternalsVisibleTo`**，将在线/离线共享的 Profile 存储、Identity Tap 描述与纯质量/向量工具升为稳定 `public` 契约，在线认证内部实现全部保持 `internal`；
> - **ADR-03（方案 3A）**：删除伪 `"Ready"` `Modules` 字典、`CapabilityGraphHash` SHA-256 与 `BuildWithCompositionInfo()`，将 `VoiceAssistantDiagnostics` 瘦身为只读 `VoiceAssistantRuntimeInfo`（真实 `LifecycleState` + `TurnState` + `WakeMode`）并同期改造 `Hosting`；同时作为开发期主动功能删除（Breaking Removal）移除 Cohort/AS-Norm 与 `PrefixHighConfidence`；
> - **ADR-04**：严格保持 `VoiceAssistant.CreateBuilder()...Build()` 与全部 **10 个公开事件** 100% 兼容，明确列出 Breaking 变更清单，开发期不保留灰度、双跑、兼容开关或 Obsolete 转发壳；
> - **测试基线**：原 `VoiceBox.Assistant.Tests` 及 3 个 Conversation 测试项目已在 `commit a6150d1` 有意删除，Phase 0 先清理 `VoiceBox.Assistant.slnx` 4 个失效引用恢复可构建，Phase 1 起重建精简行为单测项目。
>
> **经仓库核实的现状基线**：`src/Assistant/VoiceBox.Assistant` 现含 **463 个 `.cs` 文件 / 39,970 物理行 / 55 个接口（40 个单实现） / 45 个含锁文件（346 处 `lock` 语句 + 6 个 `SemaphoreSlim`）**。

---

## 0. 红队评审问题吸收与已锁定 ADR 总览

### 0.1 已全部核实并采纳的评审修正（P0 / O / U / C）

| 评审编号 | 核实结论与 v3.0 落实位置 |
|---|---|
| **P0-1 测试基线失效** | 彻底删除旧 §9.1 对 16 份已删契约测试的承诺；Phase 0 先清理 `VoiceBox.Assistant.slnx:42-45` 的 4 个死引用恢复 `dotnet build`；后续新建精简行为单测项目（§9.1）。 |
| **P0-2 状态模型不全** | 补齐 **全部 26 种 `AssistantSignalKind` → 新 `ControlMessageKind` 全量映射表**（§4.3）、补齐 **5 个 Handler（1,663 行）行为去向表**（§4.4）、补全 `ActiveTurn` / `TurnState` 全部必要字段（§4.2）。 |
| **P0-3 `Heard`/`Rejected` 与 7 项诊断字段** | 核实生产源码事实并明确契约：7 项声学诊断字段由 `BargeInAuthorized` 带入 `ActiveTurn` 同时供给 `Heard` 与 `Accepted`（不再依赖全局双锁 `BargeInDecisionJournal`）；显式保留 `BargeInRejected` 路径以兑现 EO-12..15（§4.3、§5.2）。 |
| **P0-4 纯同步 Dispatch vs 句末排空** | 核实 `RecognitionModule.DrainAudioAsync()` 实际同步返回 `CompletedTask`；显式引入 `PendingSpeechEnd` / `DrainBarrier` 状态，NearEnd 句末保留 `BargeInSpeechEnded → 异步排空 → BargeInSpeechDrainCompleted` 两步协议，控制线程 `Dispatch` 保持纯同步无 `.GetAwaiter().GetResult()`（§4.2、§4.3）。 |
| **P0-5 音频线程无锁读模型** | 废除单一 `volatile int _publishedState`，改为不可变 `TurnView` 快照由控制线程原子 `Volatile.Write` 发布；保留 `HasPendingListeningProjection` 消除起音 `Idle` 空窗（§4.2.4）。 |
| **O-1 发布器预算与构造环** | 修正 `EventPublisher` 真实预算为 **~350–450 行**；完整保留发布线程故障自报 `Faulted` + 通过独立 `TerminalFaultLatch` 锁存控制面（彻底避免 `EventPublisher ↔ ControlMailbox` 构造环）、EO-20、R7（§5.1）。 |
| **O-2 生命周期预算与并发竞态** | 修正为 **3 个清晰职责文件（~650–850 行）**：`AssistantLifecycle` + `TaskSupervisor` + `FaultConverger`，补齐 7 态生命周期状态表，完整保留 Stop-during-Start / Stop 幂等 / 逆序回滚 / Dispose 序（§4.5）。 |
| **O-3 采集管线真实评估** | 明确记录 4 个管线类真实规模为 **552 行**（61+16+177+298），合并为唯一 `AudioCapturePipeline` 的核心收益是全生命周期单一线性视图（~320–380 行，去重后约 10–11 个依赖，非 24 个）；双扫修复靠传入预计算 `in BargeInDecision` 与单次解析 `RenderDelayHint`，单帧锁降幅来自 `NearEndState` 粗粒度步进而非管线合并（§6.1）。 |
| **O-5 资源生命周期分离** | 明确 `ActiveTurn` 只承载不可变识别交接快照；每个 Response 操作的 CTS 创建/取消/释放由 `ResponseCoordinator` 独立管理，解决“回合已退回 Idle 但异步回复仍在收尾”的生命周期问题（§4.2、§6.4）。 |
| **O-6 Recognition 队列优先级** | 仅删外层 2 个冗余队列（`FeederPending` / `Capture._pendingAudio`），`RecognitionSession` 内部保留 **bootstrap 严先于 live 的双段/Deque 队列**（共享 256 有界容量），绝不用无优先级 FIFO（§6.4）。 |
| **C-1 ~ C-7 全部并发与工程细节** | 修复 `_lastQuery` 跨线程写（§6.3）、全量 **45 文件 / 346 锁 + 6 信号量** 锁清单与独立 Provider Gate 分类（§8）、`SpeechAudioReady` 0→1 合并 + 原子取号入队（§4.2.1）、有界 pending-background FIFO（§4.3）、Phase 0 独立修 7 个已核实 Bug + 每阶段独立可构建（§11）、补全全部 9 个 Benchmark Probe API 与覆盖后 `SpeakerPurposeSet` 校验（§9.2）。 |
| **U-1 ~ U-6 勘误与总账一致** | 更正 `BargeInDetector` / `IRenderReferenceSource` / Enrollment ~20 行死耦合 / Cohort & Prefix 属“功能删除”而非“死码” / `Hosting` 生产调用 `BuildWithCompositionInfo` 等事实；补齐 **55 接口逐项处置表**（§7.3）与 **463 文件总账 100% 严丝合缝的处置汇总**（§10）；不再用估算 LOC 当验收指标。 |

### 0.2 最终锁定的 4 项 ADR

| ADR | 最终拍板结论 | 关键设计护栏 |
|---|---|---|
| **ADR-01：控制面 Actor + 极简纯 Reducer（方案 1A）** | 单专用线程 `TurnCoordinator` + 唯一权威不可变 `TurnState` + 极简纯函数 `TurnReducer.Reduce(TurnState, ControlMessage) -> TurnDecision`（返回轻量值类型 `TurnAction` 列表并在 `TurnCoordinator` 内单 `switch` 执行）。 | **绝不退化回旧版**：① 一切回合状态只在 `TurnState`，零外部复制 Owner；② `Reduce` 纯计算零副作用，`TurnCoordinator` 严格按“算 `next` → 原子发布 `TurnView` → 线性执行 `actions`”顺序走，永不中途同步重入；③ 彻底删光 19 个 Effect 文件、`EffectRunner`、`TurnCommitter`、`AssistantControlLoopTurnWriter` 与四阶段 Saga。 |
| **ADR-02：独立 `SpeakerEnrollment` + 公开共享存储契约（方案 2C）** | 新建 `src/Assistant/VoiceBox.Assistant.SpeakerEnrollment` 单向引用 `VoiceBox.Assistant`，**不配置 `InternalsVisibleTo`**；将在线/离线真正共享的少量 Profile 存储、Identity Tap 描述与纯质量/向量工具升为稳定 `public` 契约。 | 在线声纹运行时内部实现（`SpeakerVerifier`、`SpeakerAudioTimelineBuffer`、`SpeakerInferenceScheduler`、`SpeakerEvidenceCache`、`SpeakerEvidenceReader`、`SpeakerScoringBackend`、`SpeakerDecisionPolicy`、`VadSpeakerGate` 等）100% 保持 `internal`，内部重构绝不破坏 `SpeakerEnrollment` 编译。 |
| **ADR-03：精简 Hosting 运行时信息 + 主动功能删除（方案 3A）** | ① 删除伪 `"Ready"` `Modules` 字典、`CapabilityGraphHash` SHA-256 与 `BuildWithCompositionInfo()`，将 `VoiceAssistantDiagnostics` 瘦身为只读 `VoiceAssistantRuntimeInfo`（真实 `LifecycleState` + `TurnState` + `WakeMode`）并与 `Hosting` 同步改造；② 作为开发期 Breaking Feature Removal 移除 Cohort/AS-Norm（6 配置属性 + 存储/评分分支）与 `PrefixHighConfidence`（2 配置属性 + 2 模型/评估分支）。 | 删除与 `Hosting` 改造在同一 Phase 完成，保证每个阶段独立可构建。 |
| **ADR-04：清晰兼容边界与 Breaking 清单** | 严格保持 `VoiceAssistant.CreateBuilder()...Build()` 主构造链与全部 **10 个公开事件** 100% 兼容；开发期不做灰度/双跑/Obsolete 壳，全部 Breaking 变更在 §7.2 显式列出并同期更新 `Hosting` / `VoiceAssistantDemo` / `AecChallenge.Benchmark`。 | 业务主接入点零破坏，内部和外围彻底清爽。 |

---

## 1. 架构目标与设计尺度

### 1.1 五条不可退让的架构红线

1. **程序集边界**：`VoiceBox.Assistant` 只依赖 `VoiceBox.Assistant.Conversation.Abstractions`（纯 BCL），严禁引入 `VoiceBox.Assistant.Conversation`、`Conversation.Mcp`、`IStreamLLMService`、`VoiceBox.APM.WebRtc` 或 `IAudioServiceManager`；`IServiceProvider` 只允许出现在 `Hosting/`。
2. **实时线程安全**：音频回调路径零堆分配、不阻塞、不做 I/O、不调用用户委托、不在状态锁内调用外部 Provider；Critical 控制邮箱溢出必须确定性触发终态故障，绝不静默丢弃。
3. **构建期快速失败（Fail-Closed）**：缺失必需角色、重复注册、格式不匹配或能力不兼容（如 Split Audio + BargeIn、开启 `Speaker.Confirmation.Enable` 却缺 `ISpeakerService` 或缺 Identity Tap）必须在 `Build()` 阶段抛出 `AssistantCompositionException`（保留全部 `VBX-COMP-*` 错误码），不静默降级、不提前启动设备。
4. **声纹安全隔离**：在线认证与离线注册严格共享 post-AEC/APM、pre-independent-DNR 的 Identity Tap 与前端指纹；确认开启时未经当前候选窗口 Match 绝不降音、不停播、不产生打断副作用。
5. **公开事件全序（EO-01..EO-21）**：所有对外公开事件由单一发布线程严格有序投递，保留 R7 首可见增量栅栏、EO-20 预览先于定稿、EO-21 接受后开预览，并修复现网 EO-13 顺序颠倒与后台响应文本抢跑。

### 1.2 “克制减法”准则

- **完整保留七大顶层边界与 `Modules/` 8 个独立业务模块**：`Api/`、`Composition/`、`Hosting/`、`Runtime/`、`Modules/`（`AudioFrontend` / `TurnBoundary` / `Recognition` / `Response` / `Playback` / `Wakeup` / `Speaker` / `BargeIn`）、`Realtime/`、`Diagnostics/`。
- **不以估算 LOC 为验收目标**：预算仅作防膨胀参考，所有验收严格以“编译通过 + 新建行为单测全绿 + `AecChallenge.Benchmark` 评测无回归”为准。
- **开发期一次性切换**：重构完成后不保留新旧双轨、兼容开关、灰度标志或 Obsolete 转发壳。

---

## 2. 项目与程序集拓扑（ADR-02 方案 2C，零 IVT）

```mermaid
flowchart LR
    Core["VoiceBox.Core"]
    AudioCommon["VoiceBox.Audio.Common"]
    Dtd["VoiceBox.DTD.RenderAware"]
    ConvAbs["VoiceBox.Assistant.Conversation.Abstractions"]

    Assistant["VoiceBox.Assistant (在线运行时 + 稳定 public Profile/Tap 契约)"]
    Enrollment["VoiceBox.Assistant.SpeakerEnrollment (新建: 离线声纹注册, 零IVT)"]
    Conv["VoiceBox.Assistant.Conversation"]
    Mcp["VoiceBox.Assistant.Conversation.Mcp"]
    Demo["VoiceAssistantDemo"]
    NewTests["VoiceBox.Assistant.Tests (重建精简行为测试)"]
    Bench["VoiceBox.Assistant.AecChallenge.Benchmark"]

    Assistant --> ConvAbs
    Assistant --> AudioCommon
    Assistant --> Core
    Assistant --> Dtd

    Enrollment --> Assistant
    Enrollment --> Core

    Conv --> ConvAbs
    Conv --> Core
    Mcp --> ConvAbs

    Demo --> Assistant
    Demo --> Enrollment
    Demo --> Conv

    NewTests --> Assistant
    NewTests --> Enrollment
    NewTests --> Conv
    Bench --> Assistant
```

### `VoiceBox.Assistant` 向 `SpeakerEnrollment` 暴露的稳定 `public` 共享契约清单（经源码核实）

严格最小化、语义稳定、零在线运行时内部泄露（不引入 `InternalsVisibleTo`）：
1. **Identity Tap 契约（3 个）**：`SpeakerCaptureDescriptor`、`SpeakerCaptureFrame`、`SpeakerCaptureFrameFactory`（保证离线注册与在线认证 100% 同源的抽头与前端指纹）。
2. **Profile 持久化与模型（7 个）**：`SpeakerProfileStore`、`OwnerSpeakerProfile`、`OwnerSpeakerProfileVariant`、`OwnerSpeakerProfileQuality`、`SpeakerProfileProvider`、`SpeakerPrototypeBank`、`SpeakerPrototype`、`SpeakerPurposeBank`（以及 `VoiceAssistantSpeakerOptions.ResolveProfilePath()` 升级为 `public`）。
3. **纯质量与向量数学工具（3 个）**：`SpeakerWindowQuality`、`SpeakerWindowQualityEvaluator`、`SpeakerEmbeddingMath`。

*(注：原 `SpeakerProfileBuilder`、`SpeakerBankBuildResult`、`SpeakerEnrollmentSegment*` 及仅被注册调用的确认打分逻辑全部迁入 `VoiceBox.Assistant.SpeakerEnrollment`，不暴露 `SpeakerProfileMatcher`、`SpeakerWindowScore` 或任何在线调度/缓存/策略类型。)*

---

## 3. 总体架构与物理目录结构

### 3.1 运行时架构图

```mermaid
flowchart TB
    Host["Host / Demo / DI (Hosting)"]
    Builder["Composition: VoiceAssistantBuilder + OptionsValidator"]
    Facade["VoiceAssistant (唯一公开门面)"]

    subgraph Runtime["Runtime (精简运行时底座)"]
        Lifecycle["Lifecycle: AssistantLifecycle + TaskSupervisor + FaultConverger"]
        Mailbox["Control: ControlMailbox (Critical 0-alloc + Async)"]
        Coordinator["Control: TurnCoordinator + TurnReducer + TurnView"]
        Publisher["Publishing: EventPublisher (单发布线程 + TerminalFaultLatch)"]
        Pipeline["Pipelines: AudioCapturePipeline (全生命周期唯一采集入口)"]
    end

    subgraph Modules["Modules (8 个独立业务能力模块)"]
        Audio["AudioFrontend (Duplex / Split)"]
        Boundary["TurnBoundary (SpeechBoundaryIngress + SpeechCandidateOwner)"]
        Recognition["Recognition (Pipeline + Session + StreamAsrAdapter)"]
        Response["Response (Coordinator + ConversationResponseAdapter + BackgroundBridge)"]
        Playback["Playback (SpeechPlaybackCoordinator + TtsPlaybackPump)"]
        Wakeup["Wakeup (可选: WakeupGate + WakeupDetectorAdapter)"]
        Speaker["Speaker (可选: Verifier + VadSpeakerGate + Timeline/Inference/Scoring)"]
        BargeIn["BargeIn (可选: NearEnd + RenderAware DTD + EchoGuard)"]
    end

    Host --> Builder --> Facade
    Facade --> Lifecycle
    Facade --> Publisher
    Facade --> Playback

    Audio --> Pipeline
    Pipeline -->|"Duplex: Identity Tap"| Speaker
    Pipeline -->|"Duplex: 预计算 Decision -> NearEnd"| BargeIn
    Pipeline -->|"Processed: KWS"| Wakeup
    Pipeline -->|"Processed: VAD"| Boundary
    Boundary -->|"起音/合并音频信号/句末 (0-alloc)"| Mailbox
    BargeIn -->|"BargeInAuthorized / BargeInSpeechEnded"| Mailbox
    Wakeup -->|"WakeupObserved"| Mailbox

    Mailbox --> Coordinator
    Coordinator -->|"原子发布不可变只读快照"| Pipeline
    Coordinator --> Boundary
    Coordinator --> Recognition
    Coordinator --> Response
    Coordinator --> Playback
    Coordinator --> Wakeup
    Coordinator --> Speaker
    Coordinator --> BargeIn
    Coordinator -->|"状态型事件"| Publisher

    Recognition -->|"流式预览 (EO-20 锁内直交)"| Publisher
    Recognition -->|"Started / Completed / Failed"| Mailbox
    Response -->|"AssistantText (R7 栅栏)"| Publisher
    Response --> Playback
    Response -->|"SpeakableStarted / Generated / Finished"| Mailbox
    Playback --> Audio
    Publisher --> Host
```

### 3.2 目录与核心文件布局（总账与 §10 完全对齐）

```text
src/Assistant/VoiceBox.Assistant/
├── VoiceAssistant.cs                         # 唯一公开门面（删除内部重复门面 AssistantRuntime）
├── Api/                                      # [26 文件] Configuration(10) / Events(13) / Playback(2) / State(1)
├── Composition/                              # [3 文件] VoiceAssistantBuilder, VoiceAssistantOptionsValidator, AssistantCompositionException
├── Hosting/                                  # [5 文件] ServiceCollectionExtensions, OptionsValidateOnStart, HostedLifecycle, HostingTelemetry, VoiceAssistantRuntimeInfo
├── Realtime/                                 # [2 文件] AudioResamplerPool, CaptureTimelineReservoir
├── Diagnostics/                              # [8 文件] AecMetricsSampler, RecognitionAudioRecordingService, Benchmarking(6)
├── Runtime/                                  # [~18 文件]
│   ├── Control/
│   │   ├── ControlMailbox.cs                 # Critical 0-alloc 环(16) + Async 有界通道(32) + 原子取号入队 + 溢出终态锁存
│   │   ├── ControlMessage.cs                 # 统一控制消息值类型
│   │   ├── ControlResult.cs                  # 唯一控制返回结构 (Accepted, StateChanged, PublicationSequence)
│   │   ├── ControlOperationRegistry.cs       # 异步请求/响应 TCS 关联 + Benchmark 中断准入进度视图 (IInterruptionAdmissionProgressView)
│   │   ├── TurnState.cs                      # 唯一权威不可变回合状态（含 TurnAction 轻量动作值类型与 TurnDecision）
│   │   ├── TurnView.cs                       # 不可变无锁读模型 (Volatile.Write 原子发布) + ITurnStateView + WaitForChangeAsync
│   │   ├── TurnReducer.cs                    # 极简纯状态迁移函数 Reduce(TurnState, ControlMessage) -> TurnDecision (~280L)
│   │   ├── TurnCoordinator.cs                # 单专用线程控制循环执行器（同步分发、单 switch 执行 TurnAction、有界 PendingBackground FIFO）
│   │   ├── InputGate.cs
│   │   ├── BoundedMpscQueue.cs
│   │   └── CorrelatedObservationQueue.cs
│   ├── Lifecycle/
│   │   ├── AssistantLifecycle.cs             # 7 态启停状态机 + 固定安全拓扑启停/回滚 + 事件订阅 Attach/Detach + 自建资源释放
│   │   ├── TaskSupervisor.cs                 # IRuntimeTaskTracker 实现：统一监管后台任务与停机等待
│   │   ├── FaultConverger.cs                 # 共享 TerminalFaultLatch + 幂等一次性故障收敛（打破 EventPublisher↔Mailbox 环）
│   │   ├── RuntimeRunScope.cs                # IRuntimeLivenessView 实现
│   │   └── AssistantRuntimeEventIds.cs       # 结构化日志 EventId 目录
│   ├── Publishing/
│   │   └── EventPublisher.cs                 # 单发布线程 + 泛型 SafeInvoke + 故障自报与 Latch + EO-20 预览 + R7 Barrier (~350-450L)
│   └── Pipelines/
│       └── AudioCapturePipeline.cs           # 贯穿全生命周期的唯一采集管线（合并 Router+SpeakerCapture+CaptureConversation+RenderReference，~320-380L）
└── Modules/                                  # [8 个清晰业务能力模块]
    ├── AudioFrontend/                        # [9 文件] IAssistantAudioFrontend, IAssistantAudioOutput, IProcessedCaptureSource, Duplex/Split, Format, SpeakerCapture*(public 共享契约)
    ├── TurnBoundary/                         # [4 文件] ISpeechTimelineLocator, ProcessedSpeechTimelineLocator, SpeechBoundaryIngress, SpeechCandidateOwner(精简)
    ├── Recognition/                          # [9 文件] IRecognitionProviderAdapter, StreamRecognitionProviderAdapter, IRecognitionPreviewSink, IRecognitionAudioFeeder, RecognitionPipeline, RecognitionSession(双段优先队列), AsrTextNormalizer, RecognitionOutcome, RecognitionTranscriptSnapshot
    ├── Response/                             # [4 文件] ResponseCoordinator(自管 ResponseOperation CTS), ConversationResponseAdapter, ConversationBackgroundBridge, ResponseOperationOutcomeKind
    ├── Playback/                             # [16 文件] ISpeechSynthesizer, SpeechSynthesisStreamAdapter, IPlaybackStartedSink, IScheduledSpeechSink, SpeechPlaybackCoordinator(直连 IAssistantAudioOutput), TtsPlaybackPump, SpeakableSentenceQueue, SentenceSplitter, TtsTextSanitizer, BoundedPlaybackWriter, PlaybackDrainWaiter, PlaybackStartupGuard, Models(4)
    ├── Wakeup/                               # [9 文件] WakeupGate, WakeupDetectorAdapter, WakeupPreRollTimeline(内联无内锁环), WakeupSpeakerAuthorization, Models(5)
    ├── BargeIn/                              # [~49 文件] 顶层(3: PlaybackTextEchoGuard, BargeInOutcomeFilter, BargeInDecisionAccumulator) + NearEnd(13: 保留5个子状态机, 删7套壳+NearEndEffect) + RenderAware(22: 归位5个Timeline类+PostAecObservationAligner+ConsensusAccumulator) + Contracts/Models(11)
    └── Speaker/                              # [~40 文件] ISpeakerVerifier, SpeakerVerifier, VadSpeakerGate(带锁版本化状态+LastQuery), Timeline(2), Inference(3), Scoring(9, 含 public Quality/Math), Profiles(1: public SpeakerProfileStore), Diagnostics(1), Models(~18, 含 public Profile/Prototype 共享模型)
```

---

## 4. 核心控制面详细设计（解决 P0-2 / P0-3 / P0-4 / P0-5 / O-2 / O-4 / O-5 / C-4 / C-5）

### 4.1 单线程控制面 + 极简纯 `TurnReducer`（ADR-01 方案 1A）

控制面采用“**单线程 Actor（`TurnCoordinator`）+ 唯一不可变权威状态（`TurnState`）+ 极简纯决策函数（`TurnReducer`）**”：
1. **消灭 12 处分裂状态**：一切回合状态只在 `TurnState` 内维护，不再分散在 `BargeInValidationTurnOwner`、`DeferredRecognitionLedger`、`TurnContextStore`、`TurnStateProjection`、`AssistantRuntimeLifecycle._publishedState`、`RecognitionCaptureState` 等 12 个对象中。
2. **消灭四阶段 Observe/Commit/Revalidate/Compensate 契约**：`TurnCoordinator` 在单一专用控制线程上严格按 **① `TurnReducer.Reduce(_state, in msg)`（纯计算、零副作用）→ ② 替换 `_state` 并原子发布 `TurnView` → ③ 按序 `switch` 执行 `TurnAction` 列表** 三步线性推进；**绝不在决策期间同步重入修改状态**，零补偿回滚仪式。
3. **消灭官僚层**：彻底删除 `TurnCommitter`、`AssistantControlLoopTurnWriter`、19 个 `AssistantEffect` 文件与 `AssistantEffectRunner`；动作仅用一个轻量 `readonly struct TurnAction` 表达，直接在 `TurnCoordinator.ExecuteActions` 内派发。
4. **控制线程 100% 同步无阻塞分发**：彻底消除 `AssistantControlLoop.cs:282-291` 的 `.AsTask().GetAwaiter().GetResult()`。
5. **新建单测极速可测**：全部 26 种消息迁移与并发边界可直接对 `TurnReducer.Reduce` 编写毫秒级无 Mock 确定性单测。

### 4.2 核心状态与并发模型

#### 1) `ControlMailbox`（解决 C-4）
- **Critical 通道**（容量 16，数组环形队列，音频线程专用）：`bool TryPostCritical(in ControlMessage msg)` 严格 0 分配、非阻塞。
  - **取号与入队不可分割**：Critical 通道使用极短自旋/锁保护“分配全局 `_nextSeq` + 写入环形槽”（O(1) 几纳秒），避免“取号后线程被 OS 抢占超过 40ms 误触发 gap 看门狗”。
  - **`SpeechAudioReady` 强制 0→1 合并**：保留现网 `SpeechBoundaryIngress` 的 `Interlocked.CompareExchange(ref _audioDrainScheduled, 1, 0)` 合并机制——绝不按每帧 VAD 投递，控制线程读空暂存音频后再复位标志。
  - 溢出即原子锁存 `TerminalFaultLatch`（`VBX-CTRL-001`）并唤醒控制线程。
- **Async 通道**（容量 32，其中 8 槽专供生命周期命令）：支持 `SendAsync(msg, ct)` 背压等待，经 `ControlOperationRegistry` 返回 `ControlResult`（含 R7 所需的 `PublicationSequence`）。
- **Barrier 语义**：`StopBarrier` 之前已接受的消息正常排空，之后的新业务消息在消费端确定性拒绝并唤醒等待中的 TCS。

#### 2) 补全后的 `TurnState` / `ActiveTurn` 字段（解决 P0-2 / P0-3 / P0-4 / O-5）

```csharp
internal sealed record TurnState
{
    public static readonly TurnState Initial = new();

    // --- 核心身份与阶段 ---
    public AssistantState Phase { get; init; } = AssistantState.Idle;
    public long TurnId { get; init; }
    public long NextTurnOrdinal { get; init; } = 1;
    public AssistantWakeMode WakeMode { get; init; } = AssistantWakeMode.Disabled;
    public ResponseLifecycle ResponseLifecycle { get; init; } = ResponseLifecycle.None;

    // --- 播放期打断 / 验证回合上下文（补全原 TurnSnapshot + BargeInValidationTurnOwner + BargeInDecisionJournal）---
    public long ValidationTurnId { get; init; }          // 非 0 表示当前存在尚未终结识别过滤的打断验证回合
    public long InterruptedTurnId { get; init; }         // 被打断的原播放回合（回合终结/新回合开启时清零，修现网泄漏 Bug）
    public AssistantState PreviousState { get; init; }   // 拒绝/ASR启动失败回退目标状态
    public long CandidateId { get; init; }
    public bool PhysicalStopIssued { get; init; }        // 保障每候选物理停播恰好一次
    public PhysicalStopTrigger PhysicalStopTrigger { get; init; }
    public BargeInTriggerSource BargeInSource { get; init; }
    public BargeInDecisionDiagnostics BargeInDiagnostics { get; init; } // 直接承载 7 项公开事件诊断字段，取代全局 Journal

    // --- 单讲声纹复核 (SingleTalk) ---
    public TurnAuthorizationStatus Authorization { get; init; } = TurnAuthorizationStatus.NotRequired;
    public ParkedRecognition? ParkedRecognition { get; init; }  // 暂存等待声纹裁决的整句识别结果

    // --- ASR 会话与句末排空状态（解决 P0-4）---
    public long AsrOperationId { get; init; }
    public string? AsrSessionId { get; init; }
    public bool PendingSpeechEnd { get; init; }          // 句末早于 ASR Session Ready 或等待 NearEnd Drain
    public TimeSpan SpeechDuration { get; init; }

    // --- 识别 → 回复不可变交接快照（解决 O-5：不再承载可变 CTS！）---
    public string? RawRecognitionText { get; init; }
    public ReadOnlyMemory<float> RecognizedAudio { get; init; }
    public long ResponseOperationId { get; init; }
}
```

#### 3) 资源所有权边界（解决 O-5）
- **`TurnState` / `ActiveTurn` 绝不持有 `CancellationTokenSource`！**
- 每个回复操作的 `ResponseOperation`（包含链接 `runToken` 的 `CancellationTokenSource`、当前 `TurnId`、`OperationId`）由 **`ResponseCoordinator` 独占创建、取消与释放**。
- 当回合取消、被打断、或提前退回 `Idle` 而后台异步回复任务仍在收尾退出时，`ResponseCoordinator` 按 `(TurnId, OperationId)` 自行完成资源清理与 `Dispose`，彻底消除 `TurnContextStore` + `ResponseTurnResources` + `_pendingResourceReleases` 的四方 CTS 乒乓。

#### 4) 音频线程无锁读模型 `TurnView`（解决 P0-5）

```csharp
internal sealed record TurnView(
    AssistantState State,
    long TurnId,
    long NextTurnOrdinal,
    long ValidationTurnId,
    bool CandidateActive,
    bool InputGateOpen)
{
    public bool IsIdleWithoutCandidate => State == AssistantState.Idle && !CandidateActive && ValidationTurnId == 0;
    public bool IsSpeakingWithoutPendingCandidate => State == AssistantState.Speaking && !CandidateActive && ValidationTurnId == 0;
    public bool IsCurrentTurn(long turnId) => turnId > 0 && TurnId == turnId;
}
```

- 控制线程每次迁移后通过 `Volatile.Write(ref _view, nextView)` 原子发布，并通知 `WaitForChangeAsync`（供后台响应等待 Idle）；音频线程、`AudioCapturePipeline`、`NearEndMonitor`、`SpeechBoundaryIngress`、`VoiceAssistantBenchmarkProbe` 全部**无锁只读 `TurnView`**。
- **保留 `HasPendingListeningProjection`**：`VoiceAssistant.State` 沿用现网逻辑——当生命周期为 `Stopped/Disposed` 返回 `Stopped`；否则若 `TurnView.State == Idle && SpeechBoundaryIngress.HasPendingListeningProjection` 返回 `Listening`，保证起音瞬间轮询 `State` 不出现 `Idle` 空窗。

---

### 4.3 全部 26 种 `AssistantSignalKind` → 新 `ControlMessageKind` 全量映射表（解决 P0-2 / P0-3 / P0-4 / C-5）

| # | 旧 `AssistantSignalKind` | 新 `ControlMessageKind` | 通道 | 状态迁移 (`Phase` / 关键字段) | 副作用 / 模块调用 | 公开事件 |
|---|---|---|---|---|---|---|
| 1 | `SpeechStarted` | `SpeechStarted` | Critical | 纪元过期→忽略；`Idle` 无门槛→创建回合 `Listening`（SingleTalk 开 `PendingSpeaker`）；有门槛或 `Thinking`→开 `SpeechCandidateOwner` 候选 | 开 `InputGate`；若直接进 `Listening` 则 `RecognitionPipeline.StartSessionAsync` + `VadSpeakerGate.BeginCandidate`；排空暂存音频 | `StateChanged(Idle→Listening)`（仅直接进入时） |
| 2 | `SpeechAudioAvailable` | `SpeechAudioReady`（**0→1 合并**） | Critical | 排空 `SpeechBoundaryIngress` 音频：① 候选期过门槛+声纹→进入 `Listening`（Idle）或取消回复进 `Listening`（Thinking）；② 已在 `Listening/Recognizing`→喂 `RecognitionPipeline`；SingleTalk 同步出裁决则更新 `Authorization` | 取消旧回复（Thinking 打断时）；启动 ASR / 喂 PCM；单讲声纹通过时若存在 `ParkedRecognition` 立即推进 | Idle 确认：`StateChanged(Idle→Listening)`；Thinking 打断：`StateChanged(Thinking→Listening)` |
| 3 | `SpeechEnded` | `SpeechEnded` | Critical | 纪元过期→忽略；丢弃未达门槛候选；若等待声纹则 `VadSpeakerGate.CompleteInput`；否则设 `PendingSpeechEnd=true` 并推进识别收尾 | `NearEndMonitor.ObserveEndpointSpeechEnded` / `StopCapture`；关 `InputGate`；若 `AsrSessionId` 就绪则同步 `DrainAudioSync()` 后触发 `RecognitionPipeline.FinishAsync` | 无（或等待 ASR 完成） |
| 4 | `WakeupModeChanged` | `WakeupModeChanged` | Critical/Async | 更新 `WakeMode = msg.ToMode` | 无 | `WakeModeChanged(From→To)`（EO-01/02） |
| 5 | `WakeupObserved` | `WakeupObserved` | Critical | 更新 `WakeMode`；若为 `InSessionWakeup` 且当前非 `Idle`：取消当前回合，清 `ValidationTurnId/InterruptedTurnId` 归 `Idle` | 停播 `StopOwned(oldTurnId)` + 取消回复/ASR + 推进 `SpeechBoundaryIngress` 纪元 + 重置 VAD/NearEnd + 重放唤醒尾音 + 开 `InputGate` | `WakeModeChanged`(如有) ≺ `WakeupDetected` ≺ `StateChanged(old→Idle)`（EO-02/03） |
| 6 | `InterruptionRequested` | **删除（0 生产调用）** | — | 旧代码 Router 无处理分支，纯死枚举 | — | — |
| 7 | `InterruptionResolved` | **`BargeInRejected`**（拆出显式拒绝消息；原“延迟接受清理第 4 次注定失败 Commit”彻底删除！） | Critical | 仅当 `ValidationTurnId == msg.TurnId` 且尚未接受时生效：清空验证上下文，恢复 `PreviousState` | 若恢复为 `Idle` 且非连续对话则 `WakeupGate.ReturnToWakeWord()`；`NearEnd.StopCapture`；开 `InputGate` | `BargeInValidation(Rejected)` ≺ `StateChanged(old→restored)`（EO-14） |
| 8 | `ActiveNearEndInterruptionRequested` | **`BargeInAuthorized`**（携 `Lease` + `Source` + 7 项 `Diagnostics`） | Critical | 校验 `lease.OwnerTurnId == TurnId && Phase == Speaking`（开启声纹时必 `IdentityAuthorized`）：**单次原子迁移**完成记入 `ValidationTurnId=newTurnId`、设 `PhysicalStopIssued=true`、切 `Phase=Listening`、`TurnId=newTurnId`、清旧 `InterruptedTurnId` | `NearEnd.TryAcquire + TryCommit`；先 `SpeechPlaybackCoordinator.TryStopActivePlayback(oldTurnId)` 再 `ResponseCoordinator.Cancel(oldTurnId)`；启动 `RecognitionPipeline.StartSessionAsync(newTurnId, previewOpen: true)` | ① `BargeInValidation(Heard, 7诊断字段)`（EO-15）≺ ② `BargeInValidation(Accepted, reason, 7诊断字段)` ≺ ③ `StateChanged(Speaking→Listening)`（**修正 EO-13**）≺ 后续 `UserSpeaking`（EO-21） |
| 9 | `ActiveNearEndSpeechEnded` | `BargeInSpeechEnded` | Critical | 校验 `ValidationTurnId == msg.TurnId`：标记 `PendingSpeechEnd=true` | 通过 `TaskSupervisor` 发起 `DrainNearEndRecognitionAudioAsync(turnId, duration)`，排空完毕回投 `BargeInSpeechDrainCompleted`（解决 P0-4） | 无 |
| 10 | `ActiveNearEndSpeechDrainCompleted` | `BargeInSpeechDrainCompleted` | Critical | 校验 `ValidationTurnId == msg.TurnId`：进入打断整句识别收尾 | 关 `InputGate`；触发 `RecognitionPipeline.FinishAsync` + `BargeInOutcomeFilter` | 无 |
| 11 | `PlaybackTransportStarted` | `PlaybackTransportStarted` | Critical | 校验 `IsCurrentTurn(msg.TurnId)`（状态不变） | `BargeIn` 重置决策态 + 清 NearEnd 缓冲 + `VAD.Reset()` + 启动 `PlaybackStartupGuard` | 无 |
| 12 | `SpeakerGateResolved` | `SpeakerGateResolved` | Critical | ① SingleTalk：更新 `Authorization`（Match→若已存在 `ParkedRecognition` 立即推进 `Thinking`；Denied→若已存在 `ParkedRecognition` 无回复回 `Idle`）；② Thinking VAD 候选：Match→取消回复进 `Listening`（如有待决句末则接续收尾）；Denied→丢弃候选 | 释放/推进 `ParkedRecognition` 或取消 Thinking 回复启动 ASR | 按推进结果发 `UserSpoke`+`StateChanged(→Thinking)` 或 `StateChanged(→Idle)` |
| 13 | `RecognitionStarted` | `RecognitionStarted` | Async | 校验 `IsCurrentTurn(msg.TurnId)`：绑定 `AsrSessionId`；若 `ValidationTurnId == 0` 切 `Phase = Recognizing`；若 `PendingSpeechEnd` 已置位则立即进入收尾 | 补喂预录音频并开预览（非打断此时开，打断已于 `Accepted` 后开）；若 `PendingSpeechEnd` 则触发 `FinishAsync` | 非打断回合：`StateChanged(Listening→Recognizing)`（EO-04） |
| 14 | `RecognitionCompleted` | `RecognitionCompleted` | Async | ① 若 `ValidationTurnId == TurnId`（打断回合）：先由 `BargeInOutcomeFilter` 过滤空/填充/回声，无效→清验证回 `Idle`，有效→清 `ValidationTurnId` 继续；② 若 SingleTalk `PendingSpeaker`→存入 `ParkedRecognition` 挂起；若 `Denied`→无回复回 `Idle`；③ 通过→切 `Thinking`，存入不可变交接快照 | 释放 ASR 会话；通过则 `ResponseCoordinator.StartTurnAsync(turnId, text, rawText, duration, audio)` | `UserSpoke` ≺ `StateChanged(→Thinking)`（EO-05/06/07） |
| 15 | `RecognitionFailed` | `RecognitionFailed` | Async | 校验 `IsCurrentTurn(msg.TurnId)`（或未接受 `ValidationTurnId`）：若尚未接受验证则发 `BargeInRejected` 恢复 `PreviousState`；否则切 `Idle`，清 `ValidationTurnId`/`Authorization`/`ParkedRecognition` | `NearEnd.StopCapture`；清理会话与候选；开 `InputGate` | `StateChanged(old→Idle)`（或 `Rejected`+恢复） |
| 16 | `ResponseStarted` | **删除（空转无状态迁移）** | — | 旧代码 Router:170 不进 Kernel，仅回 `IsCurrentTurn`；改由 `ResponseCoordinator` 读取 `TurnView.IsCurrentTurn` + 首个实际动作校验 | — | — |
| 17 | `ResponseSpeakableStarted` | `ResponseSpeakableStarted` | Async | 校验 `IsCurrentTurn(msg.TurnId) && Phase is Thinking or Speaking`：切 `Phase = Speaking`、`ResponseLifecycle = Playing`，返回 `PublicationSequence` | `EventPublisher.PublishStateChanged(Thinking→Speaking)` 并将 `seq` 返回给 `ResponseCoordinator` 执行 R7 `WaitUntilDeliveredAsync(seq)` | `StateChanged(Thinking→Speaking)`（EO-08） |
| 18 | `ResponseCompleted` | `ResponseGenerated` | Async | 校验 `IsCurrentTurn(msg.TurnId)`：设 `ResponseLifecycle = Generated` | 无 | `AssistantResponseGenerated`（EO-10） |
| 19 | `ResponseFailed` | `ResponseFinished(Failed)` | Async | 校验 `IsCurrentTurn(msg.TurnId)`：切 `Idle`，清回合态，触发唤醒回退判断，开 `InputGate` | 取消关联回复操作、重置 BargeIn 决策态、唤醒活跃/回退 | `StateChanged(old→Idle)` |
| 20 | `PlaybackCompleted` | `ResponseFinished(Completed)` | Async | 校验 `IsCurrentTurn(msg.TurnId) && Phase == Speaking`：切 `Idle`、`ResponseLifecycle = Completed`，触发唤醒回退判断，重开 `InputGate`，若存在 pending 后台队列则拉起下一条 | 清除 `PlaybackStartupGuard`、重置 BargeIn 决策态、唤醒活跃/回退、拉起队列中下一条后台消息 | `AssistantReplied` ≺ `StateChanged(Speaking→Idle)`（EO-10/11） |
| 21 | `PlaybackFailed` | **删除（0 生产调用）** | — | 旧代码 Router 无处理分支，播放异常已由 `ResponseFinished(Failed)` 统一收敛 | — | — |
| 22 | `ValidationCancelled` | 并入 `TurnEndedWithoutResponse`（原因：`bargein-empty-or-echo`） | Async | 校验 `IsCurrentTurn(msg.TurnId)`：清 `ValidationTurnId` 与回合态，切 `Idle`，开 `InputGate` | 重置候选/NearEnd，唤醒回退判断，拉起 pending 后台队列 | `StateChanged(old→Idle)` |
| 23 | `TurnCompleted` | 并入 `ResponseFinished` / `TurnEndedWithoutResponse` | Async | 消除每轮正常回复额外多跑的第 9 次冗余控制循环往返；空文本/结束对话关键词/被取消回复统一以单次 `ResponseFinished(Cancelled/Empty)` 收尾 | 同 #19/#20（`endConversationRequested` 触发 `WakeupGate.ReturnToWakeWord()`） | 若尚未回 `Idle` 则 `StateChanged(old→Idle)` |
| 24 | `OperationCanceled` | 并入 `ResponseFinished(Cancelled)` | Async | 校验 `IsCurrentTurn(msg.TurnId)`：切 `Idle`，开 `InputGate`（若非被新回合接管） | 清理回复态、拉起 pending 后台队列 | 若仍为当前回合则 `StateChanged(old→Idle)` |
| 25 | `RuntimeFault` | `TerminalFault` | Terminal Latch | 标记控制循环终止、`ResponseLifecycle = Failed` | 调用 `FaultConverger.Converge(failure)`（幂等一次：置 Faulted、取消运行、发起停机） | `Faulted` ≺ `StateChanged(→Stopped)`（EO-16） |
| 26 | `BackgroundResponseStarted` | `BackgroundResponseRequested` | Async | 若 `Phase == Idle && ValidationTurnId == 0`：立即创建后台回合 `Phase = Thinking` 并返回 `Accepted`；**若非 Idle：压入有界 `PendingBackground` FIFO（容量 16），待当前回合回 `Idle` 时按序唤醒**（解决 C-5，不丢消息！） | `ConversationBackgroundBridge` 等前台边界（`WaitForForegroundBoundaryAsync`）→ 请求准入 → 经 R7 栅栏进 `Speaking` 后再发 `AssistantText` 与播报 | `StateChanged(Idle→Thinking)` ≺ `StateChanged(Thinking→Speaking)` ≺ `AssistantText` ≺ `AssistantReplied` ≺ `StateChanged(→Idle)` |

---

### 4.4 原 5 个控制面 Handler（1,663 行）行为去向表（解决 O-4）

| 原 Handler（物理行） | 方法 / 分支分组 | 新架构去向 | 说明 |
|---|---|---|---:|
| **`BargeInHandler`** (533L) | 8 个 1 行转发壳 (`IsValidating`, `ClearCandidates`, `ForgetDecisionContext`, 等) + `ConversationState` 死属性 + `IsIdle/SpeakingWithoutPendingCandidate` 重复属性 | **Delete** | 直接读 `TurnView` 或归位单一 Owner |
| | 3 连同步 Commit 仪式 + 第 4 次故意拒绝的 `HandleValidationResolution` + 不可达 `CommitRequired` 补偿块 | **Delete** | 被单次原子 `BargeInAuthorized` 替代 |
| | `HandlePlaybackTransportStarted` + `HandleActiveNearEndInterruptionRequested` + `TryAcquireAndCommitNearEndLease` + `CompleteTurn` | **Stays in `TurnCoordinator`** | 线性原子迁移，消去 26 参构造器 |
| | `DrainActiveNearEndSpeechAsync` | **Moves to `Modules/BargeIn/NearEnd/NearEndCapturePipeline`** | 排空逻辑归回近端捕获所有者，完毕回投 `BargeInSpeechDrainCompleted` |
| **`TurnBoundaryHandler`** (446L) | `HandleSpeechStarted` / `HandleSpeaking` / `HandleSpeechEnded` / `HandleActiveNearEndSpeechDrainCompleted` 核心流转 | **Stays in `TurnCoordinator`** | 直接调用 `SpeechCandidateOwner`、`VadSpeakerGate`、`RecognitionPipeline` |
| | `IgnoreDuringPlaybackStartupGuard` + `ReportRecognitionQueueOverflow` | **Stays in `TurnCoordinator` / `AudioCapturePipeline`** | 保留保护期与 `VBX-CTRL-020` 溢出终态语义 |
| **`RecognitionHandler`** (333L) | `StartAudioPump` / `DrainAudioAsync` / `CleanupAbandonedSessionAsync` / `TakeAbandonedSession` / `ResetSessionTracking` 转发壳 | **Delete** | `AssistantLifecycle` / `TurnCoordinator` 直接调用 `RecognitionPipeline`（顺手修复双次 Track Bug） |
| | `HandleSessionStarted` / `BeginRecognition` / `HandleRecognitionCompleted` / `HandleRecognitionFailed` / `UnwindAsrStartFailure` | **Stays in `TurnCoordinator`** | 消除 `DeferredRecognitionLedger`（由 `TurnState.ValidationTurnId` 直接表达）与死 `!alreadyAccepted` 分支 |
| **`SingleTalkAuthorizationHandler`** (216L) | `EnsureCandidate` / `ObserveCompletionGate` / `ParkCompletion` / `ApplyAuthorizationToParkedCompletion` / `TryPrepareVerdict` | **拆分两处**：状态 `ParkedRecognition` + 裁决迁移留在 **`TurnCoordinator`/`TurnReducer`**；候选开启与状态映射下沉至 **`Modules/Speaker/VadSpeakerGate`** | 消除重复封装，保留单讲并行 ASR + 暂存停放的完整语义 |
| **`WakeupHandler`** (135L) | `HandleWakeupObserved`（含 `InSessionWakeup` 停播/清态/重放） | **Stays in `TurnCoordinator`**（~45 行） | 去掉与 `CancelOperationEffect` 重复的 `ResponseToCancel?.Cancel()`，去掉 `WakeupTriggerKind → KernelWakeupTriggerKind` 冗余映射 |

> **重算后的控制面真实规模**：`Runtime/Control/`（含 `ControlMailbox`、`ControlMessage`、`ControlResult`、`ControlOperationRegistry`、`ActiveTurn`/`TurnState`、`TurnView`、`TurnReducer`、`TurnCoordinator`、`InputGate`、2 个底层队列）预计真实规模约 **~1,500–1,900 行**（绝非 260 行），较现网 `Kernel` + `Control` + `Effects` + `TurnContext` + `Gates` 合计 **~5,800 行** 实打实削减 **~65–70%** 且零语义丢失！

---

### 4.5 生命周期架构与 7 态转换表（解决 O-2）

保留 3 个内聚文件（总预算 **~650–850 行**，不强行压缩到 220 行）：
1. **`Runtime/Lifecycle/AssistantLifecycle.cs`（~400–480 行）**：持有 7 态状态机、`RuntimeRunScope`、事件订阅 Attach/Detach（内联原 `AssistantRuntimeSubscriptionOwner`）、按固定安全拓扑启动/逆序停机与启动失败回滚（`IConversationLifecycle → SpeakerVerifier → WakeupGate → BargeIn → AudioFrontend`），借用 Provider 永不 Dispose，Assistant 自建模块 Dispose 恰好一次。
2. **`Runtime/Lifecycle/TaskSupervisor.cs`（~135 行）**：实现 `IRuntimeTaskTracker`，统一监管全部后台任务、观察日志异常并在停机时等待收敛。
3. **`Runtime/Lifecycle/FaultConverger.cs`（~100 行）**：持有跨线程共享的 `TerminalFaultLatch`（保留原异常对象，取代原越权放在 `BargeInDataPlaneController` 的 `FatalFault`），负责幂等一次性故障收敛（置 `Faulted` → 唤醒失败挂起的控制操作 → 关 `InputGate` → 取消 `RunScope` → 调度单次异步 `StopAsync`）。

**7 态生命周期迁移矩阵（完整保留 Stop-during-Start / Stop 幂等 / Dispose 序）**：

| 当前态 | 事件 | 目标态 | 并发保障 |
|---|---|---|---|
| `Created` | `StartAsync` 进入 | `Starting` | `_lifecycleLock` 内创建 `runCts` 与 `startupCompletion` TCS；非 `Created` 直接抛 `InvalidOperationException`（单次启动契约） |
| `Starting` | 启动全部成功 | `Running` | 若期间已并发 `StopAsync` 抢占为 `Stopping`，`CompleteStart` 返回 `false` 并抛出取消，走启动回滚 |
| `Starting` | 异常或取消 | `Stopped` | 关门 → 解绑订阅 → 取消 `runCts` → 停 Playback → 逆序回滚已启动模块 → 等任务 → 发 `StateChanged(→Stopped)` → 排空发布器 |
| `Starting / Running / Faulted` | `StopAsync` | `Stopping` | 幂等返回同一 `_stopTask`；先取消 `runCts` 并等待 `startupCompletion` 完成后再执行 `StopRuntimeAsync`（Stop-during-Start） |
| `Stopping` | `StopRuntimeAsync` 完成 | `Stopped` | `StopBarrier` → 关门/重置模块 → 停 Playback（保留异常但不阻断后续关闭）→ 解绑订阅 → 逆序停模块 → 清理残留 ASR → 释放 `runCts` → 发 `Stopped` → 排空发布器 |
| 任意（除 `Disposed`/`Faulted`） | 致命故障 | `Faulted` | `FaultConverger` 幂等触发一次 `StopAsync` |
| 任意 | `Dispose` | `Disposed` | 原子锁存 `_disposed` → 等待 `StopAsync` 完成 → 停控制循环 → 排空并释放 `EventPublisher` → 释放全部自建模块（绝不 Dispose 借用 Provider） |

---

## 5. 事件发布面（`EventPublisher`）与 EO-01..EO-21（解决 O-1 / P0-3）

### 5.1 `EventPublisher` 设计（真实预算 ~350–450 行）

合并 `OrderedPublicationBoundary`（363L）+ `AssistantEventDispatcher`（215L）+ `AssistantRuntimePublicEventEffectHandler`（137L）+ `RecognitionPreviewSink`（33L）：
- **单一专用线程 `voicebox-assistant-events`**：隔离慢订阅者，不阻塞音频线程、控制线程或 LLM 线程。
- **泛型 `SafeInvoke<TArgs>`（~15 行）**：替换 10 份复制粘贴的 `RaiseXxx`，逐订阅者 `try/catch` 记日志；构造时直绑唯一 `VoiceAssistant` 实例为 `sender`（EO-19，删除 `placeholderSender` + `BindSender`）。
- **无环故障收敛**：`EventPublisher` 依赖独立的 `TerminalFaultLatch`（而非 `ControlMailbox`），彻底消除 `EventPublisher ↔ ControlMailbox` 构造环；发布线程异常时：① 在同一发布线程发出终态 `Faulted` 水印并置 `IsFaulted = true`；② 写入 `TerminalFaultLatch` 触发控制面与生命周期停机收敛。
- **保留核心能力**：单调 `PublicationSequence`、`DrainAsync(ct)`、R7 `WaitUntilDeliveredAsync(seq, ct)`、EO-20 锁内非阻塞 `PublishUserSpeaking`（实现 `IRecognitionPreviewSink`）、`PublishBargeInValidation` 直接消费 `ActiveTurn` 上的 7 项诊断字段。

### 5.2 EO-01..EO-21 兑现核对

- **EO-01..11、EO-15..21**：100% 沿用并加强（详见 §4.3 映射表；EO-19 更干净；后台回复不再抢跑 `AssistantText`）。
- **EO-12 / EO-13 / EO-14 精确定义**：
  - **EO-12**：`BargeInValidation(Heard)` ≺ `BargeInValidation(Accepted/Rejected)`；整句 ASR 为空/填充词/回声时不发第二个 `BargeInValidation` 事件，直接无回复结束回 `Idle`。
  - **EO-13（修复现网 Bug）**：`TurnCoordinator` 处理 `BargeInAuthorized` 时，严格先入队 `BargeInValidation(Accepted)` 再入队 `StateChanged(Speaking→Listening)`，消除现网 `TurnKernel.cs:451-466` 与文档颠倒的 Bug。
  - **EO-14**：在验证回合尚未被接受即失败/取消（如 ASR 启动失败）时，严格先入队 `BargeInValidation(Rejected)` 再入队 `StateChanged(old→restored)`（若状态不同）与可能的 `WakeModeChanged(→WaitingForWakeWord)`。*(注：开启声纹确认时，未通过声纹的候选在 `SpeakerNearEndTrigger` 内部即被丢弃，不进入控制面、不发 `Heard`/`Rejected`、不影响原播放——与现网 `BargeInHandler.cs:260` 行为完全一致。)*

---

## 6. 实时数据面与 8 大能力模块详设（解决 O-3 / O-5 / O-6 / C-1 / U-1 / U-6）

### 6.1 `AudioFrontend` + `Runtime/Pipelines/AudioCapturePipeline` + `TurnBoundary`
- **`Modules/AudioFrontend/`**：删除空标记接口 `IRenderReferenceSource`（0 生产调用），删除纯转发封装 `IDuplexAudioFrameSource`、`ISpeakerCaptureFrameSink`、`IAssistantAudioInput`（格式与事件直接暴露在 `IAssistantAudioFrontend`）；保留多态核心 `IAssistantAudioFrontend`（`Duplex` / `Split`）与 `IAssistantAudioOutput`（`IProcessedCaptureSource` 保留或内联事件）。
- **`Runtime/Pipelines/AudioCapturePipeline`（~320–380 行，唯一全生命周期采集入口）**：
  - 合并 `AudioFrameRouter`（61L）+ `SpeakerCapturePipeline`（16L）+ `CaptureConversationPipeline`（177L）+ `RenderReferencePipeline`（298L，其中 ~100 行 53 参调试日志迁出至 `NearEndDiagnosticsLog`），去重共有依赖后保持 **~10–11 个清晰依赖**。
  - **修复双倍扫描与双倍新鲜度 Bug（O-3）**：
    1. `delayHint` 在 `OnDuplexFrame` 解析一次后直接传入 `detector.Push(...)`；
    2. `detector.GetRecentDecision(...)` **只计算一次**，将 `in BargeInDecision` 直接传给 `NearEndMonitor.ObserveDuplexAudio(in frame, in decision)`，杜绝每帧 O(N) 双重环形扫描与多余 `_detector._sync` 锁！
  - 明确认知：管线合并提供单一全生命周期线性视图并消除多态数组跳转，**本身不减少 Detector/Speaker 锁次数**；真正的锁降幅来自 `NearEndState` 粗粒度步进（12 锁→1–2 锁）与 `GetRecentDecision` 去重。
- **`Modules/TurnBoundary/`**：
  - `SpeechBoundaryIngress` 直接订阅 `IVoiceActivityDetectService`（删除每块堆分配 `TurnBoundarySpeechEventArgs` 的 `VadTurnBoundaryAdapter` 与 0 Fake 的 `ITurnBoundarySource`）。
  - 保留 `ISpeechTimelineLocator`（2 个生产实现：`NearEndMonitor` vs `ProcessedSpeechTimelineLocator`）。
  - **`SpeechCandidateOwner`** 保留并精简（从 `Modules/BargeIn` 归位至 `Modules/TurnBoundary`）：专职 Idle 监听门槛 + Thinking 打断候选；删除 `BargeInDetector` 中因 `SpeechCandidateOwner:233` 排除 `Speaking` 而永不生效的 4 项 `speakingSettings` 抑制/裁切/重启逻辑，以及 0 生产调用的 `ConfirmedBargeInApplier.ApplyConfirmedListening`。

### 6.2 `Modules/BargeIn/`
- **`RenderAware/`**：将仅服务 `RenderAwarePlaybackBargeInDetector` 的 5 个类从 `Realtime/Timeline/` 迁入 `Modules/BargeIn/RenderAware/`；抽 `ConsensusAccumulator` 消除 3× 重复晋升逻辑并重命名 `num`..`num8`；拆出 `PostAecObservationAligner`；删除死字段 `_pushInferenceEnabled`、`_hopContainsGap`、`_pushRenderValid`、`BoundedFractionalRenderBuffer._validity`、`NearEndFrameDecision.ProvisionalPlaybackReferenceGap`/`TimestampTicks`/`RequiredRms`/`RenderActive`。
- **`NearEnd/`**：保留全部 5 个清晰子状态机（`NearEndEndpointTracker`、`NearEndCandidateStateMachine`、`NearEndCaptureStateMachine`、`NearEndConfirmationJournal`、`PlaybackDuckingPolicy`）+ `NearEndCapturePipeline`（`_feedGate`）+ 静双态 `INearEndTriggerStrategy`（`AcousticNearEndTrigger` / `SpeakerNearEndTrigger`）。
  - 删除纯转发壳与堆分配：`NearEndModule`、`NearEndModuleDependencies`、`NearEndModuleFactory`、`NearEndEndpointCoordinator`、`NearEndConfirmationCoordinator`、`NearEndPendingTimerSlot`、`NearEndSpeakerWaitSlot`、`RecognitionNearEndAudioSink`、`NearEndEffect` 命令层次（改用零分配 `NearEndActions`）。
  - 根治锁乒乓：`NearEndState` 提供粗粒度原子帧步进，将声纹模式单帧 `NearEndState._lock` 获取从 **12–13 次降至 1–2 次**。
- **清理遗留**：删除 `BargeInDataPlaneController`（`FatalFault` 归位 `FaultConverger`）、`BargeInValidationTurnOwner`（状态归位 `TurnState`）、`ConfirmedBargeInApplier`、`BargeInDecisionJournal`（诊断随消息入 `TurnState`）、`BargeInDiagnosticsCoordinator`。保留 `PlaybackTextEchoGuard` 与瘦身后的 `BargeInOutcomeFilter`（原 `BargeInRecognitionOutcomeCoordinator`）。

### 6.3 `Modules/Speaker/`（解决 C-1 & U-1 & U-3）
- **离线注册拆分（ADR-02 方案 2C，零 IVT）**：离线注册迁出至 `VoiceBox.Assistant.SpeakerEnrollment`（单向引用 `VoiceBox.Assistant`），通过 §2 列出的稳定 `public` Profile/Identity-Tap/Quality/Math 契约共享，删除 `SpeakerEnrollmentCoordinator` 9 参死构造器（~20 行核心逻辑 + 透传选项）并修复 `SpeakerEnrollmentCheckpoint.ResetDoubleTalkForRebuild` Bug；所有在线认证内部组件 100% 保持 `internal`。
- **可选功能主动删除（ADR-03）**：明确作为开发期 Breaking Feature Removal 移除 `SpeakerCohortStore` / `SpeakerCohort` / `SpeakerBankCohortStats` + `SpeakerScoringOptions` 6 属性，以及 `PrefixHighConfidenceEnabled/Ms` + 2 个 Prefix 模型与评估路径。
- **去套壳与修复 C-1 竞态**：
  - 删除 `SpeakerModuleFactory`、`ISpeakerModuleFactory`、`SpeakerModule`（67L 转发壳）、`ISpeakerVerificationState`、`IVadSpeakerGateHost`（保留 `VadSpeakerGate` 直接投递 `ControlMailbox` + `CorrelatedObservationQueue`）、`ISpeakerWindowSelectionStrategy`（3 文件改 2 个静态选窗函数）、`SpeakerVerificationPurposeExtensions`、`TimelineRequirement`。
  - **彻底修复 `_lastQuery` 竞态（C-1）**：① 停止在音频线程 `SpeechBoundaryIngress.OnSpeechEnded` 上直接调用 `VadSpeakerGate.Reset()`，统一改在控制线程处理 `SpeechEnded` 时复位；② 保留版本化状态设计，并将 `_lastQuery` 与 `_version` 纳入同一把 `_stateLock` 下的不可变候选快照！
- **单点打分与去重**：`SpeakerInferenceScheduler` 只提取归一化 Embedding + 质量统计（剥离全部 Bank/Competitor 依赖）；`SpeakerEvidenceCache` 只存 `(Embedding, Quality, CompactedStats)`；`SpeakerScoringBackend` 为全系统唯一打分入口（同步根除 `ResolvePolicyForBank` 潜在阈值错配 Bug）；`SpeakerAudioTimelineBuffer` 消除 3× 重复压紧循环（-200L）并拆出 `NearEndQualityRing`；`SpeakerVerificationPolicy` 移除与 `VoiceAssistantOptionsValidator` 重复的 25+ 条校验与 3 份重复 `SpeakerPurposePolicy`；`SpeakerDiagnostics` 严格守卫 `LogLevel.Debug`。

### 6.4 `Modules/Recognition/`、`Response/`、`Playback/`、`Wakeup/`（解决 O-5 / O-6）
- **`Modules/Recognition/`**：
  - 拆解 1,153 行 `RecognitionModule` 为 `RecognitionPipeline` + `RecognitionSession`；删除 `RecognitionTurnOwner`、`RecognitionCaptureState`、`IRecognitionCaptureOwner`、`IRecognitionSessionControl`；修复重复 Track 泵任务与重复 `ActivateSessionAudio`、修复 `_pumpRunToken` 读无锁、删除死属性 `LatestSnapshot`。
  - **保留 bootstrap 优先级（O-6）**：删除外层 `RecognitionTurn.FeederPending` 与 `RecognitionCaptureState._pendingAudio`，在 `RecognitionSession` 内部保留 **bootstrap 严先于 live 的双段/Deque 缓冲**（共享同一 256 容量上限），确保预录音频永远先于实时帧进入 `provider.FeedAudio`。
- **`Modules/Response/`**：
  - 合并 `ResponseModule` + `ResponseEffectHandler` 为 `ResponseCoordinator`，**独占拥有 `ResponseOperation` CTS 创建/取消/释放**（解决 O-5），删除死参数（`rawText`/`recognitionAlreadyPublished`/`turnResources == null`）与重复协议校验；保留 `ConversationResponseAdapter`（120 行）与合并后的 `ConversationBackgroundBridge`（吸收 `BackgroundResponsePlayback`，经 `BackgroundResponseRequested` + R7 栅栏后才发 `AssistantText`）。
- **`Modules/Playback/`**：
  - `SpeechPlaybackCoordinator` 吸收 `PlaybackModule` 公开入口与 `PlaybackInterruptionController` 的停播/降音方法，**直连 `IAssistantAudioOutput`**（停播 6 跳→2 跳，降音 5 跳→2 跳）；删除 `PlaybackModule`、`PlaybackInterruptionController`、`BoundedPlaybackQueueAdapter`、`IBoundedPlaybackQueue`、`IPlaybackDeviceControl`、`ISpeechPlaybackRequestExecutor`；完整保留 `TtsPlaybackPump`、`SpeakableSentenceQueue`、`SentenceSplitter`、`TtsTextSanitizer`、`BoundedPlaybackWriter`、`PlaybackDrainWaiter`、`PlaybackStartupGuard`、`ResponsePlaybackCanceledException`。
- **`Modules/Wakeup/`**：
  - 删除 `WakeupModuleFactory`、`WakeupModule`、`IWakeupModule`（0 Fake）；`WakeupGate` 直接提供能力；删除 `WakeupAudioBuffer` 冗余内锁（内联入 `WakeupPreRollTimeline`）、重复 `ClearForRestart()`、恒 true `IsListeningForWakeWordOrInSession`、未用 `timestampTicks` 与错放的 `WakeupInterruptDecision`。

---

## 7. 组合根、Hosting、公开 API Breaking 清单与 55 接口逐项处置

### 7.1 组合根与 `Hosting/`（ADR-03 方案 3A）
- `VoiceAssistantBuilder.Build()`：经唯一校验器 `VoiceAssistantOptionsValidator` 完成全部检查（保留全部 `VBX-COMP-001`..`VBX-COMP-015`），直接装配 Runtime 与已安装 Modules 并返回 `VoiceAssistant`（删除 `AssistantCapabilityGraph`、`AssistantComposition`、`AssistantRuntimePlan`、`AssistantRuntimeFactory`、`AssistantInstalledModules`、`AssistantRuntimeCompositionFactory`、`AssistantRuntimeCompositionServices`、`ModuleLifecyclePlan`、`ModuleOwnership`、`ResourceOwnership`、`AssistantCapability`、`AssistantCompositionProfile`、`AssistantCompositionSnapshot`、`AssistantRuntime`）。
- **`Hosting/` 同步瘦身**：删除 `BuildWithCompositionInfo()`、`CapabilityGraphHash` SHA-256、伪 `"Ready"` `Modules` 字典及 3 个 5 行 Snapshot 模型，将 `VoiceAssistantDiagnostics` 瘦身为只读 `VoiceAssistantRuntimeInfo`（暴露真实 `LifecycleState` + `TurnState` + `WakeMode`），在 `VoiceAssistantServiceCollectionExtensions` 注册 `VoiceAssistant` + `VoiceAssistantRuntimeInfo`，`VoiceAssistantHostedLifecycle` 直接使用 `VoiceAssistantRuntimeInfo` 记录启停日志与状态。删除与 `Hosting` 改造在同一 Phase 完成（解决 C-6）。

### 7.2 公开 API 精确变更与 Breaking 清单（ADR-02 / 03 / 04）

| 类别 | 精确类型 / 成员 | 处置 | 同步适配方 |
|---|---|---|---|
| **完全保留** | `VoiceAssistant`（全部属性、方法与 **10 个公开事件**）；`VoiceAssistantBuilder`（除 `BuildWithCompositionInfo` 外全部 14 个公开方法）；`AssistantCompositionException` 及 `VBX-COMP-*`；`Api/Events/*`；`Api/Playback/*`；`Api/State/AssistantState`；`RecognitionAudioRecordingService`；`Hosting` 3 个 `IServiceCollection` 扩展方法 | **100% 兼容** | 无需改动 |
| **Breaking 替换（ADR-03 方案 3A）** | 删除 `VoiceAssistantBuilder.BuildWithCompositionInfo()`、`VoiceAssistantDiagnostics`、`VoiceAssistantRuntimeLifecycleSnapshot`、`VoiceAssistantTurnSnapshot`、`VoiceAssistantModuleHealthSnapshot`；替换为极简只读 `VoiceAssistantRuntimeInfo`（`LifecycleState` / `TurnState` / `WakeMode`） | 精简替换 | 同期更新 `Hosting/VoiceAssistantServiceCollectionExtensions.cs` 与 `VoiceAssistantHostedLifecycle.cs` |
| **Breaking 功能删除（ADR-03）** | `SpeakerScoringOptions`：`CohortPath`、`CohortTopK`、`AsNormWeight`、`AsNormTargetZ`、`AsNormScale`、`AsNormMaxAdjustment` | 主动功能删除 | 无生产/Demo/Benchmark 调用方 |
| **Breaking 功能删除（ADR-03）** | `VoiceAssistantSpeakerOptions`：`PrefixHighConfidenceEnabled`、`PrefixHighConfidenceMs` | 主动功能删除 | 无生产/Demo/Benchmark 调用方 |
| **新增稳定 `public` 共享契约（ADR-02 方案 2C）** | `SpeakerCaptureDescriptor`、`SpeakerCaptureFrame`、`SpeakerCaptureFrameFactory`、`SpeakerProfileStore`、`OwnerSpeakerProfile`、`OwnerSpeakerProfileVariant`、`OwnerSpeakerProfileQuality`、`SpeakerProfileProvider`、`SpeakerPrototypeBank`、`SpeakerPrototype`、`SpeakerPurposeBank`、`SpeakerWindowQuality`、`SpeakerWindowQualityEvaluator`、`SpeakerEmbeddingMath`、`VoiceAssistantSpeakerOptions.ResolveProfilePath()` | 由 `internal` 升为稳定 `public`（替代 IVT） | 供 `VoiceBox.Assistant.SpeakerEnrollment` 直接调用 |
| **Breaking 程序集迁移（ADR-02 方案 2C）** | `SpeakerEnrollmentCoordinator`、`SpeakerEnrollmentOptions`、`ISpeakerEnrollmentPacer`、`ISpeakerEnrollmentStimulusPlayer`、2 个注册异常、8 个注册模型 | 迁出至 `VoiceBox.Assistant.SpeakerEnrollment` | 同期更新 `VoiceAssistantDemo` 项目引用与 `using` |

### 7.3 全部 55 个接口逐项处置清单（解决 U-5）

| 处置 | 数量 | 精确接口清单与理由 |
|---|---:|---|
| **保留（多态核心 / 跨模块窄端口 / Benchmark 注入缝）** | **21** | **AudioFrontend (3)**：`IAssistantAudioFrontend`（Duplex/Split 2 实现）、`IAssistantAudioOutput`（Duplex/Split 2 实现）、`IProcessedCaptureSource`（2 实现）<br>**TurnBoundary (1)**：`ISpeechTimelineLocator`（NearEnd vs Standalone 2 实现）<br>**Recognition (3)**：`IRecognitionProviderAdapter`（ACL 防腐蚀）、`IRecognitionPreviewSink`（EO-20 跨模块解耦）、`IRecognitionAudioFeeder`（数据面窄喂数口）<br>**Playback (3)**：`ISpeechSynthesizer`（ACL 防腐蚀）、`IPlaybackStartedSink`（Playback→Control 解耦）、`IScheduledSpeechSink`（Playback→EchoGuard 解耦）<br>**BargeIn (6)**：`INearEndTriggerStrategy`（Acoustic/Speaker 2 实现）、`IPlaybackBargeInDetector`、`IPlaybackBargeInDetectorFactory`（Benchmark 注入缝）、`IRenderDelayEstimator`（测试/算法替换）、`IActiveNearEndConversationView`（数据面只读视图）、`IPlaybackDuckingControl`（BargeIn→Playback 窄口）<br>**Speaker (1)**：`ISpeakerEvidenceProvider`（整合精简为 `ISpeakerVerifier`，供 Wakeup/BargeIn/VadGate/Benchmark 复用）<br>**Runtime (2)**：`ITurnStateView`（`TurnView` 音频线程无锁只读视图）、`IRuntimeTaskTracker`（模块登记受监管任务）<br>**Diagnostics/Benchmark (2)**：`ICapturePositionView`、`IInterruptionAdmissionProgressView`（Benchmark 评测缝） |
| **迁出至 `SpeakerEnrollment`** | **2** | `ISpeakerEnrollmentPacer`、`ISpeakerEnrollmentStimulusPlayer` |
| **删除（纯转发套壳 / 死接口 / 过度切片 / 随旧控制面淘汰）** | **32** | **AudioFrontend (5)**：`IRenderReferenceSource`（空继承 0 调用）、`IAssistantAudioInput`、`IDuplexAudioFrameSource`、`IProcessedCaptureFrameSink`、`ISpeakerCaptureFrameSink`（随 `AudioCapturePipeline` 直调消除）<br>**TurnBoundary (1)**：`ITurnBoundarySource`（0 Fake 封装）<br>**Recognition (3)**：`IRecognitionCaptureOwner`、`IRecognitionSessionControl`（0 Fake 且重复 3/7 方法）、`IRecognitionAudioSnapshot`（识别产物随 `RecognitionCompleted` 直接回传）<br>**Playback (3)**：`IBoundedPlaybackQueue`、`IPlaybackDeviceControl`、`ISpeechPlaybackRequestExecutor`（全为 `IAssistantAudioOutput` 1:1 转发壳）<br>**Wakeup (1)**：`IWakeupModule`（0 Fake，套壳 `WakeupSessionGate`）<br>**Speaker (5)**：`ISpeakerModule`、`ISpeakerModuleFactory`、`ISpeakerVerificationState`、`ISpeakerWindowSelectionStrategy`、`IVadSpeakerGateHost`<br>**BargeIn (7)**：`IActiveNearEndDecisionSource`（仅被 `IPlaybackBargeInDetector` 继承）、`IActiveNearEndSignalSink`、`IBargeInValidationTurnView`、`ICandidatePreRollSource`、`INearEndConfirmationStore`、`INearEndRecognitionAudioSink`、`IValidationPreRollSource`<br>**Runtime (7)**：`IPlaybackStartupGuardView`、`IRuntimeLivenessView`、`IAssistantControlIngressReader`、`IAssistantControlLoopHandler`、`ICommittedTurnObserver`、`IRecognitionSignalPublisher`、`IAssistantEffectExecutor` |
| **总计** | **55** | **21 保留 + 2 迁出 + 32 删除 = 55（100% 覆盖）** |

---

## 8. 全量锁清单与 4 级锁顺序（解决 C-2 / C-3）

基于对现网 **45 个文件 / 346 处 `lock` 语句 + 6 个 `SemaphoreSlim`** 的全量扫描，逐一归类如下（任何新增嵌套锁必须登记本表并通过锁序并发测试）：

### 8.1 随重构直接删除的锁（11 个文件）
`BargeInDecisionJournal`（`_triggerSourceLock`、`_decisionLock`）、`BargeInValidationTurnOwner._lock`、`DeferredRecognitionLedger._lock`、`TurnContextStore._lock`、`OperationCorrelationGate._lock`、`WakeupAudioBuffer._lock`、`SpeakerVerificationState._lock`（并入 `VadSpeakerGate`）、`AssistantRuntimeSubscriptionOwner._lock`（并入 `AssistantLifecycle`）、`AssistantFaultConverger._lifecycleLock`（归属 `AssistantLifecycle`）、`SpeakerEnrollmentSegmentCollector._lock`（迁出至 `SpeakerEnrollment`）。

### 8.2 保留同步原语完整分级表（34 个文件，零遗漏）

| 层级与类别 | 锁 / 信号量对象 | 所属文件 | 持有期间允许的操作与严禁事项 |
|---|---|---|---|
| **Level 1（生命周期锁）** | `_lifecycleLock` | `AssistantLifecycle` | 仅保护 7 态转换与 `_stopTask` 读写；严禁持锁执行启停/回调/等待。 |
| | `_lock` | `TaskSupervisor` | 仅保护活跃任务字典增删与快照。 |
| **Level 2（操作顺序门）** | `_feedGate` | `NearEndCapturePipeline` | 串行化 ASR 补喂、backlog 补发与句末排空；可按序进入 `NearEndState._lock` 或（释放后）`RecognitionPipeline._lock → RecognitionSession._lock`；严禁重入或持门执行停播/声纹评估。 |
| | `_playbackGate` | `NearEndActions` | 串行化近端降音/恢复与单调序号；恒在 `NearEndState._lock` 与 `_feedGate` 释放后获取；仅允许向下进入 `SpeechPlaybackCoordinator._gate`（Level 3）。 |
| | `_speakerEvaluationGate` | `SpeakerNearEndTrigger` | **非阻塞操作顺序门**（串行化声纹缓存查询/异步排队的读取与两段回写；**绝不**在门内同步执行 ONNX 推理）；允许按序进入 `NearEndState._lock` 与 `Speaker` 内部 Level 3 短锁；严禁嵌套在 `_feedGate` 内。 |
| **Level 3（模块状态锁）** | `_lock` | `NearEndState` | 近端全部 5 个子状态机唯一状态锁；锁外经 `NearEndCleanupIntents` 值类型执行取消/定时器释放/降音恢复。 |
| | `_sync` | `RenderAwarePlaybackBargeInDetector` | 保护重采样器、延迟追踪与 DTD 观测状态；不进入任何其他模块锁。 |
| | `_lock` | `SpeechCandidateOwner`、`PlaybackTextEchoGuard` | 各自独立的内存短锁，不调用外部对象。 |
| | `_lock` → `RecognitionSession._lock`（+ `SemaphoreSlim:_audioWakeup`） | `RecognitionPipeline` → `RecognitionSession` | 严格 `Pipeline._lock` (3a) 先于 `Session._lock` (3b)；仅 `Session._lock` 可在 EO-20 预览路径向下进入 Level 4 `EventPublisher._queueLock`；所有 ASR Provider 调用恒在全锁之外。 |
| | `_gate`（+ `SemaphoreSlim:_availableItems/_availableSlots`） | `SpeechPlaybackCoordinator` | 保护播放队列与 owner 停播栅栏；`ClearQueue()` 与 `Cancellation.Cancel()` 恒在释放 `_gate` 后执行。 |
| | `_operationLock` | `ResponseCoordinator` | 仅保护当前 `ResponseOperation` 槽读写；`Cancel()` 在锁外执行。 |
| | `_lock` / `_stateLock` | `WakeupGate`、`WakeupDetectorAdapter` | 状态短锁，不与 `_providerGate` 同时持有。 |
| | `_lock` / `_stateLock` / `_deadlineLock` / `_candidateLock` | `SpeakerAudioTimelineBuffer`、`SpeakerEvidenceCache`、`SpeakerInferenceScheduler`（+ `SemaphoreSlim:_available`）、`SpeakerSpeechPrefetchGate`、`RecentOwnerMatchState`、`SpeakerCompetitorBank`、`SpeakerCompetitorTracker`、`VadSpeakerGate`、`SpeakerDiagnostics` | 各 Speaker 子组件私有短锁；`Scheduler._lock` 可向内调 `Cache._lock`；`SpeakerDiagnostics._candidateLock` 仅在 `LogLevel.Debug` 开启时获取。 |
| | `_lock` / `_wakeupReplayLock` | `ProcessedSpeechTimelineLocator`、`SpeechBoundaryIngress`、`AudioResamplerPool`、`AecMetricsSampler`、`RecognitionAudioRecordingService`（per-recording） | 独立局部短锁，无跨模块嵌套。 |
| **Level 4（叶锁）** | `_queueLock`、`_progressLock`（+ `SemaphoreSlim:_available`） | `EventPublisher` | 仅 O(1) FIFO 入队/出队与进度 TCS 交换；零外调、零用户回调。 |
| | `_lock`、`_changeLock`（+ `SemaphoreSlim:_available/_completionSlots/_lifecycleSlots/_slots`） | `ControlMailbox`、`ControlOperationRegistry`、`TurnView`、`BoundedMpscQueue` | 仅控制面队列与挂起 TCS 登记；零外调。 |
| | `_lock` | `VoiceAssistantBenchmarkProbe` | 仅被动评测快照记录。 |
| **独立类别：外部 Provider 串行门（非状态锁）** | `SemaphoreSlim:_providerGate` | `WakeupDetectorAdapter` | **专用于串行化外部 `IWakeupService` 调用**；恒在所有 Level 1–4 状态锁释放后获取，并通过 `_providerThreadId` 支持同步 `OnWakeup` 回调重入而不自锁。 |

> **统一原则**：所有 Level 1–4 状态锁内严禁 `await`、文件/网络 I/O、用户委托、日志 Provider 或同步调用外部音视频/AI Provider。

---

## 9. 新建精简测试策略与 `AecChallenge.Benchmark` 完整契约（解决 P0-1 / C-7）

### 9.1 解决方案清理与重建精简行为单测（无反射/IL 警察）

- **现状确认**：`src/Assistant/Test/VoiceBox.Assistant.Tests` 与 3 个 `Conversation.*.Tests` 已在 `commit a6150d1` 有意删除，**不恢复任何旧测试与 16 份反射/IL 契约测试**。
- **Phase 0 立即修复解决方案**：从 `src/Assistant/VoiceBox.Assistant.slnx:42-45` 删除 4 个已不存在项目的引用（`VoiceBox.All.slnx` 已不含此 4 项），确保 `dotnet build src/Assistant/VoiceBox.Assistant.slnx` 零报错。
- **实施阶段新建精简测试项目** `src/Assistant/Test/VoiceBox.Assistant.Tests`（按阶段增量补齐，只测真实行为不变量，绝不引入自定义 IL 反汇编器或私有字段反射）：
  1. **事件全序（EO-01..EO-21）**：覆盖完整问答链、R7 首可见增量栅栏、EO-13（`Accepted ≺ StateChanged`）、EO-14（`Rejected` 恢复）、EO-20（`UserSpeaking ≺ UserSpoke`）、EO-21（打断接受后才放行预览）、后台响应等待 Idle 且不抢跑 `AssistantText`。
  2. **生命周期与故障收敛**：7 态转换、`Stop-during-Start`、`StopAsync` 幂等、启动失败逆序回滚、`Dispose` 并发 `Stop`、借用 Provider 不被 Dispose、发布线程故障自报 `Faulted` + 锁存控制面、订阅者抛异常隔离。
  3. **控制面与数据面竞态**：26 种消息迁移单测（方案 1A 下零 Mock 毫秒级验证）、`speech-end-vs-asr-start` 顺序（验证 bootstrap 永不落后于 live）、`response-complete-vs-barge-in`、SingleTalk `ParkedRecognition` 匹配/拒绝、BargeIn KWS 开启/关闭与声纹授权/拒绝、`_lastQuery` 与 `SpeechAudioReady` 0→1 合并压力测试、Critical 通道溢出终态收敛。
  4. **程序集依赖边界（仅 3 条真实红线测试）**：`VoiceBox.Assistant` 不引用 `Conversation`/`Mcp`/`VoiceBox.APM.WebRtc`/`IAudioServiceManager`、`IServiceProvider` 仅限于 `Hosting`、缺失/冲突组合在 `Build()` 阶段确定性抛 `VBX-COMP-*` 且不启动任何设备。

### 9.2 `VoiceBox.Assistant.AecChallenge.Benchmark` 完整契约（解决 C-7）

经全量扫描 `AecChallenge.Benchmark`，新架构必须完整保留以下 **全部评测缝隙** 并修复校验口径：
1. **`VoiceAssistantBuilder.BuildForBenchmark`**：
   - 签名：`internal VoiceAssistant BuildForBenchmark(TimeProvider timeProvider, VoiceAssistantBenchmarkProbe benchmarkProbe, ILogger<VoiceAssistant>? logger = null, IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null, SpeakerPurposeSet? speakerPurposesOverride = null)`。
   - **修复现网校验口径偏差（C-7）**：若传入 `speakerPurposesOverride`（如 `EndToEndEvaluator.cs:218` 的 `SingleTalk: false`），**使用覆盖后的 `SpeakerPurposeSet` 执行 `ValidateSpeakerGeometry`**，而非用默认 options 校验后再拿另一套 purposes 装配！
2. **`VoiceAssistantBenchmarkProbe` 全部 9 项 API 保持完整可用**：
   - `AttachCapturePosition(ICapturePositionView)`
   - `AttachInterruptionAdmissionView(IInterruptionAdmissionProgressView)`（挂在 `ControlOperationRegistry` 上）
   - `InterruptionAdmissionsSettled`（`BargeInCorpusEvaluator.cs:401`、`EndToEndEvaluator.cs:737,743` 依赖）
   - `ObserveControlTrace(stage, turnId, operationId, detail)` + `GetControlTrace()` → `ControlTraceEntry[]`（`EndToEndEvaluator.cs:617` 依赖，新控制面保留等价轨迹锚点）
   - `Observe(...)` + `GetSnapshot()` → `VoiceAssistantBenchmarkSnapshot`
   - `ObserveControlPlaneProgress(ActiveNearEndDiagnosticSnapshot, AssistantState, bool)`（`SelfChecks.cs:56` 依赖）
   - `ObserveTurnTransition(...)`（替代原 `ObserveKernelDecision`）

---

## 10. 463 文件总账核对表（解决 U-4 / U-6，100% 精确自洽）

> 说明：基线为仓库 `HEAD` 精确扫描值（**463 文件 / 39,970 物理行**）；目标文件数为按 §3.2 / §7.3 逐项汇总的**精确算术合计**（参考估算，不作硬性 LOC 考核指标）。

| 区域 | 现状文件 | 现状物理行 | 目标文件 | 核心文件去向说明（消除一切未交代的承态类） |
|---|---:|---:|---:|---|
| `(root)` (`VoiceAssistant.cs`) | 1 | 129 | **1** | 保留唯一公开门面 |
| `Api` | 26 | 826 | **26** | 文件数不变；删 Cohort 6 属性与 Prefix 2 属性（ADR-03） |
| `Composition` | 19 | 1,771 | **3** | 留 Builder / Validator / CompositionException；删 Graph / Plan / Factory / Ownership / InstalledModules / Services 等 16 文件 |
| `Hosting` | 10 | 385 | **5** | 留 Extensions / ValidateOnStart / HostedLifecycle / Telemetry / `VoiceAssistantRuntimeInfo`；删伪 Diagnostics + 3 个 5 行 Snapshot + EventIds 合并 |
| `Diagnostics` | 10 | 587 | **8** | 留 AecMetricsSampler / RecognitionAudioRecordingService / BenchmarkProbe(6)；删 `AcousticProcessingDiagnosticsAdapter` + `AcousticProcessingMetricsSnapshot` |
| `Kernel` + `Runtime` | 33 + 71 = **104** | 1,181 + 7,687 = **8,868** | **18** | Control(11: Mailbox, Message, Result, OperationRegistry, ActiveTurn/TurnState, TurnView, TurnReducer, TurnCoordinator, InputGate, BoundedMpscQueue, CorrelatedObservationQueue) + Lifecycle(5: AssistantLifecycle, TaskSupervisor, FaultConverger, RuntimeRunScope, AssistantRuntimeEventIds) + Publishing(1: EventPublisher) + Pipelines(1: AudioCapturePipeline)。**全部旧 19 Effect、EffectRunner、TurnCommitter、5 Handler、TurnContextStore、OperationCorrelationGate、AssistantRuntime、4 个旧管线/路由均已明确归宿或淘汰** |
| `Modules/AudioFrontend` | 14 | 635 | **9** | 删 `IRenderReferenceSource`、`IAssistantAudioInput`、`IDuplexAudioFrameSource`、`IProcessedCaptureFrameSink`、`ISpeakerCaptureFrameSink` |
| `Modules/TurnBoundary` | 13 | 529 | **4** | 留 `ISpeechTimelineLocator`、`ProcessedSpeechTimelineLocator`、`SpeechBoundaryIngress`、`SpeechCandidateOwner`（从 BargeIn 归位）；删 `VadTurnBoundaryAdapter`、`ITurnBoundarySource` 及 7 个错放微模型 |
| `Modules/Recognition` | 17 | 2,435 | **9** | 拆解 `RecognitionModule` 为 `RecognitionPipeline` + `RecognitionSession`（保留双段优先队列）；留 3 接口 + Adapter + Normalizer + Outcome + TranscriptSnapshot；删 TurnOwner / CaptureState / 3 冗余接口等 |
| `Modules/Response` | 5 | 666 | **4** | 留 `ResponseCoordinator`（吸收 EffectHandler，自管 CTS）、`ConversationResponseAdapter`（保留！）、`ConversationBackgroundBridge`（吸收 BackgroundResponsePlayback）、`ResponseOperationOutcomeKind`；删 2 行 `ResponseTurnResult` |
| `Modules/Playback` | 23 | 1,622 | **16** | 删 `PlaybackModule`、`PlaybackInterruptionController`、`BoundedPlaybackQueueAdapter`、`IBoundedPlaybackQueue`、`IPlaybackDeviceControl`、`ISpeechPlaybackRequestExecutor` + 1 冗余模型；留 `SpeechPlaybackCoordinator` + `TtsPlaybackPump` + 全套切句/写入/排空/保护 |
| `Modules/Wakeup` | 17 | 1,324 | **9** | 留 `WakeupGate`、`WakeupDetectorAdapter`、`WakeupPreRollTimeline`、`WakeupSpeakerAuthorization` + 5 模型；删 `WakeupModuleFactory/Module/IWakeupModule`、`WakeupAudioBuffer`、`WakeupObservationQueue`、`WakeupInterruptDecision`、`WakeupTimeoutDecision`、扩展类 |
| `Realtime` | 8 | 1,252 | **2** | 留 `AudioResamplerPool`、`CaptureTimelineReservoir`；其余 5 个 RenderAware 专用 Timeline 类归位 `Modules/BargeIn/RenderAware/`，`AudioFrameRouter` 并入 `AudioCapturePipeline` |
| `Modules/BargeIn` | 91 | 9,354 | **49** | RenderAware(22: 原17 + 归位5 + `PostAecObservationAligner` + `ConsensusAccumulator` - 死模型2) + NearEnd(13: 保留5子状态机+Pipeline+Monitor+2Trigger+State+Actions+Log+接口，删7套壳+`NearEndEffect`) + 顶层(3: EchoGuard, OutcomeFilter, Accumulator) + Contracts/Models(11)；`SpeechCandidateOwner` 移至 TurnBoundary；删 `BargeInDataPlaneController` / `ValidationTurnOwner` / `ConfirmedBargeInApplier` / `DecisionJournal` / `DiagnosticsCoordinator` / `BargeInConfirmationPolicy` |
| `Modules/Speaker` | 105 | 9,587 | **40** | 迁出 Enrollment 24 文件至 `SpeakerEnrollment`（精简为 ~15 文件，经 §2 稳定 `public` 契约零 IVT 共享）；删 Cohort(3)、Prefix(2)、6 套壳与策略微类、~30 个内部微 DTO；留 Timeline(2)、Inference(3)、Scoring(9)、Profiles(1)、Diagnostics(1)、Verifier/VadGate/接口(3)、Models(~18) |
| **`VoiceBox.Assistant` 精确合计** | **463** | **39,970** | **203** | **算术校验：1+26+3+5+8+18+9+4+9+4+16+9+2+49+40 = 203（100% 精确一致！）**；另独立 `VoiceBox.Assistant.SpeakerEnrollment` ~15 文件 |

---

## 11. 分阶段实施计划与每阶段可构建验收门禁（解决 P0-1 / C-6 / 附录 A）

每个阶段保证 **独立可编译、无断链、不留双轨与兼容开关**；验收命令在当前仓库 `HEAD` 上均可直接执行：

### Phase 0：恢复构建基线 + 独立修复 7 个已核实现网 Bug（低风险热身提交）
1. **清理 `VoiceBox.Assistant.slnx:42-45`**：移除 4 个已删除测试项目引用，确认 `dotnet build src/Assistant/VoiceBox.Assistant.slnx` 零报错。
2. **独立修复红队已核实的 7 个现网 Bug**（不混入大架构重构，清晰可回溯）：
   - `Kernel/TurnKernel.cs:451-466`：修正 EO-13 顺序（先 `BargeInValidation(Accepted)` 后 `StateChanged(→Listening)`）及清零 `InterruptedTurnId`。
   - `AssistantRuntimeLifecycle.cs:154-157`：消除对 `recognition.audio-feed-pump` 的重复 `Track`。
   - `RecognitionModule.cs:102,376`：消除重复 `ActivateSessionAudio`。
   - `SpeakerEnrollmentCheckpoint.cs:30-35`：修复 `ResetDoubleTalkForRebuild` 误清 `CleanConfirmation*` 的 Bug。
   - `ResponseTurnResources.cs:44-53`：消除重复赋值与泄漏路径及孤立注释。
   - `RenderReferencePipeline.cs` + `NearEndDataPlane.cs`：传入预计算的 `in BargeInDecision` 与单次解析的 `RenderDelayHint`，消除每帧双倍扫描与双倍新鲜度计算。
3. **验收门禁**：`dotnet build src/Assistant/VoiceBox.Assistant.slnx` 全绿 + `AecChallenge.Benchmark` 自检通过。

### Phase 1：新建精简行为测试项目 + 落地 ADR-03 功能删除与 `Hosting` 同步改造
1. 新建精简测试项目 `src/Assistant/Test/VoiceBox.Assistant.Tests`（加入 `VoiceBox.Assistant.slnx`），首批建立 3 条红线依赖测试 + 组合快速失败测试 + EO 事件顺序与生命周期基线行为测试。
2. **同步落地 ADR-03（方案 3A）**（解决 C-6，保证单阶段可构建）：
   - 删除 `BuildWithCompositionInfo()`、`CapabilityGraphHash` SHA-256、伪 `"Ready"` `Modules` 字典与 3 个 5 行 Snapshot，将 `VoiceAssistantDiagnostics` 瘦身为只读 `VoiceAssistantRuntimeInfo`（`LifecycleState` / `TurnState` / `WakeMode`），**同期完成 `Hosting` 改造**。
   - 主动功能删除 Cohort/AS-Norm（`SpeakerCohortStore`/`SpeakerCohort` + 6 配置属性）与 `PrefixHighConfidenceEnabled/Ms`（+ 2 模型与评估分支）。
   - 删除全仓已核实的真正死码（`InputGateChanged`/`SetInputGateEffect`、`IRenderReferenceSource`、`TimelineRequirement`、死 `RenderAware`/Speaker/Wakeup/Response 字段）。
3. **验收门禁**：`dotnet test src/Assistant/VoiceBox.Assistant.slnx` 全绿 + `VoiceAssistantDemo` 编译通过 + `AecChallenge.Benchmark` 自检通过。

### Phase 2：独立 `SpeakerEnrollment`（ADR-02 方案 2C，零 IVT）+ 瘦身 `Modules/Speaker`
1. 新建 `VoiceBox.Assistant.SpeakerEnrollment` 接入 `.slnx`（单向引用 `VoiceBox.Assistant`，零 IVT）；将 §2 所列稳定共享的 Profile 存储、Identity Tap 描述与纯质量/向量工具升为 `public`；迁出离线注册与 `SpeakerProfileBuilder`，删除死 `nearEndDetector` 构造器与选项，同步更新 `VoiceAssistantDemo`。
2. 重构在线 `Modules/Speaker`（全部运行时内部实现保持 `internal`）：去 `SpeakerModule*`/State 套壳、修复 C-1 `_lastQuery` 跨线程写（音频线程停调 `Reset` + 锁内不可变快照）、落地 `SpeakerScoringBackend` 单点打分、去 `SpeakerAudioTimelineBuffer` 3× 重复压紧循环并拆出 `NearEndQualityRing`、去重选项校验、守卫 `SpeakerDiagnostics` 锁、精简 `Models/`。
3. **验收门禁**：新建 Speaker 行为单测（单点打分、压紧语音、SingleTalk 延后拒绝、`_lastQuery` 并发）+ `dotnet test` + Demo + Benchmark 全绿。

### Phase 3：治理 `Modules/BargeIn` 锁乒乓 + 精简 `Wakeup` & 单一 `AudioCapturePipeline`
1. 5 个 RenderAware 类从 `Realtime/Timeline/` 归位 `Modules/BargeIn/RenderAware/`，抽 `ConsensusAccumulator` 与 `PostAecObservationAligner`。
2. `NearEnd` 保留 5 个清晰子状态机，删除 7 个套壳与 `NearEndEffect` 堆分配，收敛 `NearEndState` 粗粒度步进（单帧 12→1–2 锁），清理 `BargeInDetector` 不可达 `speakingSettings` 逻辑并归位 `SpeechCandidateOwner` 至 `TurnBoundary`。
3. `Modules/Wakeup` 去 `WakeupModule*` 套壳与 `WakeupAudioBuffer` 冗余内锁。
4. 合并 4 个采集路由/管线为单一 `Runtime/Pipelines/AudioCapturePipeline`，`SpeechBoundaryIngress` 直连 `IVoiceActivityDetectService`（去 `VadTurnBoundaryAdapter`、`AcousticProcessingDiagnosticsAdapter`）。
5. **验收门禁**：新建 BargeIn/NearEnd/Wakeup 行为单测 + 锁序压测 + `AecChallenge.Benchmark` 端到端评测对比基线无退化。

### Phase 4：重构 `Modules/Recognition`、`Playback`、`Response`
1. `Playback`：去 `PlaybackModule` / `PlaybackInterruptionController` / `BoundedPlaybackQueueAdapter` 等 6 个套壳，由 `SpeechPlaybackCoordinator` 直连 `IAssistantAudioOutput`（停播 6→2 跳）。
2. `Recognition`：拆为 `RecognitionPipeline` + `RecognitionSession`（保留 bootstrap 优先双段队列，删外层 2 冗余队列与 `TurnOwner`/`CaptureState`/`IRecognitionSessionControl`，统一 `TeardownSessionAsync`）。
3. `Response`：合并为 `ResponseCoordinator`（独占 `ResponseOperation` CTS）+ `ConversationResponseAdapter` + `ConversationBackgroundBridge`（修复后台文本抢跑）。
4. **验收门禁**：新建识别（含 `speech-end-vs-asr-start` 顺序）/ 播放（owner-scoped 停播栅栏与必恢复降音）/ 回复（R7 栅栏与后台消息顺序）行为单测 + `dotnet test` 全绿。

### Phase 5：控制面与组合根一次性切换 + 文档收官
1. 落地 `EventPublisher`（含 `TerminalFaultLatch` 故障测试、EO-20、R7）、`AssistantLifecycle` + `TaskSupervisor` + `FaultConverger`（补齐 Stop-during-Start/回滚/Dispose 并发测试）。
2. 按 ADR-01（方案 1A）一次性切换控制面：`ControlMailbox` + `ControlMessage` + `TurnState` + `TurnView` + 极简纯 `TurnReducer` + `TurnCoordinator`，完整覆盖 26 种信号映射（为 `TurnReducer` 补齐全部 26 种消息无 Mock 确定性单测），同步删除旧 `TurnKernel` / 19 Effect / `EffectRunner` / `TurnCommitter` / 5 Handler / `TurnContextStore` / `OperationCorrelationGate` / 7 层组装壳 / `AssistantRuntime`，并按 C-7 更新 `BuildForBenchmark` 与全部 Probe 挂点。
3. 重写 `docs/voicebox-assistant-architecture.md` 对齐最终代码，归档删除本评审过渡文档。
4. **验收门禁**：`dotnet test src/Assistant/VoiceBox.Assistant.slnx`（全套新建行为单测 + `TurnReducer` 全覆盖单测 + 锁序与并发压力测试）+ `AecChallenge.Benchmark` 全场景评测 + `VoiceAssistantDemo` 编译实测 **100% 通过**。
