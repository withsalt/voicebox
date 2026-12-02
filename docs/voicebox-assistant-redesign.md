# VoiceBox.Assistant 架构重构设计文档（v2.2）

> **文档状态**：待评审（Design Review） — 尚未修改任何生产或测试代码
> **v2.2 修订说明**：
> - 完整保留顶层按业务模块划分（`Modules/*`）的清晰结构与合理子职责切分，避免制造巨型 `TurnCoordinator` / `NearEndCoreState`；
> - 将贯穿整个运行时生命周期的音频采集链路统一融合为单一的 `Runtime/Pipelines/AudioCapturePipeline`（合并原 `AudioFrameRouter` + `CaptureConversationPipeline` + `RenderReferencePipeline` + `SpeakerCapturePipeline`），让音频帧全生命周期流向一目了然；VAD 边界事件与接收纪元仍留在 `Modules/TurnBoundary/SpeechBoundaryIngress`。
> **前序审计基线**：当前 `VoiceBox.Assistant` 含 **463 个 `.cs` 文件 / 39,970 物理行（35,274 非空行） / 55 个接口（40 个单实现）**；`Architecture/` 契约测试含 **16 个文件 / 5,774 物理行**。

---

## 1. 已拍板架构决策（ADR）与设计尺度

### 1.1 四项核心决策

| ADR | 决策内容 | 直接收益 |
|---|---|---|
| **ADR-01：控制面 Actor 化** | 彻底淘汰“纯函数 `TurnKernel` + 12 处分裂可变 Owner + 四阶段 Observe/Commit/Revalidate/Compensate 契约 + `TurnCommitter` + `AssistantEffectRunner`”，改为**单专用线程全权状态机 Actor**：`ControlMailbox` + `TurnCoordinator` 直接持有唯一权威 `ActiveTurn`。 | 消除分裂状态与分布式事务式仪式；正常回合控制面跳数从 ~110 跳 / 9 次往返压至 ~30 跳 / 4–5 次；打断从“3 连同步假 Commit + 第 4 次注定失败清理 Commit”简化为 1 次原子迁移。 |
| **ADR-02：离线声纹注册独立成项目** | 将 `Modules/Speaker/Enrollment`（24 文件 / 1,655 非空行）抽离为独立项目 `src/Assistant/VoiceBox.Assistant.SpeakerEnrollment`，同步删除其零调用的 `nearEndDetector` 死耦合。 | `VoiceBox.Assistant` 回归纯粹的在线语音交互运行时，斩断 Enrollment 对 `BargeIn.RenderAware` 的反向连线。 |
| **ADR-03：直接删除 3 个休眠 / 仅契约测试消费的功能** | ① 删除伪 `"Ready"` `VoiceAssistantDiagnostics` + `CapabilityGraphHash` SHA-256 + `BuildWithCompositionInfo()`；② 删除 AS-Norm `SpeakerCohortStore` / `SpeakerCohort` 及 6 个配置属性；③ 删除 `PrefixHighConfidenceEnabled` 路径及相关配置/模型。 | 消除无生产调用的死配置、死持久化与伪监控代码。 |
| **ADR-04：公共 API 兼容红线** | 严格保持 `VoiceAssistant.CreateBuilder()...Build()` 主构造链、`VoiceAssistant` 核心方法与全部 **10 个公开事件** 100% 兼容；允许清理仅契约测试调用的公开表面及 ADR-02/03 对应的公开类型与属性。 | 现有业务集成与 `VoiceAssistantDemo` 主流程无感平滑迁移。 |

### 1.2 “克制减法”原则（防钟摆摆过头）

减法的目的是**去冗余、去套壳、去假纯核**，而不是把合理的模块边界拍扁成大泥球：

- **保留顶层业务模块边界**：保留 `Api/`、`Composition/`、`Hosting/`、`Runtime/`、`Modules/`（8 个内聚能力模块）、`Realtime/`、`Diagnostics/` 七大顶层边界，一眼看清“运行时底座”与“领域能力模块”。
- **只删套壳，按生命周期与内聚边界合理聚合**：贯穿整个助手生命周期的音频采集管线天然只有一个，融合为单一 `AudioCapturePipeline`（~260 行，线性直观、零多态数组跳转）；同时**拒绝制造跨领域巨型上帝类**（不把模块内部业务策略塞进 `TurnCoordinator`，不把 `NearEnd` 的 5 个子状态机揉成一块巨石）。
- **目录只做“必要分层”**：删掉 `Modules/*` 下仅放 1 个文件的空壳目录（如 `Extensions/`、`Exceptions/`、`Adapters/`、`Contracts/` 泛滥），按实际体量保留 **0–4 个语义子目录**（小模块平铺即可，大模块如 `BargeIn` / `Speaker` 按子领域划分）。
- **5 条绝对架构红线不变**：
  1. `VoiceBox.Assistant` 只依赖 `Conversation.Abstractions`（不依赖具体会话/LLM/MCP/`VoiceBox.APM.WebRtc`/`IAudioServiceManager`），`IServiceProvider` 只出现在 `Hosting/`。
  2. 音频回调零堆分配、不阻塞、不做 I/O、不调用用户委托、不在锁内调用 Provider；Critical 邮箱溢出确定性收敛为终态故障。
  3. 缺失依赖或能力不兼容在 `Build()` 阶段确定性失败（保留 `VBX-COMP-*` 错误码），不静默降级、不提前启动设备。
  4. 在线声纹与离线注册严格共享 post-AEC / pre-DNR Identity Tap 与前端指纹；确认开启时未经当前窗口 Match 绝不降音、不停播。
  5. 全部对外公开事件由单发布线程严格遵守 **EO-01..EO-21** 全序（含 R7 栅栏、EO-20、EO-21，并修复现网 EO-13 与后台文本抢跑）。

---

## 2. 项目与程序集拓扑

```mermaid
flowchart LR
    Core["VoiceBox.Core"]
    AudioCommon["VoiceBox.Audio.Common"]
    Dtd["VoiceBox.DTD.RenderAware"]
    ConvAbs["VoiceBox.Assistant.Conversation.Abstractions"]

    Assistant["VoiceBox.Assistant (在线语音助手运行时)"]
    Enrollment["VoiceBox.Assistant.SpeakerEnrollment (新建: 离线声纹注册)"]
    Conv["VoiceBox.Assistant.Conversation"]
    Mcp["VoiceBox.Assistant.Conversation.Mcp"]
    Demo["VoiceAssistantDemo"]
    Tests["VoiceBox.Assistant.Tests"]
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

    Tests --> Assistant
    Tests --> Enrollment
    Tests --> Conv
    Bench --> Assistant
    Bench --> Conv
```

### `VoiceBox.Assistant.SpeakerEnrollment` 抽离方案
- 新建 `src/Assistant/VoiceBox.Assistant.SpeakerEnrollment/VoiceBox.Assistant.SpeakerEnrollment.csproj`（加入 `VoiceBox.Assistant.slnx` 与 `VoiceBox.All.slnx`）。
- 通过 `VoiceBox.Assistant` 配置 `<InternalsVisibleTo Include="VoiceBox.Assistant.SpeakerEnrollment" />` 实现单向复用（`VoiceAssistantSpeakerOptions`、`SpeakerCaptureDescriptor`、`SpeakerCaptureFrameFactory`、`SpeakerProfileStore`、`OwnerSpeakerProfile`、`SpeakerPrototypeBank`、`SpeakerEmbeddingMath`、`SpeakerWindowQualityEvaluator`），无循环依赖，无需多拆第 3 个共享小项目。
- 迁出同时清理：删除 0 调用的 `IPlaybackBargeInDetector? nearEndDetector` 9 参构造器及 ~200 行死分支；合并重复的 Clean/DoubleTalk Bank 构建与确认方法；修复 `SpeakerEnrollmentCheckpoint.ResetDoubleTalkForRebuild` 误清 `CleanConfirmationPassed` 的 Bug；删除 `SimilarityToBankMedoid` 等死字段；`SpeakerEmbeddingMath.cs` 留在 `VoiceBox.Assistant/Modules/Speaker/Scoring/`。

---

## 3. 新架构全景与模块化目录结构

### 3.1 总体架构图（清晰区分 Runtime 与 Modules）

```mermaid
flowchart TB
    Host["Host / Demo / DI (Hosting)"]
    Builder["Composition: VoiceAssistantBuilder + OptionsValidator"]
    Facade["VoiceAssistant (唯一对外门面)"]

    subgraph Runtime["Runtime (精简运行时底座)"]
        Lifecycle["Lifecycle: AssistantLifecycle + TaskSupervisor"]
        Mailbox["Control: ControlMailbox (Critical 0-alloc + Async)"]
        Coordinator["Control: TurnCoordinator (唯一 ActiveTurn 状态机)"]
        Publisher["Publishing: EventPublisher (单发布线程, EO-01..EO-21)"]
        Pipelines["Pipelines: AudioCapturePipeline (全生命周期唯一采集管线)"]
    end

    subgraph Modules["Modules (8 个独立内聚的领域能力模块)"]
        Audio["AudioFrontend (Duplex / Split)"]
        Boundary["TurnBoundary (SpeechBoundaryIngress + SpeechCandidateGate)"]
        Recognition["Recognition (Pipeline + Session + StreamAsrAdapter)"]
        Response["Response (Coordinator + StreamAdapter + BackgroundBridge)"]
        Playback["Playback (Coordinator + TtsPump + Preroll/Drain)"]
        Wakeup["Wakeup (可选: WakeupGate + DetectorAdapter)"]
        Speaker["Speaker (可选: Verifier + VadGate + Timeline/Inference/Scoring)"]
        BargeIn["BargeIn (可选: NearEnd + RenderAware DTD + EchoGuard)"]
    end

    Host --> Builder --> Facade
    Facade --> Lifecycle
    Facade --> Publisher
    Facade --> Playback

    Audio --> Pipelines
    Pipelines -->|"Duplex: Identity Tap"| Speaker
    Pipelines -->|"Duplex: 单次 DTD + 1-2 锁"| BargeIn
    Pipelines -->|"Processed: KWS"| Wakeup
    Pipelines -->|"Processed: VAD"| Boundary
    Boundary -->|"起音/音频/句末 (0-alloc)"| Mailbox
    BargeIn -->|"BargeInAuthorized / SpeechEnded"| Mailbox
    Wakeup -->|"WakeupObserved"| Mailbox

    Mailbox --> Coordinator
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

### 3.2 保留清晰模块划分的物理目录结构

对比原目录：**七大顶层分区完全保留**，只是把每个目录里“套壳包装 + 假图/假计划 + 60 个微 DTO + 僵尸分支”清干净，让模块内部层次清晰、一目了然：

```text
src/Assistant/
├── VoiceBox.Assistant.SpeakerEnrollment/         # [独立项目] 离线声纹注册 (~15 文件 / ~1,100 LOC)
│   ├── SpeakerEnrollmentCoordinator.cs
│   ├── SpeakerEnrollmentCaptureSession.cs
│   ├── SpeakerEnrollmentSegmentCollector.cs
│   ├── SpeakerEnrollmentQualityEvaluator.cs
│   ├── SpeakerEnrollmentProfileAssembler.cs
│   ├── SpeakerProfileBuilder.cs
│   ├── SpeakerEnrollmentCheckpoint.cs
│   ├── SpeakerEnrollmentOptions.cs
│   ├── Contracts/                                # ISpeakerEnrollmentPacer, ISpeakerEnrollmentStimulusPlayer
│   ├── Exceptions/                               # SpeakerEnrollmentException, SpeakerEnrollmentSegmentException
│   └── Models/                                   # 公开注册进度/质量/结果模型
│
└── VoiceBox.Assistant/                           # [目标 ~210-235 文件 / ~22K-24.5K LOC]
    ├── VoiceAssistant.cs                         # 唯一公开门面（删除内部重复门面 AssistantRuntime）
    │
    ├── Api/                                      # [公开契约] 保持原结构与命名空间 100% 稳定
    │   ├── Configuration/                        # 10 个公开选项类（移除 Cohort 6 属性与 Prefix 2 属性）
    │   ├── Events/                               # 10 个公开 EventArgs + 枚举
    │   ├── Playback/                             # SpeechEnqueueResult, SpeechPlaybackQueuePosition
    │   └── State/                                # AssistantState
    │
    ├── Composition/                              # [组合根] 从 19 文件 7 层官僚链精简为 3 文件
    │   ├── VoiceAssistantBuilder.cs              # 唯一组合根：校验 + 一次性装配（删 CapabilityGraph/Plan/Factory 等）
    │   ├── VoiceAssistantOptionsValidator.cs     # 全局唯一配置与声纹几何校验器
    │   └── AssistantCompositionException.cs      # 保留全部 VBX-COMP-* 失败码
    │
    ├── Hosting/                                  # [宿主集成] 从 10 文件精简为 4 文件（删伪 Diagnostics 与 Hash）
    │   ├── VoiceAssistantServiceCollectionExtensions.cs
    │   ├── VoiceAssistantOptionsValidateOnStart.cs
    │   ├── VoiceAssistantHostedLifecycle.cs
    │   └── VoiceAssistantHostingTelemetry.cs     # ActivitySource + Meter + RuntimeTelemetryObserver
    │
    ├── Realtime/                                 # [跨模块共享的底层实时音频原语]
    │   ├── AudioResamplerPool.cs
    │   └── CaptureTimelineReservoir.cs
    │
    ├── Diagnostics/                              # [旁路诊断与离线评测]
    │   ├── Metrics/AecMetricsSampler.cs          # 直消费 IAcousticProcessingMetricsSource（删 1:1 拷贝适配器）
    │   ├── Recording/RecognitionAudioRecordingService.cs
    │   └── Benchmarking/                         # VoiceAssistantBenchmarkProbe + 最小快照（服务 AecChallenge.Benchmark）
    │
    ├── Runtime/                                  # [精简运行时底座: ~12 文件，职责分明，零上帝类]
    │   ├── Control/
    │   │   ├── ControlMailbox.cs                 # Critical 0-alloc 环 + Async 有界通道 + 序号归并 + 溢出终态
    │   │   ├── ControlMessage.cs                 # 单一消息结构（取代 AssistantSignal/TurnSignal/ControlEnvelope/RuntimeCommand）
    │   │   ├── ControlResult.cs                  # 单一返回结构（取代 4 个相同 (bool, bool, long) 结构体）
    │   │   ├── ActiveTurn.cs                     # 控制线程独占的唯一权威回合对象
    │   │   ├── TurnCoordinator.cs                # 单线程 Actor 核心（~260L：只管回合主干迁移，领域策略留在 Modules）
    │   │   └── InputGate.cs
    │   ├── Lifecycle/
    │   │   ├── AssistantLifecycle.cs             # 合并启停状态机、固定拓扑启停/回滚、事件订阅与故障收敛（~220L）
    │   │   └── TaskSupervisor.cs                 # 后台任务统一监管与停机等待
    │   ├── Publishing/
    │   │   └── EventPublisher.cs                 # 单发布线程 + 泛型 SafeInvoke + Drain + R7 Barrier（~180L）
    │   └── Pipelines/
    │       └── AudioCapturePipeline.cs           # 贯穿全生命周期的唯一采集管线（合并 Router + CaptureConversation + RenderReference + SpeakerCapture，~260L）
    │
    └── Modules/                                  # [完整保留 8 大业务能力模块！模块内只留真实职责，砍掉一切套壳]
        │
        ├── AudioFrontend/                        # [~9 文件] 双工 / 分体音频抽象（删 IRenderReferenceSource 等冗余接口）
        │   ├── IAssistantAudioFrontend.cs
        │   ├── IAssistantAudioOutput.cs
        │   ├── DuplexAssistantAudioFrontend.cs
        │   ├── SplitAssistantAudioFrontend.cs
        │   ├── AssistantAudioFormat.cs
        │   ├── SpeakerCaptureDescriptor.cs
        │   ├── SpeakerCaptureFrame.cs
        │   └── SpeakerCaptureFrameFactory.cs
        │
        ├── TurnBoundary/                         # [~5 文件] VAD 语音边界与门槛门控（删 VadTurnBoundaryAdapter 及 7 个错放模型）
        │   ├── ISpeechTimelineLocator.cs         # 真实 2 实现接口：NearEndMonitor vs ProcessedSpeechTimelineLocator
        │   ├── ProcessedSpeechTimelineLocator.cs
        │   ├── SpeechBoundaryIngress.cs          # VAD 事件直连入口、接收纪元、唤醒回放纪元与音频暂存
        │   └── SpeechCandidateGate.cs            # 精简版 Idle 监听门槛 + Thinking 打断门槛（删死 Speaking 分支）
        │
        ├── Recognition/                          # [~8 文件] 流式识别引擎（拆解 1,153L 上帝类，删 TurnOwner/CaptureState 重复层）
        │   ├── IRecognitionProviderAdapter.cs
        │   ├── StreamRecognitionProviderAdapter.cs
        │   ├── RecognitionPipeline.cs            # 会话注册表、终态去重、统一 TeardownSessionAsync、音频泵
        │   ├── RecognitionSession.cs             # 4 队列合 1 有序缓冲、直通/排空互斥、EO-20 锁内预览
        │   ├── AsrTextNormalizer.cs
        │   └── RecognitionOutcome.cs
        │
        ├── Response/                             # [~4 文件] 会话消费与前台/后台桥接（合并 EffectHandler，消 4 方 CTS 乒乓）
        │   ├── ResponseCoordinator.cs            # 自管 ResponseOperation CTS + R7 栅栏 + 播放编排
        │   ├── ConversationStreamAdapter.cs      # 协议校验 + 前台边界信号
        │   └── ConversationBackgroundBridge.cs   # 吸收 BackgroundResponsePlayback，修复后台文本抢跑
        │
        ├── Playback/                             # [~11 文件] TTS 合成与播放队列（删 PlaybackModule/Adapter 4 层套壳）
        │   ├── ISpeechSynthesizer.cs
        │   ├── SpeechSynthesisStreamAdapter.cs
        │   ├── SpeechPlaybackCoordinator.cs      # 吸收 PlaybackModule 入口与停播/降音控制，直连 IAssistantAudioOutput
        │   ├── TtsPlaybackPump.cs                # 切句 → 合成 → 重采样 → PrerollGate → 写入 → 排空
        │   ├── SpeakableSentenceQueue.cs
        │   ├── SentenceSplitter.cs
        │   ├── TtsTextSanitizer.cs
        │   ├── BoundedPlaybackWriter.cs
        │   ├── PlaybackDrainWaiter.cs
        │   ├── PlaybackStartupGuard.cs
        │   └── Models/                           # SpeakableTextDelta, SpeechPlaybackRequest, SynthesizedAudioChunk, PlaybackStopOutcome
        │
        ├── Wakeup/                               # [~8 文件] 唤醒词门控（删 WakeupModuleFactory/WakeupModule/IWakeupModule 套壳）
        │   ├── WakeupGate.cs                     # 重命名清理后的 WakeupSessionGate（去冗余内锁与死属性）
        │   ├── WakeupDetectorAdapter.cs          # 保留同线程回调防重入与版本化启停
        │   ├── WakeupPreRollTimeline.cs          # 内联无内锁环形缓冲（每帧省 3 次锁）
        │   ├── WakeupSpeakerAuthorization.cs
        │   └── Models/                           # WakeupModeState, WakeupAudioDecision, WakeupAuthorizationOutcome, WakeupTriggerKind
        │
        ├── BargeIn/                              # [~38-42 文件，原 91 文件] 保持子领域清晰，单帧 12 锁 → 1-2 锁
        │   ├── PlaybackTextEchoGuard.cs          # 打断后整句回声文本过滤
        │   ├── BargeInOutcomeFilter.cs           # 打断回合整句有效性判定（原 BargeInRecognitionOutcomeCoordinator 瘦身）
        │   ├── BargeInDecisionAccumulator.cs
        │   ├── NearEnd/                          # 保留清晰子状态机，去 7 个纯转发壳与堆分配命令
        │   │   ├── NearEndMonitor.cs             # 唯一门面（实现 ISpeechTimelineLocator，删 Module*/Endpoint/Confirmation 壳）
        │   │   ├── INearEndTrigger.cs            # 保留唯二静态模式策略
        │   │   ├── AcousticNearEndTrigger.cs
        │   │   ├── SpeakerNearEndTrigger.cs
        │   │   ├── NearEndState.cs               # 粗粒度原子帧步进（每帧 1-2 锁），协调下方 5 个内聚子状态机
        │   │   ├── NearEndEndpointTracker.cs
        │   │   ├── NearEndCandidateStateMachine.cs
        │   │   ├── NearEndCaptureStateMachine.cs
        │   │   ├── NearEndConfirmationJournal.cs
        │   │   ├── PlaybackDuckingPolicy.cs
        │   │   ├── NearEndCapturePipeline.cs     # 保留 _feedGate 串行补喂与排空
        │   │   ├── NearEndActions.cs             # 锁外直接执行器（零堆分配，删 NearEndEffect 与 RecognitionNearEndAudioSink）
        │   │   └── NearEndDiagnosticsLog.cs
        │   ├── RenderAware/                      # 归位全部 RenderAware 专用类（原散落于 Realtime/Timeline）
        │   │   ├── IPlaybackBargeInDetector.cs
        │   │   ├── IPlaybackBargeInDetectorFactory.cs
        │   │   ├── IRenderDelayEstimator.cs
        │   │   ├── RenderAwarePlaybackBargeInDetector.cs
        │   │   ├── PostAecObservationAligner.cs  # 从 Detector 拆出的清晰子组件
        │   │   ├── RenderAwarePlaybackBargeInDetectorFactory.cs
        │   │   ├── CompositeRenderDelayEstimator.cs
        │   │   ├── AdaptiveRenderDelayTracker.cs # 归位 + 重命名反编译变量
        │   │   ├── RenderAlignmentStage.cs       # 归位
        │   │   ├── BoundedFractionalRenderBuffer.cs # 归位 + 删死 _validity 路径
        │   │   ├── TimelineMonoResampler.cs      # 归位
        │   │   ├── TimelinePairResampler.cs      # 归位
        │   │   ├── ConsensusAccumulator.cs       # 统一 3× 重复的 3 次一致观测晋升逻辑
        │   │   ├── RuntimeEchoProfile.cs
        │   │   ├── AcousticPathChangeGuard.cs
        │   │   ├── RenderAwareDtdEvidencePolicy.cs
        │   │   ├── RenderAwareDetectorMetrics.cs
        │   │   └── DspHopMath.cs
        │   └── Models/                           # 精简领域值类型（删死字段与内部一次性微 DTO）
        │
        └── Speaker/                              # [~35-38 文件，原 105 文件] 清晰 4 分区 + 单点打分
            ├── ISpeakerVerifier.cs               # 唯一精简声纹契约（删 ISpeakerModule/Factory/State/GateHost）
            ├── SpeakerVerifier.cs                # 吸收 SpeakerModule 转发壳，砍掉 179L AssembleResult 样板
            ├── VadSpeakerGate.cs                 # 吸收 SpeakerVerificationState（修复 _lastQuery 无锁竞态）
            ├── Timeline/
            │   ├── SpeakerAudioTimelineBuffer.cs # 消除 3× 重复压紧循环（-200L）
            │   └── NearEndQualityRing.cs         # 拆出独立 10ms DTD 质量元数据环
            ├── Inference/
            │   ├── SpeakerInferenceScheduler.cs  # 仅做优先级推理调度，彻底剥离打分逻辑
            │   ├── SpeakerEvidenceCache.cs       # 只存 (NormalizedEmbedding, Quality, CompactedStats)
            │   └── SpeakerSpeechPrefetchGate.cs
            ├── Scoring/
            │   ├── SpeakerEvidenceReader.cs      # 含 2 个静态选窗函数，纯读取 + 调用单点打分
            │   ├── SpeakerScoringBackend.cs      # 唯一打分入口（删 Cohort/AS-Norm，留多原型 + TTS 正交 + QMF）
            │   ├── SpeakerDecisionPolicy.cs      # 统一三通道匹配规则，吸收压紧决策启发式，删 Prefix 分支
            │   ├── SpeakerVerificationPolicy.cs  # 仅存验证后的几何与单份共享确认策略（消除重复校验）
            │   ├── SpeakerWindowQualityEvaluator.cs
            │   ├── SpeakerEmbeddingMath.cs       # 从 Enrollment 迁回
            │   ├── SpeakerCompetitorBank.cs
            │   ├── SpeakerCompetitorTracker.cs
            │   └── RecentOwnerMatchState.cs
            ├── Profiles/
            │   └── SpeakerProfileStore.cs        # 删 CohortStore、WithVariant、AudioTap 遗留
            ├── Diagnostics/
            │   └── SpeakerDiagnostics.cs         # 严格守卫 LogLevel.Debug（默认关闭时热路径零加锁）
            └── Models/                           # 从 60 文件收敛至 ~16 个真实领域模型
```

> **公开命名空间兼容保证**：`VoiceBox.Assistant`、`VoiceBox.Assistant.Composition.Builder`、`VoiceBox.Assistant.Api.*`、`VoiceBox.Assistant.Hosting.*`、`VoiceBox.Assistant.Diagnostics.Recording` 下的公开类型**命名空间保持原样不变**，外部调用方零修改；迁入 `VoiceBox.Assistant.SpeakerEnrollment` 的离线注册类型仅需在 `VoiceAssistantDemo` 中增加项目引用并调整 `using`。

---

## 4. 核心控制面 Actor 详细设计（ADR-01）

### 4.1 为什么不变成新的巨型上帝类？

为了避免把原本 5 个 Handler（共 ~1,600 行）直接粘成一个 800 行 `TurnCoordinator`，新控制面坚持**“薄编排 + 模块各守其责”**：

- **`TurnCoordinator`（~260–300 行）**：只负责在单一专用控制线程上维护唯一权威 `ActiveTurn? _current`，执行状态转移、调用各能力模块入口、并向 `EventPublisher` 入队状态型事件。
- **领域细节留在各 `Modules/` 内，绝不泄漏进 `TurnCoordinator`**：
  - Idle 监听门槛与 Thinking 态音频门槛 → 留在 `Modules/TurnBoundary/SpeechCandidateGate`；
  - 单讲/Thinking 声纹候选窗口与超时截止 → 留在 `Modules/Speaker/VadSpeakerGate`；
  - 打断后整句空文本/填充词/TTS 回声文本过滤 → 留在 `Modules/BargeIn/BargeInOutcomeFilter` + `PlaybackTextEchoGuard`；
  - 唤醒模式超时与预录截取 → 留在 `Modules/Wakeup/WakeupGate`；
  - 播放队列、owner-scoped 停播与降音恢复 → 留在 `Modules/Playback/SpeechPlaybackCoordinator`；
  - 启停顺序、订阅 Attach/Detach、故障收敛与资源释放 → 留在 `Runtime/Lifecycle/AssistantLifecycle` + `TaskSupervisor`。

### 4.2 核心数据结构骨架

#### 1) `ControlMailbox`（双通道有界保序邮箱）
- **Critical 通道**（容量 16，循环数组，音频线程专用）：`bool TryPostCritical(in ControlMessage message)` **严格 0 堆分配、非阻塞**；容量溢出原子锁存终态故障 `VBX-CTRL-001` 并唤醒控制线程，绝不静默丢弃或阻塞音频线程。
- **Async 通道**（容量 32，其中为生命周期保留 8 槽，非音频线程专用）：`ValueTask<ControlResult> SendAsync(ControlMessage message, CancellationToken ct)` 支持背压等待与结果回传（例如 `ResponseSpeakableStarted` 返回 `Speaking` 事件的 `PublicationSequence` 供 R7 栅栏等待）；`StopBarrier` 提供有序停机屏障。
- **全局归并 + 100% 同步消费**：两通道共享单个 `Interlocked.Increment(ref _nextSeq)` 按严格 FIFO 归并消费（保留 40ms gap 看门狗）；消费分发函数 `Dispatch(in ControlMessage)` **纯同步无 `async`**，彻底消除现网专用线程上的 `.AsTask().GetAwaiter().GetResult()` 阻塞反模式。

#### 2) `ControlMessage`（单一统一消息，取代 `AssistantSignal` + `TurnSignal` + `ControlEnvelope` + `RuntimeCommand`）

```csharp
internal enum ControlMessageKind : byte
{
    // --- 数据面 / 音频线程 (Critical 通道, 0-alloc) ---
    WakeupObserved,                 // KWS 命中或模式变化
    SpeechStarted,                  // VAD 起音 (AdmissionEpoch, IsWakeupReplay)
    SpeechAudioReady,               // VAD 说话中增量音频可用
    SpeechEnded,                    // VAD 句末 (AdmissionEpoch, Duration)
    BargeInAuthorized,              // 播放期打断已通过声学或声纹授权 (Lease 序号)
    BargeInSpeechEnded,             // NearEnd 捕获句末 (TurnId, Duration)
    PlaybackTransportStarted,       // 设备首帧开播 (启动 PlaybackStartupGuard + 重置 VAD/DTD)
    SpeakerGateResolved,            // SingleTalk 或 Thinking 态 VAD 声纹裁决完成

    // --- 能力模块异步完成通知 (Async 通道) ---
    RecognitionStarted,             // ASR 会话就绪 (TurnId, OperationId, SessionId)
    RecognitionCompleted,           // ASR 整句完成 (TurnId, OperationId, FinalText, RawText, Duration, Audio)
    RecognitionFailed,              // ASR 启动或识别失败 (TurnId, OperationId, Failure)
    ResponseSpeakableStarted,       // 首个可见回复到达 (返回 StateChanged->Speaking 的 PublicationSequence)
    ResponseGenerated,              // 会话文本生成完成 (TurnId, OperationId, Text)
    ResponseFinished,               // 回复+播放完整结束、取消或失败 (TurnId, OperationId, Outcome, Text, Elapsed)
    BackgroundResponseRequested,    // 后台会话输出请求播报 (Idle 时原子进入 Thinking)

    // --- 生命周期与故障 ---
    StopBarrier,                    // 有序停机屏障
    TerminalFault,                  // 致命故障收敛
}
```

#### 3) `ActiveTurn`（控制线程独占的唯一权威回合状态）

```csharp
internal sealed class ActiveTurn
{
    public long TurnId { get; }
    public AssistantState Phase { get; set; }           // Listening | Recognizing | Thinking | Speaking
    public bool IsBargeIn { get; }                      // true: 播放期打断回合 (后置回声过滤 + 延迟 Recognizing)
    public long InterruptedTurnId { get; }              // 仅用于日志/诊断，回合内只读不污染下轮
    public BargeInTriggerSource? BargeInSource { get; }
    public BargeInDecisionDiagnostics? BargeInDiagnostics { get; }

    // --- 单讲声纹复核 (SingleTalk) ---
    public TurnAuthorizationStatus Authorization { get; set; }
    public ParkedRecognition? ParkedRecognition { get; set; }

    // --- ASR 关联 ---
    public long AsrOperationId { get; set; }
    public string? AsrSessionId { get; set; }
    public bool SpeechEndedBeforeAsrReady { get; set; }
    public TimeSpan SpeechDuration { get; set; }

    // --- 识别产物交接（彻底取代 TurnContextStore）---
    public string? RawRecognitionText { get; set; }
    public ReadOnlyMemory<float> RecognizedAudio { get; set; }

    // --- 回复关联 ---
    public long ResponseOperationId { get; set; }
    public bool ResponseGeneratedPublished { get; set; }
}
```

`TurnCoordinator` 仅持有 `ActiveTurn? _current`（`null` 即 `Idle`）与全系统唯一的公开状态投影 `volatile int _publishedState`（彻底消除原 4 份重复状态投影）。

### 4.3 全场景状态转移一览

| 场景 | 触发消息 | `TurnCoordinator` 单线程原子动作 | 对外公开事件顺序 |
|---|---|---|---|
| **1. 普通起音** | `SpeechStarted` | `Idle` 且无门槛（或门槛通过）：创建 `ActiveTurn(Listening, auth=SingleTalk?Pending:NotRequired)`，开 `InputGate`，发 `StateChanged(Idle→Listening)`，启动 `RecognitionPipeline.StartSessionAsync(turnId, previewOpen: true)`。 | `StateChanged(Idle→Listening)` |
| **2. ASR 就绪** | `RecognitionStarted` | 校验 `_current?.TurnId == msg.TurnId`：绑定 `AsrSessionId`，补喂缓冲；非 `IsBargeIn` 回合切 `Recognizing` 并发 `StateChanged(Listening→Recognizing)`；若句末已先到则立即触发 `FinishAsync`。 | （非打断回合）`StateChanged(Listening→Recognizing)` |
| **3. 句末与整句识别** | `SpeechEnded` → `RecognitionCompleted` | 句末关 `InputGate` 并异步 `FinishAsync`；完成后：① 若 `IsBargeIn`，委托 `BargeInOutcomeFilter` 过滤空/填充词/TTS 回声，无效则静默回 `Idle`；② 若 `SingleTalk` 仍 `PendingSpeaker` 则暂存 `ParkedRecognition`，若已拒绝则回 `Idle`；③ 通过则切 `Thinking`，顺序入队 `UserSpoke` → `StateChanged(→Thinking)`，启动 `ResponseCoordinator.StartTurnAsync`。 | `UserSpeaking*` ≺ `UserSpoke` ≺ `StateChanged(→Thinking)` |
| **4. 首可见增量（R7）** | `ResponseSpeakableStarted` | 校验当前回合处于 `Thinking`：切 `Speaking`，入队 `StateChanged(Thinking→Speaking)` 并返回 `PublicationSequence`；`ResponseCoordinator` await 投递完成后再发首条可见 `AssistantText` 与喂 TTS。 | `StateChanged(→Speaking)` ≺ 首可见 `AssistantText` ≺ 首帧 TTS |
| **5. 正常回复完成** | `ResponseGenerated` → `ResponseFinished(Completed)` | `ResponseGenerated` 发 `AssistantResponseGenerated`；播完 `ResponseFinished` 发 `AssistantReplied` → `_current = null` → 发 `StateChanged(Speaking→Idle)` → 按连续对话策略决定是否退回唤醒词并重开 `InputGate`。 | `AssistantResponseGenerated` ≺ `AssistantReplied` ≺ `StateChanged(→Idle)` |
| **6. 播放期 Barge-In** | `BargeInAuthorized` | 校验 `lease.OwnerTurnId == _current?.TurnId && _current.Phase == Speaking`（确认开启时必 `lease.IdentityAuthorized`）：① 发 `BargeInValidation(Heard)`（保持 `Speaking`，EO-15）；② `SpeechPlaybackCoordinator.TryStopActivePlayback(oldTurnId)`（2 跳直达 `IAssistantAudioOutput.ClearQueue`）；③ `ResponseCoordinator.Cancel(oldTurnId)`；④ 原子替换为 `new ActiveTurn(newTurnId, Listening, isBargeIn: true)`；⑤ 先发 `BargeInValidation(Accepted, reason)` 再发 `StateChanged(Speaking→Listening)`（EO-12/13）；⑥ 启动 `RecognitionPipeline.StartSessionAsync(newTurnId, previewOpen: true)` 并提交 NearEnd 捕获 lease（自然满足 EO-21）。 | `BargeInValidation(Heard)` ≺ `BargeInValidation(Accepted)` ≺ `StateChanged(Speaking→Listening)` ≺ `UserSpeaking*` |
| **7. Thinking 态打断** | `SpeechAudioReady`（门槛+声纹通过） | 取消 `ResponseCoordinator.Cancel(oldTurnId)`，切换 `ActiveTurn(Listening)`，发 `StateChanged(Thinking→Listening)`，启动 ASR。 | `StateChanged(Thinking→Listening)` |
| **8. 会话内唤醒打断** | `WakeupObserved(InSessionWakeup)` | 发 `WakeModeChanged` + `WakeupDetected`；非 `Idle` 时停播 `StopOwned(oldTurnId)` + 取消回复/ASR + 推进 `SpeechBoundaryIngress` 纪元 + 重置 VAD/BargeIn + `_current = null` + 发 `StateChanged(old→Idle)` + 重放唤醒尾音并开 `InputGate`。 | `WakeModeChanged` ≺ `WakeupDetected` ≺ `StateChanged(old→Idle)` |
| **9. 后台会话消息** | `BackgroundResponseRequested` | 仅当 `_current == null` 时创建后台 `ActiveTurn(Thinking)`，发 `StateChanged(Idle→Thinking)`，再由 `ResponseCoordinator` 经 R7 栅栏进 `Speaking` 后发 `AssistantText` 与播报（**修复现网后台文本抢跑 Bug**）。 | `StateChanged(→Thinking)` ≺ `StateChanged(→Speaking)` ≺ `AssistantText` ≺ `AssistantReplied` ≺ `StateChanged(→Idle)` |
| **10. 致命故障 / 停机** | `TerminalFault` / `StopBarrier` | 故障先发 `Faulted` 并触发 `AssistantLifecycle.TriggerFaultStop()`；`StopBarrier` 拒绝后续业务消息并保证 `StateChanged(→Stopped)` 最后发布。 | `Faulted` ≺ `StateChanged(→Stopped)` |

---

## 5. 事件发布面（`EventPublisher`）与 EO-01..EO-21 兑现矩阵

- 将原 `OrderedPublicationBoundary`（363L）+ `AssistantEventDispatcher`（215L）+ `AssistantRuntimePublicEventEffectHandler`（137L）+ `RecognitionPreviewSink`（33L）合并为单一 `Runtime/Publishing/EventPublisher.cs`（~180 行）：
  - 单专用发布线程 `voicebox-assistant-events`，隔离慢订阅者。
  - 单一泛型 `SafeInvoke<TArgs>`（15 行）替代 10 份复制粘贴的 `RaiseXxx`，逐订阅者异常隔离且固定 `sender = VoiceAssistant`（彻底删除 `placeholderSender` + `BindSender`）。
  - 单锁 FIFO 入队取号 + `DrainAsync()` + `WaitUntilDeliveredAsync(seq)`（R7 栅栏）。

| 约束分组 | 覆盖 ID | 新架构保障机制 |
|---|---|---|
| **启动 / 停止 / 故障边界** | EO-01, EO-16, EO-17, EO-19 | Start/Stop 屏障 + `EventPublisher.DrainAsync()` + 构造直绑 `VoiceAssistant` 为唯一 `sender` |
| **唤醒与基础回合链** | EO-02, EO-03, EO-04, EO-05, EO-06, EO-10, EO-11, EO-18 | `ControlMailbox` FIFO + `TurnCoordinator` 单线程原子状态机 + `ActiveTurn.IsBargeIn` 控制非打断才发 `Recognizing` |
| **流式文本与首音栅栏** | EO-07, EO-08, EO-09 | `Thinking` 先入队后启动 `ResponseCoordinator`；首个可见 delta 经 `ResponseSpeakableStarted` + R7 `WaitUntilDeliveredAsync(speakingSeq)` 同时闸住首条 `AssistantText` 与首帧 TTS |
| **流式识别预览互斥** | EO-20, EO-21 | `RecognitionSession._lock` 锁内入队 `EventPublisher`（与 `BeginTerminalDrain` 绝对互斥）；打断回合在 `Accepted` 入队后再开启预览 |
| **打断验证事件序** | EO-12, EO-13, EO-14, EO-15 | `OnBargeInAuthorized` 先发 `Heard`（保 `Speaking`），授权停播后**先发 `Accepted` 再发 `StateChanged(→Listening)`**（**同步修复现网代码与文档 EO-13 顺序颠倒的 Bug**） |

---

## 6. 各业务模块精简与去壳详设（保留模块边界，拒绝新上帝类）

### 6.1 `Modules/AudioFrontend/`、`Runtime/Pipelines/` 与 `Modules/TurnBoundary/`
- **删冗余接口**：删除空标记接口 `IRenderReferenceSource`、`IDuplexAudioFrameSource`、`ISpeakerCaptureFrameSink`、`IAssistantAudioInput`；保留多态核心 `IAssistantAudioFrontend`（`Duplex` / `Split`）与 `IAssistantAudioOutput`。
- **统一为贯穿全生命周期的单一采集管线 `Runtime/Pipelines/AudioCapturePipeline`（~260 行）**：
  - 将原 4 个割裂的路由/管道类（`AudioFrameRouter` 54L + `SpeakerCapturePipeline` 16L + `CaptureConversationPipeline` 165L + `RenderReferencePipeline` 298L，其中 100 行为冗长日志格式化可移入 `NearEndDiagnosticsLog`）融合成一个贯穿全生命周期的采集入口，消除每次音频回调的多态 sink 数组遍历，打开一个文件即可自顶向下看清每一帧音频的完整顺序：
    1. **`OnDuplexFrame(in DuplexAudioFrame)`**：① 节流采样 AEC 指标 → ② 若启用声纹，先于 DTD 零分配切出 Identity Tap 帧送入 `SpeakerVerifier` → ③ 若启用 BargeIn，**单次**推进 DTD 与 `NearEndMonitor`（**修复现网每帧调用 2 次 `GetRecentDecision` 与 2 次 `IsFreshDelayHint` 的热路径性能 Bug**）。
    2. **`OnProcessedCapture(in ProcessedCaptureFrame)`**：① 若启用独立 SingleTalk 时间线则先写入 → ② 若启用唤醒则送入 `WakeupGate`（处理超时与唤醒重放）→ ③ 启动保护期继续喂 `NearEndMonitor` 保持预录连续 → ④ 按严格顺序执行 `BeginEndpointObservation → ObserveRecognitionAudio → VAD.Predict → FeedFromRecognitionAudio → CompleteEndpointObservation`。
- **VAD 边界独立归属 `Modules/TurnBoundary/SpeechBoundaryIngress`（~230 行）**：直接订阅 `IVoiceActivityDetectService`（删除每次回调堆分配 `TurnBoundarySpeechEventArgs` 的 `VadTurnBoundaryAdapter` 与 0 Fake 的 `ITurnBoundarySource`），专职维护 VAD 起音/说话/句末事件、接收纪元、唤醒回放纪元与暂存音频，与 `AudioCapturePipeline` 职责互补而不臃肿。
- **`Diagnostics/Metrics/AecMetricsSampler`**：直消费 `IAcousticProcessingMetricsSource`，删除 1:1 字段拷贝的 `AcousticProcessingDiagnosticsAdapter` 与 `AcousticProcessingMetricsSnapshot`。

### 6.2 `Modules/BargeIn/`（91 文件 → ~40 文件，单帧 12 锁 → 1–2 锁）
- **`RenderAware/` 归位与清理**：将仅服务 `RenderAwarePlaybackBargeInDetector` 的 5 个类从 `Realtime/Timeline/` 迁入 `Modules/BargeIn/RenderAware/`；抽 35 行 `ConsensusAccumulator` 消 3× 重复并清理反编译变量名 `num`..`num8`；拆出 `PostAecObservationAligner`；删除死字段 `_pushInferenceEnabled`、`_hopContainsGap`、`_pushRenderValid`、`BoundedFractionalRenderBuffer._validity`、`NearEndFrameDecision.ProvisionalPlaybackReferenceGap`/`TimestampTicks`/`RequiredRms`/`RenderActive`。
- **`NearEnd/` 保留子状态机、去壳治锁乒乓**：
  - **保留**各自职责清晰的 `NearEndEndpointTracker`、`NearEndCandidateStateMachine`、`NearEndCaptureStateMachine`、`NearEndConfirmationJournal`、`PlaybackDuckingPolicy`、`NearEndCapturePipeline`（`_feedGate`）、`AcousticNearEndTrigger` / `SpeakerNearEndTrigger`（静双态策略）。
  - **删除纯转发壳与堆分配**：删除 `NearEndModule`、`NearEndModuleDependencies`、`NearEndModuleFactory`、`NearEndEndpointCoordinator`、`NearEndConfirmationCoordinator`、`NearEndPendingTimerSlot`、`NearEndSpeakerWaitSlot`、`RecognitionNearEndAudioSink` 及每帧堆分配的 `NearEndEffect` 命令层次（改用无分配 `NearEndActions`）。
  - **根治锁乒乓**：`NearEndState` 内部将 45 个过细方法合并为粗粒度原子帧步进（`StepAcousticFrame` / `StepSpeakerFrame`），使单帧双工回调加锁从 **12–13 次骤降至 1–2 次**！
- **清理遗留**：删除 `BargeInDataPlaneController`（全运行时 `FatalFault` 归位至 `AssistantLifecycle`）、`BargeInValidationTurnOwner`、`ConfirmedBargeInApplier`、`BargeInDecisionJournal`、`BargeInDiagnosticsCoordinator`；`BargeInDetector` 砍掉 100% 死掉的 `Speaking` 态分支并收敛为 `Modules/TurnBoundary/SpeechCandidateGate`。

### 6.3 `Modules/Speaker/`（105 文件 → ~36 文件，8,587 → ~4,200 非空行）
- 迁出离线注册 24 文件至 `VoiceBox.Assistant.SpeakerEnrollment`（ADR-02）；删除 Cohort/AS-Norm 与 Prefix 路径及配置（ADR-03）。
- **去套壳**：删除 `SpeakerModuleFactory`、`ISpeakerModuleFactory`、`SpeakerModule`（67L 转发壳）、`ISpeakerVerificationState`、`SpeakerVerificationState`（并入 `VadSpeakerGate`，根治 `_lastQuery` 无锁竞态）、`IVadSpeakerGateHost`、`ISpeakerWindowSelectionStrategy`（2 个静态选窗函数）、`SpeakerVerificationPurposeExtensions`、`TimelineRequirement`。
- **单点打分重构**：`SpeakerInferenceScheduler` 只做优先级调度与 Embedding 提取（移除全部 Bank/Competitor/策略依赖，714L → ~320L）；`SpeakerEvidenceCache` 只存 `(Embedding, Quality, CompactedStats)`；`SpeakerScoringBackend` 统一单点打分（消除双端打分重复与 `ResolvePolicyForBank` 潜在 Bug）。
- **消除重复与热路径锁**：`SpeakerAudioTimelineBuffer` 消除 3× 复制粘贴压紧循环（-200L）并拆出 `NearEndQualityRing`；`SpeakerVerificationPolicy` 移除与 `VoiceAssistantOptionsValidator` 重复的 25+ 条校验（-150L）与 3 份重复 `SpeakerPurposePolicy`；`SpeakerDecisionPolicy` 统一三通道判定并消除 206L `SpeakerEvaluationDecision` + 179L `AssembleResult` 机械拷贝；`SpeakerDiagnostics` 严格守卫 `LogLevel.Debug`（关闭时热路径零加锁）；`Models/` 从 60 文件收敛至 ~16 文件。

### 6.4 `Modules/Recognition/`、`Response/`、`Playback/`、`Wakeup/`
- **`Modules/Recognition/`**：拆解 1,153 行 `RecognitionModule` 为 `RecognitionPipeline`（会话注册、终态去重、统一 `TeardownSessionAsync`、音频泵）+ `RecognitionSession`（4 个 `Queue<float[]>` 合并为 1 个有序缓冲、直通/排空互斥、EO-20 锁内预览）；删除 `RecognitionTurnOwner`、`RecognitionCaptureState`、`IRecognitionCaptureOwner`、`IRecognitionSessionControl`；修复重复 Track `recognition.audio-feed-pump` 与重复 `ActivateSessionAudio` Bug。
- **`Modules/Response/`**：保持清晰 3 类——`ResponseCoordinator`（合并 `ResponseEffectHandler`，自管 `ResponseOperation` CTS，消 4 方 CTS 乒乓与死参数）+ `ConversationStreamAdapter` + `ConversationBackgroundBridge`（吸收 `BackgroundResponsePlayback` 并修复后台文本抢跑）。
- **`Modules/Playback/`**：保留清晰分工——`SpeechPlaybackCoordinator`（吸收 `PlaybackModule` 入口与 `PlaybackInterruptionController` 的停播/降音，直连 `IAssistantAudioOutput`，**停播 6 跳→2 跳**）+ `TtsPlaybackPump` + 切句/净化/写入/排空/启动保护；删除 `PlaybackModule`、`BoundedPlaybackQueueAdapter`、`IBoundedPlaybackQueue`、`IPlaybackDeviceControl`、`ISpeechPlaybackRequestExecutor`。
- **`Modules/Wakeup/`**：删除 `WakeupModuleFactory`、`WakeupModule`、`IWakeupModule`（0 Fake）；`WakeupGate` 直接暴露能力；删除 `WakeupAudioBuffer` 每帧 3 次冗余内锁、重复 `ClearForRestart()`、恒 true `IsListeningForWakeWordOrInSession` 与未用 `timestampTicks`。

---

## 7. 组合根、Hosting 与公开 API 精确变更对照

### 7.1 组合根与生命周期
- `VoiceAssistantBuilder.Build()`：经 `VoiceAssistantOptionsValidator` 一次性完成必需/可选依赖、音频格式与声纹几何校验（保留全部 `VBX-COMP-001`..`VBX-COMP-015`），直接装配 Runtime 与已启用 Modules 并返回 `VoiceAssistant`（彻底删除 `AssistantCapabilityGraph`、`AssistantComposition`、`AssistantRuntimePlan`、`AssistantRuntimeFactory`、`AssistantInstalledModules`、`AssistantRuntimeCompositionFactory`、`AssistantRuntimeCompositionServices`、`ModuleLifecyclePlan`、`ModuleOwnership`、`ResourceOwnership`、`AssistantRuntime`）。
- `AssistantLifecycle`：固定安全启动序（`IConversationLifecycle → SpeakerVerifier → WakeupGate → BargeIn → AudioFrontend`，停机与失败回滚严格逆序），借用 Provider 永不 Dispose，自建模块 Dispose 一次（彻底删除魔法字符串 `ModuleOwnership` 线性扫描）。
- `Hosting/`：保留 `AddVoiceBoxAssistant`、`AddVoiceBoxAssistantBargeIn`、`AddVoiceBoxAssistantHostedLifecycle`、`VoiceAssistantOptionsValidateOnStart`、`VoiceAssistantHostedLifecycle` 与 OpenTelemetry `ActivitySource`/`Meter`。

### 7.2 公开 API 精确变更表

| 分类 | 精确类型 / 成员 | 处置 | 影响面 |
|---|---|---|---|
| **100% 保持兼容** | `VoiceAssistant`（全部属性、方法与 **10 个事件**）；`VoiceAssistantBuilder`（除 `BuildWithCompositionInfo` 外全部 14 个公开方法）；`AssistantCompositionException` 及全部 `VBX-COMP-*`；`Api/Events/*`；`Api/Playback/*`；`Api/State/AssistantState`；`RecognitionAudioRecordingService`；`Hosting` 3 个 DI 扩展方法 | **完全保留** | `VoiceAssistantDemo` 主流程零修改 |
| **删除（ADR-03/04）** | `VoiceAssistantBuilder.BuildWithCompositionInfo()`、`VoiceAssistantDiagnostics`、`VoiceAssistantRuntimeLifecycleSnapshot`、`VoiceAssistantTurnSnapshot`、`VoiceAssistantModuleHealthSnapshot` | 删除 | 全仓仅 `HostingDiagnosticsContractTests` 调用 |
| **删除（ADR-03）** | `SpeakerScoringOptions`：`CohortPath`、`CohortTopK`、`AsNormWeight`、`AsNormTargetZ`、`AsNormScale`、`AsNormMaxAdjustment` | 删除 | 全仓仅单测使用 |
| **删除（ADR-03）** | `VoiceAssistantSpeakerOptions`：`PrefixHighConfidenceEnabled`、`PrefixHighConfidenceMs` | 删除 | 全仓仅单测使用，默认关闭 |
| **迁移（ADR-02）** | `SpeakerEnrollmentCoordinator`、`SpeakerEnrollmentOptions`、`ISpeakerEnrollmentPacer`、`ISpeakerEnrollmentStimulusPlayer`、2 个注册异常、8 个注册模型 | 迁至 `VoiceBox.Assistant.SpeakerEnrollment` | 更新 `VoiceAssistantDemo` 项目引用与 2 处 `using` |

---

## 8. 新版 4 级锁顺序与核心并发不变量

彻底移除跨类裸传的 `object _lifecycleLock` 与十余把隐蔽锁，全系统收敛为严格单向的 **4 级锁序**（严禁反向嵌套；严禁在任何锁内调用 Provider / 用户回调 / 日志 Provider / `await` / `CTS.Cancel()`）：

| 层级 | 锁对象 | 唯一所有者与保护范围 | 允许向下获取的锁 |
|---|---|---|---|
| **Level 1** | `AssistantLifecycle._lock` | 启停状态机与 `StartAsync`/`StopAsync`/`Dispose` 幂等门 | 无 |
| **Level 2（操作顺序门）** | `NearEndCapturePipeline._feedGate`<br>`SpeakerNearEndTrigger._evalGate` | 串行化 ASR 补喂 / 声纹评估两段更新（二者严禁互相嵌套） | Level 3 |
| **Level 3（模块状态锁）** | `NearEndState._lock`<br>`RecognitionPipeline._lock → RecognitionSession._lock`<br>`SpeechPlaybackCoordinator._gate`<br>`WakeupGate._lock`<br>`Speaker` 内部短锁（Timeline / Cache / Scheduler / Prior） | 各能力模块私有内存状态；`RecognitionPipeline._lock` 恒先于 `RecognitionSession._lock` | 仅 `RecognitionSession._lock` 在 EO-20 预览路径可入 Level 4 |
| **Level 4（叶锁）** | `EventPublisher._queueLock` | 对外事件 FIFO 入队与序号递增（O(1)，零外调） | 无 |

> `TurnCoordinator` 运行在单一专用控制线程上，保护 `ActiveTurn` **零锁开销**；`WakeupDetectorAdapter._providerGate` 为外部 Provider 串行门（非状态锁，恒在所有状态锁外获取，保留同线程回调重入防死锁）。

---

## 9. 架构契约测试清理与 Benchmark 适配

### 9.1 16 份 `Architecture/` 测试文件逐份处置

| 处置策略 | 文件列表 | 操作说明 |
|---|---|---|
| **删除形式主义枷锁（7 份）** | `ArchitectureOwnershipContractTests`、`ControlLoopContractTests`、`ResponseOwnershipContractTests`、`RenderAwareDataPlaneContractTests`、`BroadCallbackDependencyClosureTests`、`LifecycleShellContractTests`、`ControlPlaneCommitSequenceTests` | 清除 2 份复制粘贴的自定义 IL 反汇编器与数百条反射私有字段/方法名/历史已删类断言；将其中的真行为守护（未装 BargeIn 不建检测器、`StopDuringStart` 收敛、日志不打用户原文）收入精简的 `ArchitectureInvariantsTests.cs`。 |
| **精简为公开行为契约（5 份）** | `ArchitectureBoundaryContractTests`、`CompositionContractTests`、`CapabilityGraphPropertyTests`、`HostingDiagnosticsContractTests`、`WakeupSpeakerModuleContractTests` | 删除反射锁内部类名、删除 `TimelineRequirement`/`CapabilityGraphHash`/伪 `Diagnostics`；**保留**程序集依赖边界、`VBX-COMP-*` 组合失败、分体启停回滚、ONNX `SessionOptionsFactory` 克隆、DI 取消语义、Identity Tap 隔离。 |
| **保留全部行为安全网（4 份）** | `ConversationBoundaryContractTests`（删末尾 1 个枚举硬编码测试）、`RecognitionModuleContractTests`（仅删前 92 行反射，保留全部 960 行识别行为单测）、`GoldenTraceContractTests`、`VoiceAssistantGoldenTraceTests` | 作为全程行为回归护栏；同步确认 EO-13 修正点。 |

### 9.2 `VoiceBox.Assistant.AecChallenge.Benchmark` 最小缝隙
保留 3 个极简 `internal` 评测缝隙（比现网更干净）：
1. `VoiceAssistantBuilder.BuildForBenchmark(TimeProvider, VoiceAssistantBenchmarkProbe, ILogger<VoiceAssistant>?, IPlaybackBargeInDetectorFactory?, SpeakerPurposeSet?)`（无需再为传 `SpeakerPurposeSet` 而构造 `SpeakerModuleFactory`）。
2. `VoiceAssistantBenchmarkProbe` + `VoiceAssistantBenchmarkSnapshot` + `ICapturePositionView`（只读观测，零业务侵入）。
3. `BargeInDecision`、`ActiveNearEndDiagnosticSnapshot`。

---

## 10. 量化减法预期（克制且彻底）

| 区域 | 现状（文件 / 物理行） | 目标（文件 / 物理行） | 核心变化 |
|---|---:|---:|---|
| `Modules/Speaker` | 105 / 9,587 | **~36 / ~4,200**（另 15 文件迁至 `SpeakerEnrollment`） | 迁出注册；删 Cohort/Prefix/套壳/40+ 微 DTO；单点打分；去 3× 重复 |
| `Modules/BargeIn` + `Realtime` | 99 / 10,606 | **~42 / ~5,800** | 归位 5 个 Timeline 类；保留清晰子状态机，去 7 套壳+`NearEndEffect`+死分支；单帧 12→1–2 锁 |
| `Runtime`（含原 `Kernel` + `Control` + `Effects` + `TurnContext` + `Gates` + `Lifecycle` + `Publications` + `Pipelines`） | 103 / 8,660 | **~12 / ~2,200** | 淘汰 `TurnKernel` + 19 Effect + `EffectRunner` + 4 阶段提交 + 12 处分裂存储；落地 `ControlMailbox` + `TurnCoordinator` + `AssistantLifecycle` + `EventPublisher` + 单一 `AudioCapturePipeline` |
| `Composition` + `Hosting` + `Diagnostics` + `VoiceAssistant` | 38 / 2,400 | **~15 / ~1,200** | 删 7 层组装壳、`AssistantRuntime`、伪 `Diagnostics`、`CapabilityGraphHash`、1:1 指标拷贝壳 |
| `Modules/AudioFrontend` + `TurnBoundary` | 27 / 1,164 | **~13 / ~750** | 删 `IRenderReferenceSource`、`VadTurnBoundaryAdapter`、`ITurnBoundarySource` 及 7 个错放微模型 |
| `Modules/Recognition` | 17 / 2,435 | **~8 / ~1,350** | 拆解 `RecognitionModule`；4 队列合 1；删 `TurnOwner`/`CaptureState`/`IRecognitionSessionControl` |
| `Modules/Playback` + `Response` + `Wakeup` | 45 / 3,612 | **~23 / ~2,500** | 删 `PlaybackModule`/`BoundedPlaybackQueueAdapter`/`WakeupModule*` 套壳与冗余内锁，停播 6→2 跳 |
| `Api/*` | 26 / 830 | **26 / ~760** | 主公开契约 100% 兼容，仅移除 Cohort/Prefix 8 属性 |
| **`VoiceBox.Assistant` 合计** | **463 / 39,970** | **~210–230 / ~21,500–24,000** | **文件数约 -52%，代码量约 -42%，接口 55 → ~16–20，无新上帝类** |
| **`Architecture/` 契约测试** | **16 / 5,774** | **~5–6 / ~1,500** | **零 IL 反汇编、零私有字段反射，保留全部真不变量与 Golden Trace** |

---

## 11. 分 5 阶段落地执行计划与验收门禁

每阶段独立编译、独立跑通全量测试与 Benchmark，保证步步绿灯、随时可验收：

| 阶段 | 核心交付范围 | 验收门禁 |
|---|---|---|
| **Phase 1：拆形式主义枷锁 + 清死代码 + 修现网 Bug** | ① 清理 7 份纯反射/IL 契约测试并沉淀真不变量测试；② 删除伪 `VoiceAssistantDiagnostics` + `CapabilityGraphHash` + `BuildWithCompositionInfo()`、Cohort/AS-Norm 与 Prefix 路径/配置；③ 删除全仓零调用死代码（`InputGateChanged`、`IRenderReferenceSource`、`TimelineRequirement`、死 `Speaking` `BargeInDetector`、死 `RenderAware`/Speaker/Wakeup/Response 字段）；④ 修复 `RenderReferencePipeline` 双倍 `GetRecentDecision` & `IsFreshDelayHint`、重复 Track 泵任务、`TurnKernel` 漏清 `InterruptedTurnId`、`ResponseTurnResources` 重复赋值。 | `dotnet test src/Assistant/VoiceBox.Assistant.slnx` 全绿；`AecChallenge.Benchmark` 自检通过。 |
| **Phase 2：独立 `SpeakerEnrollment` + 瘦身 `Modules/Speaker`** | ① 新建 `VoiceBox.Assistant.SpeakerEnrollment` 接入 `.slnx`，迁出离线注册、删死 `nearEndDetector` 耦合、修 `ResetDoubleTalkForRebuild` Bug、适配 `VoiceAssistantDemo`；② 精简在线 `Speaker`：去 `SpeakerModule*`/State 套壳合并进 `VadSpeakerGate`、落地 `SpeakerScoringBackend` 单点打分、去 `SpeakerAudioTimelineBuffer` 3× 重复并拆出 `NearEndQualityRing`、去重选项校验、守卫 `SpeakerDiagnostics` 锁、精简 `Models/`。 | `Speaker*Tests`、`VoiceAssistantSingleTalkTests`、`WakeupSessionGateTests`、全量 `Assistant.Tests` 与 Demo 编译全绿。 |
| **Phase 3：治理 `Modules/BargeIn` 锁乒乓 + 精简 `Wakeup` & 单一采集管线** | ① 5 个 RenderAware 类归位到 `Modules/BargeIn/RenderAware/`，抽 `ConsensusAccumulator` 与 `PostAecObservationAligner`；② `NearEnd` 保留清晰子状态机，删 7 个套壳与 `NearEndEffect` 堆分配，收敛 `NearEndState` 粗粒度步进（12 锁 → 1–2 锁）；③ `Modules/Wakeup` 去壳并去 `WakeupAudioBuffer` 冗余内锁；④ 合并原 4 个采集路由/管道类为贯穿全生命周期的单一 `AudioCapturePipeline`，保持 `SpeechBoundaryIngress` 在 `Modules/TurnBoundary`（去 `VadTurnBoundaryAdapter`、`AcousticProcessingDiagnosticsAdapter`）。 | `RenderAware*Tests`、`ActiveNearEnd*Tests`、`PlaybackBargeInDecouplingTests`、`VoiceAssistantBargeIn*Tests`、`AecChallenge.Benchmark` 全绿。 |
| **Phase 4：重构 `Modules/Recognition`、`Playback`、`Response`** | ① `Playback` 去 `PlaybackModule`/`BoundedPlaybackQueueAdapter` 套壳，由 `SpeechPlaybackCoordinator` 直连 `IAssistantAudioOutput`（停播 6→2 跳）；② `Recognition` 拆为 `RecognitionPipeline` + `RecognitionSession`（4 队列合 1、统一 `TeardownSessionAsync`）；③ `Response` 合并为 `ResponseCoordinator` + `ConversationStreamAdapter` + `ConversationBackgroundBridge`（消 4 方 CTS 乒乓并修后台文本时序）。 | `Recognition*Tests`、`SpeechPlaybackCoordinatorTests`、`TtsPlaybackPumpTests`、`ConversationIntegrationTests` 全绿。 |
| **Phase 5：控制面 Actor 化 + 组合根/发布器收官 + 架构文档更新** | ① 落地 `Runtime/Publishing/EventPublisher`；② 落地 `Runtime/Control/`（`ControlMailbox` + `ControlMessage` + `ActiveTurn` + `TurnCoordinator`）与 `Runtime/Lifecycle/`（`AssistantLifecycle` + `TaskSupervisor`），整体替换 `TurnKernel` / `EffectRunner` / `TurnCommitter` / 5 个巨型 Handler / `TurnContextStore` 等 12 处分裂状态，修正 EO-13；③ 删除 7 层组装壳与 `AssistantRuntime`，`VoiceAssistantBuilder` 一步装配 `VoiceAssistant`；④ 更新 `docs/voicebox-assistant-architecture.md` 对齐最终代码。 | `src/Assistant/VoiceBox.Assistant.slnx` 全部单测、Golden Trace、并发与 Soak 压测、`AecChallenge.Benchmark` 与 `VoiceAssistantDemo` **100% 通过**。 |
