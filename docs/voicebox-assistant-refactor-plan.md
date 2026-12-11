# `VoiceBox.Assistant` 架构重构与破坏性减法方案（v2 定稿）

> **文档状态**：**v2 评审修订定稿（Ready for Phase 0）**，基于代码基线 `598c358`（2026-12-11）。
> 已完整吸收外部架构评审（v1 §8）的全部有效结论、8 个 P0 阻断设计补齐、EO-14 显式退役与替代迁移、26 项事实口径校正、以及 Phase 0 基线冻结与 8 条硬验收门禁。
> 配套目标架构规范已同步更新至 [voicebox-assistant-architecture.md](voicebox-assistant-architecture.md)。

---

## 1. 背景、核心目标与边界约定

### 1.1 第一性成功判据（设计约束）与结果指标

重构的目标不是盲目压低文件数，而是建立清晰、自然、优雅且易推理的实时系统结构。本轮重构以三条**本质架构判据**作为刚性验收目标：

1. **状态单一所有者（Single Owner per Mutable State）**：每一份可变业务或生命周期状态只有一个权威写入者，杜绝跨模块镜像、假死续命与同步偏离。
2. **消息单一表示（Single Representation per Message Class）**：同一语义信息只在控制面存在一种紧凑表示，彻底终结“4 层平行消息 + 4 个同构返回值 struct”的机械翻译链。
3. **不变量可执行（Executable Invariants via Golden Trace）**：每一条保留的事件顺序、停播幂等、0-alloc 入队与锁序规则都绑定可执行自动化断言，退役不变量显式登记。

下表量化变化为上述原则落地的**预期结果指标**（非强制凑数约束）：

| 指标 | 基线实测（`598c358`） | 目标预期 | 说明 |
|---|---:|---:|---|
| 源码文件数 | **362 个 `.cs`** | **~155–180 个 `.cs`** | 消除碎片壳类与单实现微接口 |
| 代码行数 | **30,902 非空 / 35,021 物理** | **~17,000–19,000 非空** | 约 -40% ~ -45% 净减 |
| 装配期核心对象数 | **50+ 个对象（569 行工厂）** | **~15–20 个对象（~180 行工厂）** | 装配关系一目了然 |
| 最大构造器参数个数 | **26 参**（23/22/18/16/15 参并存） | **≤ 8 参** | 消除参数爆炸 |
| 核心交互转发跳数 | **10–22 跳**（4 层消息翻译） | **3–6 跳**（单一控制消息直达） | 显著降低心智负担 |
| 实锤缺陷与风险 | **12 项**（8 项实锤 + 3 项部分 + 1 项降级） | **重构期解决 11 项，1 项 DSP 后置** | 见 §2.2(7) 与 §8 |

### 1.2 已锁定的 6 项硬性边界决策（Locked Decisions）

以下 6 项已由负责人拍板确认，本方案严格遵守并补齐配套兼容/迁移措施：

1. **直接删除 `Hosting/` 子系统**：删除 `Hosting/` 下全部 7 个文件（319 行）与 `VoiceBox.Assistant.Tests/HostingTests.cs`，移除 `VoiceBox.Assistant.csproj` 对 `Microsoft.Extensions.Hosting.Abstractions` 与 `Microsoft.Extensions.Options` 的直接引用。
   - **配套动作**：该变更移除 3 个 public `Add*` 扩展方法与 public `VoiceAssistantRuntimeInfo`，属于 **SemVer-major 公开 API 破坏**，须作为独立提交并在发布说明、`README.md`、`README.en.md` 与架构文档中同步声明。
   - **编译前置核查**：`RenderAwarePlaybackBargeInDetectorFactory.cs:64` 当前调用 `Options.Create(_options.Dtd.Model)`（`RenderAwareDtdService` 构造器接收 `IOptions<RenderAwareDtdOptions>`，虽然 `VoiceBox.Core` 会传递引入 `Microsoft.Extensions.Options`，但为彻底消除对 `Options` 的隐式依赖，Phase 1 先为 `RenderAwareDtdService` 增加 `RenderAwareDtdService(RenderAwareDtdOptions)` 重载或显式内联，再删 `VoiceBox.Assistant.csproj` 的直接包引用）。
2. **公开配置项不做瘦身**：完整保留 `Api/Configuration/` 全部 10 个公开配置类及其现有属性、默认值与语义（不破坏任何外部配置代码）。
3. **保留预留的公开播报与流式预览 API**：完整保留 `VoiceAssistant.EnqueueSpeechAsync`（含两个公开重载）、`VoiceAssistant.StopCurrentSpeechPlayback`、`SpeechEnqueueResult`、`SpeechPlaybackQueuePosition` 与 `UserSpeaking` / `UserSpeakingEventArgs`。
4. **维持 `SpeakerEnrollment` 无 `InternalsVisibleTo` 边界**：不向 `VoiceBox.Assistant.SpeakerEnrollment` 开放 `InternalsVisibleTo`，继续保留 `ArchitectureBoundaryTests.VoiceBoxAssistant_HasNoInternalsVisibleToForSpeakerEnrollment`，并 100% 保持其依赖的 **14 个模块级 `public` 类型（`AudioFrontend` 3 个：`SpeakerCaptureDescriptor`、`SpeakerCaptureFrame`、`SpeakerCaptureFrameFactory`；`Speaker` 11 个：`OwnerSpeakerProfile*`、`SpeakerProfileProvider`、`SpeakerPrototype*`、`SpeakerPurposeBank`、`SpeakerWindowQuality*`、`SpeakerEmbeddingMath`、`SpeakerProfileStore`）** 以及 `Api/Configuration` 选项的公开签名兼容。
5. **迁出 `RecognitionAudioRecordingService`**：将该与 `VoiceAssistant` 零耦合的调试录音装饰器从 `VoiceBox.Assistant/Diagnostics/Recording/` 迁出至 `VoiceAssistantDemo`。
   - **配套动作**：该类型为 `public`，迁出减少包公开面（纳入 SemVer-major 变更清单）；同步调整 `VoiceAssistantDemo/Program.cs:12,82-87`（或在 Demo 内保留同名同命名空间并声明包面移除）。
6. **高危 DSP 逻辑 Bug 后置专项修复**：`RenderAwareDtdEvidencePolicy.cs:89-93` 的 `learnedEcho` 逻辑矛盾在**本次架构重构阶段严禁改动**（Phase 0 先冻结黄金向量与 Benchmark 语料基线，重构全程保持声学数学逐比特一致），待架构重构完成并在新基线上复核后，再单独开专项结合 `AecChallenge.Benchmark` A/B 指标实测修复。

### 1.3 必须完整保留的“本质复杂度”与系统不变量

1. **声学双讲检测（Render-Aware DTD）资产**：`CompositeRenderDelayEstimator`、`AdaptiveRenderDelayTracker`、`RenderAlignmentStage`、`BoundedFractionalRenderBuffer`、`RuntimeEchoProfile`、`RenderAwareDtdEvidencePolicy`、`AcousticPathChangeGuard`、`BargeInDecisionAccumulator`、无声纹模式早期播放压低（`PlaybackDuckingPolicy`）与事后文本回声守卫（`PlaybackTextEchoGuard`）。`RenderAwarePlaybackBargeInDetector._sync` 单锁与逐帧顺序严禁破坏。
2. **在线声纹认证核心引擎**：后 AEC / 前独立 DNR 身份抽头环形缓冲 `SpeakerAudioTimelineBuffer` + 乱序 10ms DTD 质量环 `NearEndQualityRing` + 零分配 2-pass 语音压缩（严禁与后处理 DNR 缓冲合并）；hop 对齐纯 embedding 懒评分缓存 `SpeakerEvidenceCache`；单 worker 6 级优先级 ONNX 调度器；在线纯 render TTS 竞争者学习 + 正交子空间去回声 + QMF 校准 LLR；严格 v2 前端指纹持久化 `SpeakerProfileStore`。
3. **实时线程与延迟预算**：
   - 音频回调路径 **0-allocation、绝不阻塞（无 monitor lock 竞争）、绝不 `await`、绝不调 provider/日志/用户回调**；
   - `enqueue accepted → control dispatch` 维持 p99 ≤ 1 callback period、max ≤ 2 callback period；
   - 控制面保有**独立专用 OS 线程**，事件发布保有**独立专用 OS 线程**（严格 FIFO + 逐订阅者异常隔离）。
4. **公开事件顺序不变量**：完整保留 **EO-01 ~ EO-13、EO-15 ~ EO-21** 与无序对 **UO-01 ~ UO-04**（EO-14 见 §1.4 显式退役与替代迁移）。
5. **物理停播铁律**：先 owner-scoped `StopPlayback`（清该 owner 队列），再 `CancelResponse`；单次候选至多停播一次；迟到结果绝不误杀新回合，也不误伤 `ownerTurnId == null` 的宿主主动播报。
6. **生命周期与所有权契约**：单次 `StartAsync`、幂等 `StopAsync`、并发 `StopAsync` 取消在途 `StartAsync` 并逆序回滚、绝不 `Dispose` 外部 `Borrowed` 服务、`ObjectDisposedException.ObjectName` 指向 `VoiceAssistant`。

### 1.4 本轮显式退役与重塑的不变量（Breaking / Behavioral Changes）

按既有架构规范（`architecture.md` §10.3），凡涉及行为删减或重塑必须显式声明并同步更新 Golden Trace 与架构文档：

| 项 | 原状态/机制 | 本轮变更（退役/重塑） | 替代保障与验收方式 |
|---|---|---|---|
| **EO-14（`BargeInValidation(Rejected)` ≺ restore ≺ `WakeModeChanged`）** | 原为早期“等 ASR 出文本再决定是否接受打断”遗留；现行代码已改为授权时刻当场接受（声纹 Match 或 DTD Interrupt），`Rejected` 在生产正常流程已不再触发，仅 `RecognitionHandler.UnwindAsrStartFailure` 残留分支与单测保留 | **显式退役 EO-14**；运行期不再发射 `BargeInValidationKind.Rejected`（**保留公开枚举值** `BargeInValidationKind.Rejected` 以确保 Demo `AssistantConsolePresenter.cs:126` 与 Benchmark `EndToEndEvaluator.cs:435` 源码兼容） | ① 将 ASR 启动失败恢复（状态回 `Idle` + 停止近端采集/冷却 + 重开 `InputGate` + 非连续对话唤醒模式回归 `WaitingForWakeWord`）显式迁入 `TurnEngine.HandleRecognitionFailed`；② 更新 `architecture.md` §10.3 与 Golden Trace；③ 在 §5 兼容矩阵声明语义变更 |
| **EO-12 实现机制** | 依赖 `BargeInRecognitionOutcomeCoordinator` 发第二次 `InterruptionResolved`（被 Kernel 拒绝后兜底清状态） | 重塑为单步原子接受 + ASR 结束时基于 `ActiveTurn.IsPlaybackBargeIn` 做 5 行语气词/回声文本过滤 | 保持对外可观察顺序完全一致：`Heard`（确认时刻）≺ `Accepted`（`audio-confirmed` / `speaker-match`），空句/语气词/回声不重发第二事件且直接回 `Idle` |
| **EO-21 门控机制** | 依赖 `BargeInValidationTurnOwner` + `ApplyValidationAccepted` 延迟调用 `OpenPreview` | 保留 `RecognitionSession._previewOpen` 作为唯一硬件级互斥门控（`OpenPreview` 严格在 `Accepted` 入 FIFO 队列之后调用），与 `BeginTerminalDrain()` 共用 `_previewLock` 保 EO-20 | 新增 EO-20 / EO-21 端到端回归测试，严禁仅靠 `TurnState` 布尔位门控 |
| **停机期 `VBX-CTRL-004` 语义** | `StopAsync` 设置 barrier 后，在途异步完成落入 `catch` 误报 `LogCritical` 致命故障 | 重塑为正常停机拒绝（返回 `ControlVerdict.Rejected`、释放配额，不触发致命故障） | 新增停机期并发 completion 回归测试 |
| **宿主公开播报 & 后台回复回合** | 原文档未显式建模 | 显式纳入 `TurnEngine` 规格：① `BackgroundResponseStarted` 在 `Idle` 打开无 ASR 的真实回合（`Idle → Thinking → Speaking → Idle`）；② 公开 `EnqueueSpeechAsync` 使用 `ownerTurnId == null` 独立于 Turn 停播，`StopCurrentSpeechPlayback` 仍可停任意当前播放 | 新增背景回复与宿主主动播报回归测试 |

---

## 2. 现状深层诊断（校准后精确事实）

### 2.1 五大结构性病因

1. **“伪纯净 Redux 外壳”导致状态外溢与 4 层消息翻译**：`AssistantSignal`(24) → `TurnSignal`(16) → `TurnAction`(15) → `PublicationEvent`(10) 叠加 4 个同构 `(bool, bool, long)` 返回值 struct，而真实可变状态外溢到 10+ 旁路对象（`TurnContextStore`、`SpeechCandidateOwner`、`BargeInValidationTurnOwner`、`DeferredRecognitionLedger`、`TurnStateProjection`、`AssistantRuntimeLifecycle._publishedState`、`NearEndState`、`VadSpeakerGate`、`SpeechBoundaryIngress` 等）。
2. **历史遗留的“僵尸验证回合”**：`BargeInHandler.HandleConfirmedBargeIn` 在声纹分支中同一方法连续提交 3 次 Kernel（声学分支 2 次、Thinking 分支 1 次），随即故意以 `clearValidationContext: false` 保留 `BargeInValidationTurnOwner`，导致 ASR 完成后再走一条注定被 Kernel 拒绝的 `InterruptionResolved` 兜底清理环，拖累 9 个核心类。
3. **锁教条催生的碎玻璃抽象与单实现微接口**：`NearEndState`（1,170 行，**57 个 public 成员 / 55 个方法**，最大 public 10 参、私有 12 参，内部其实仍有锁内 `TimeProvider` / 数组分配 / pre-roll 拷贝且仅靠 15 处 Release 失效的 `Debug.Assert` 护栏）被 21 个类 + 17 个微 DTO 包围，并在音频热路径上堆分配 `NearEndEffect` record。全库 25+ 个单实现微接口把 `AssistantRuntimeFactory` 撑到 569 行、把构造器撑到 **26 / 23 / 22 / 18 / 16 / 15 参**（`ControlPlaneOrderingAndBargeInTests.cs:134-218` 单测需手工构造 34 个局部 `new`、85 行样板）。
4. **自造复杂度的控制通道与 ASR 传输层**：`AssistantControlIngress` 先取全局序号再分写两队列，人为制造序列空洞，被迫维护 `SortedDictionary` + 40ms gap 看门狗 + abandoned envelope；`RecognitionPipeline`(1,124L) + `RecognitionSession`(599L) 叠加手写 `MemoryBarrier` 双轨互斥、70 行 `TryAttachCaptureSession` 重试交接环与多层前驱缓冲。
5. **层级反向依赖与无意义包装**：`Realtime/Timeline`（6 文件 1,028 行）中 5 个 DTD 专用类（826 行）反向依赖 `Modules/BargeIn/RenderAware/Models`（仅 `CaptureTimelineReservoir` 为共享设施）；`AudioFrameRouter` 硬编码依赖具体 `RenderReferencePipeline`；`VadSpeakerGate`/`VadSpeakerGateHost` 滞留 `Modules/Speaker` 却反向引用 7 个 `Runtime/Kernel/TurnBoundary` 命名空间。

### 2.2 逐项梳理（1–7，已按代码复核口径校正）

#### （1）可删除与迁出项（全部逐项核实调用方）

- **已拍板删除/迁出**：`Hosting/**`（7 文件 319L + `HostingTests.cs` + `Hosting.Abstractions` 与 `Options` 直接包引用，先处理 `RenderAwarePlaybackBargeInDetectorFactory.cs:64`）；迁出 `RecognitionAudioRecordingService.cs`（235L）至 `VoiceAssistantDemo`。
- **确证零调用死文件/死类**：`AssistantWakeupObservation.cs`（5L）；`KernelDecisionObservation.cs`（12L）及 `VoiceAssistantBenchmarkProbe` 中仅 Benchmark 路径写入却 0 读取的 `_kernelDecisions` / `ObserveKernelDecision` / `GetKernelDecisions`；`AssistantTaskFaultPolicy.cs`（6L，单值枚举）；`TurnStateProjection.cs`（17L，与 `TurnStateStore` 重复）；`AcousticProcessingDiagnosticsAdapter.cs`（35L）+ `AcousticProcessingMetricsSnapshot.cs`（18L，逐字段复制不可变 `AcousticProcessingMetrics`，其中 `ResidualEchoLikelihood` 0 读取）；`AudioResamplerPool.cs`（112L，唯一调用方严格串行）；`RecognitionTurnOwner.cs`（133L，零状态纯转发壳，工厂还重复传了两次 `validation`）。
- **确证不可达/死逻辑**：
  - `VoiceAssistantCompositionValidator.cs` 3 个不可达分支：`VBX-COMP-003`(:70)、`VBX-COMP-012`(:103)、`VBX-COMP-015`(:108)；
  - `BargeInDetector.cs` 约 120 行 Speaking 态抑制/裁剪/重启逻辑（`Idle`/`Thinking` 参数全为 0）；
  - 9 处 `CommitRequired` 后不可达 `if (!result.Accepted)` 分支；
  - 确证 0 调用成员：`ConfirmedBargeInApplier.ApplyConfirmedListening`、`AssistantSignalKind.RuntimeFault`、`AssistantSignalKind.ResponseStarted`（纯空转）、`TurnCoordinator.CaptureKernelSignalMetadata`、`TurnContextStore.{TryCompleteAsrSession, TryTakeResponseCts, RawRecognitionText, AsrSession}`、`SpeechPlaybackCoordinator.ActiveOwnerTurnId`、`CaptureTimelineReservoir.SnapshotLast`、`AssistantEventPublisher._stop`（仅退出后 Cancel）、`RuntimeEchoProfile._probability`（0 读取 100-bin 直方图）、`SpeakerVerificationStatus.Cancelled`、`SpeakerSpeechPrefetchGate.{SetEnabled, IsSpeechActive, ScheduledCount, RejectedCount}`、`SpeakerAudioTimelineBuffer.Classify`、`INearEndTriggerStrategy.{CommandAuthorizedCount, CommandDeniedCount}`。
  - *(注：原清单误判项已剔除——`SpeechPlaybackCoordinator.TryStopActivePlayback()` 由 `StopCurrentSpeechPlayback` 调用、`TryDuckActivePlayback`/`TryRestoreActivePlayback` 经 `IPlaybackDuckingControl` 调用，改为“可内联的冗余别名”而非死代码；闲置 `using` 清理交由 Roslyn `IDE0005` 统一核实。)*

#### （2）可精简项 / （3）需拆解上帝类 / （4）碎片化中间层

- **精简与合并**：4 个 `(bool, bool, long)` struct → 1 个 `ControlVerdict`；4 层消息 → `ControlMessage` + `EventPublisher` 直发；10 个生命周期文件 → `AssistantLifecycle` + `AssistantTaskSupervisor`；`Speaker` 三段式 DTO 重装 → 静态 `SpeakerDecisionPolicy` 直出（确保保留 `PendingWindow`/`Reason`/`ReportedScore`/`HighConfidence` 等全部字段无损！）；合并 `Duplex/Split` 重复输入输出包装、`WakeupAudioBuffer`（去私锁）并入 `WakeupPreRollTimeline`、抽出 `AdaptiveRenderDelayTracker` 重复共识结构并清理 `num..num9`、按 `AGENTS.md` 拆分 `ConversationResponseAdapter.cs` 6 个顶级类型、整理 `Diagnostics/Benchmarking/` 5 个微文件。
- **单实现微接口与端口边界**：
  - 删除无需隔离反向依赖的零多态微接口（`IRecognitionAudioFeeder`、`IRecognitionAudioSnapshot`、`IRecognitionPreviewSink`、`IRecognitionProviderAdapter`、`ISpeechSynthesizer`+`SpeechSynthesisStreamAdapter`、`ITurnBoundarySource`+`VadTurnBoundaryAdapter`+`TurnBoundarySpeechEventArgs`、`IDuplexAudioFrameSource`、`IAssistantControlIngressReader`、`IAssistantControlLoopHandler`、`IPlaybackStartupGuardView`、`IRuntimeLivenessView`、`IRuntimeTaskTracker`、`INearEndRecognitionAudioSink`+`RecognitionNearEndAudioSink`、`IBargeInValidationTurnView`、`IValidationPreRollSource`、`ICandidatePreRollSource`、`IActiveNearEndConversationView`、`IActiveNearEndDecisionSource`、`IActiveNearEndSignalSink`、`INearEndConfirmationStore`、`IPlaybackDuckingControl`、`IRenderDelayEstimator`）。
  - **关键修正（反依赖保护）**：`IPlaybackStartedSink` 与 `IScheduledSpeechSink` 承担着防止 `Modules/Playback` 反向引用 `Runtime` / `Modules/BargeIn` 的端口作用，拆除接口时**替换为构造注入的 `Action<long>` / `Action<string>` 回调或窄只读委托**，而非让 `Playback` 直接引用 `Runtime` 或 `BargeIn`！
  - **保留有真实多态/边界的接口**：`IAssistantAudioFrontend`、`IProcessedCaptureFrameSink`、`ISpeechTimelineLocator`、`IPlaybackBargeInDetector`、`INearEndTriggerStrategy`、`ISpeakerVerifier`（收紧为最小契约）、`ITurnStateView`（共享只读状态契约，供 `Modules` 读取状态而不反向引用 `Runtime` 具体实现）。

#### （7）12 项缺陷与风险清单（按复核校准定级）

| # | 定级 | 位置 | 校准后的准确事实 | 解决阶段 |
|---:|:---:|---|---|---|
| 1 | **高（后置）** | `RenderAwareDtdEvidencePolicy.cs:89-93` | `PostAecResidualRatio >= 0.65 && <= residualUpper` 与学习上限 `<= 0.65` 冲突：在常规 AEC 良好区间（`PredictedResidualRatio < 0.433`）不可达，仅 `[0.433, 0.65]` 窄窗可达；且零单测覆盖 | **Post-Refactor 专项**（先在 Phase 0 冻结黄金向量与 Benchmark 证据，重构后 A/B 验证修复） |
| 2 | **高** | `AssistantControlIngress.cs:253-273` | 并发线程共享 `AssistantSignalSource` 在 CAS 外读时间戳，抢占倒挂即触发 `VBX-CTRL-002` 终结实例，且时间戳从未被读 | **Phase 2a 根除** |
| 3 | **高** | `AssistantControlIngress.cs:152-172` | `StopAsync` 设置 barrier 后，在途 completion 抛异常落入 `catch` 触发 `VBX-CTRL-004` 致命故障 | **Phase 2a 根除** |
| 4 | **高** | `TurnObservationRelease.cs:39-63` | 先发布 `Idle` 再调用 `CompleteTurn`，导致 `oldState == Idle` 提前返回，永久跳过清理与 `TurnCompleted` 日志 | **Phase 2b 根除** |
| 5 | **中高** | `SpeakerAudioTimelineBuffer.cs:396` | `TryCompactSpeech` 已拷出样本仍在 `_lock` 内算多达 32,000 点质量，阻塞双讲音频回调线程 | **Phase 1 修复** |
| 6 | **中高** | `AssistantRuntimeLifecycleStateMachine.cs:11` & `RuntimeRunScope.cs:12-54` | `State` 非 volatile 且多处锁外写（`:170/:370/:277`）；`_runCts` 非 volatile，且 `Detach()` 置 `null` 后导致 `IsCancelled`/`IsStopping` 反向翻回 `false` | **Phase 2a 根除** |
| 7 | **中** | `TurnBoundaryHandler.cs:102-105` | `MinDurationMs==0 && MinRms==0` 快速路径漏传 `wakeupReplayAuthorized`，触发重复 SingleTalk 声纹复核 | **Phase 2b 修复** |
| 8 | **中** | `SpeechCandidateOwner.cs:233` | `Thinking` 态 VAD 候选在进入 `Speaking` 时未清空，达标后绕过 DTD 触发 VAD 打断 | **Phase 2b 修复** |
| 9 | **中** | `NearEndState.cs:78-84`、`AssistantRuntimeLifecycle.cs:258`、`TurnActionExecutor.cs:209` | (a) 冷却绕过 `TimeProvider`；(b) 未启动 `Dispose()` 强起控制循环 OS 线程；(c) `GenerateResponseCoreAsync` `finally` 停机漏捕 `OperationCanceledException`（原 #10b `BoundedMpscQueue` `SemaphoreSlim` 无 WaitHandle 降级为低风险清理） | **Phase 1 / 2a / 4 修复** |
| 10 | **中** | `OwnerSpeakerProfile.cs:33` & `SpeakerEnrollmentProfileAssembler.cs:157` | `WithVariant` 0 调用，保存直接覆写单变体数组擦除其他前端变体 | **Phase 5 修复** |
| 11 | **低（结构脆弱）** | `WakeupDetectorAdapter.cs` → `WakeupSessionGate.cs` | **核实无死锁环**（仅单向 `_stateLock → _lock`，gate 调 detector 全在锁外），但跨类嵌套锁序脆弱，应由 Adapter 自持 `_enabled` 解耦 | **Phase 3 解耦** |
| 12 | **低（热路径浪费）** | `CaptureConversationPipeline.cs:71`、`SpeakerInferenceScheduler.cs:410`、`RuntimeEchoProfile.cs:26` | (a) `CaptureConversationPipeline` 与 `RenderReferencePipeline` 跨时钟域冗余采样 `_aecMetrics`；(b) `WorkerLoop` 锁内每任务 LINQ 分配；(c) 0 读取 `_probability` 直方图每帧计算 | **Phase 1 修复** |

---

## 3. 目标新架构详细设计（已全部闭环 P0-1 ~ P0-8）

### 3.1 新分层与严格无环依赖图

```mermaid
flowchart TB
    subgraph PublicApi["Public API（冻结兼容：Api/* + VoiceAssistant + VoiceAssistantBuilder）"]
        VA["VoiceAssistant（唯一公开门面）"]
        Builder["VoiceAssistantBuilder（无顺序陷阱）"]
    end

    subgraph Composition["Composition（~180 行直白装配，零 26 参构造器）"]
        Factory["AssistantRuntimeFactory + CompositionValidator + OptionsValidator"]
    end

    subgraph Runtime["Runtime（双通道控制面 + 单一生命周期 + 管线 + FIFO 发布器）"]
        Life["AssistantLifecycle + TaskSupervisor"]
        Mailbox["ControlMailbox（无锁 Critical MPSC + 配额 Normal/Lifecycle + 完成回执 + Admission 视图）"]
        Engine["TurnEngine（纯 TurnStateMachine + Active/Retiring 双槽 + Listening/BargeIn/Response Flows）"]
        Events["AssistantEventPublisher（单线程 FIFO 发布器）"]
        Pipelines["AudioPipelines（AudioFrameRouter + CapturePipeline + RenderReferencePipeline）"]
        VadGate["VadSpeakerGate（从 Modules/Speaker 迁入控制边界）"]
    end

    subgraph Modules["Modules（能力模块：禁止反向依赖 Runtime 具体实现）"]
        AF["AudioFrontend（Duplex / Split 统一适配器；保留 3 public 声纹契约）"]
        Wakeup["Wakeup（WakeupSessionGate + 解耦 Adapter）"]
        Recog["Recognition（池化单 Channel RecognitionSession + Pipeline）"]
        Resp["Response（ConversationStreamAdapter + ResponseRunner + BackgroundBridge）"]
        Play["Playback（BoundedPlaybackQueue + SpeechPlaybackCoordinator + TtsPlaybackPump）"]
        BargeIn["BargeIn（RenderAware DSP 含 5 迁移文件 + 5+1 NearEndCoordinator + EchoTextGuard）"]
        Speaker["Speaker（纯叶引擎：Timeline + Compactor + Scheduler/Worker + Reader/Decision + ProfileStore）"]
    end

    subgraph Shared["Shared Primitives & Diagnostics"]
        Reservoir["CaptureTimelineReservoir（共享后处理采集时间线，保留不迁）"]
        Probe["VoiceAssistantBenchmarkProbe + AecMetricsSampler"]
    end

    VA --> Life
    VA --> Events
    VA --> Play
    Builder --> Factory
    Factory --> Runtime
    Factory --> Modules
    Factory --> Shared
    Life --> AF
    Life --> Mailbox
    Life --> Events
    Pipelines --> AF
    Pipelines --> Wakeup
    Pipelines --> BargeIn
    Pipelines --> Speaker
    Pipelines --> Mailbox
    Mailbox --> Engine
    Engine --> Events
    Engine --> Recog
    Engine --> Resp
    Engine --> Play
    Engine --> Wakeup
    Engine --> BargeIn
    Engine --> VadGate
    VadGate --> Speaker
    BargeIn --> Reservoir
```

---

### 3.2 核心设计 #1：`ControlMailbox`（闭环 P0-2、P0-4）

#### 设计要点（彻底解决无锁音频路径、三容量隔离、完成回执、EO-16 与 Benchmark 契约）
1. **双通道无锁音频入口（零 monitor 锁进入音频回调！）**：
   - **Critical 通道（音频回调专用）**：保留现成无锁、0-allocation 的 **`BoundedMpscQueue<ControlMessage>`**（独立容量 **8**，可配置），音频线程调用 `bool TryEnqueueCritical(in ControlMessage message)`：
     - 绝不获取任何 `lock` / `Monitor`，绝不分配堆对象；
     - 入队前原子检查 `Volatile.Read(ref _barrierLatched) != 0 || Volatile.Read(ref _terminated) != 0`，已停机/过 barrier 直接返回 `false`（绝不触发虚假故障）；
     - 满容量时原子调用 `TryTerminate(new AssistantFailure("VBX-CTRL-001", "capacity", "ControlMailbox", "critical-lane-overflow"))` 并唤醒消费者，严格遵守“永不静默丢弃”与 `capacity-1 / capacity / capacity+1` 确定性测试契约。
   - **Normal + Lifecycle 通道（非实时异步完成与生命周期屏障）**：独立 **`BoundedMpscQueue<NormalEnvelope>`**（物理总容量 **32**），以两把 `SemaphoreSlim` 保持原有严格容量隔离：**`_completionSlots = 24`**、**`_lifecycleSlots = 8`**。
     - **配额零泄漏保证（闭环 P0-4）**：`EnqueueAsync(ControlMessage, CancellationToken)` 先 `await _completionSlots.WaitAsync(ct)` 获取配额；入队前检查 `_barrierLatched` / `_terminated`——**若已过 barrier，立即 `_completionSlots.Release()` 并优雅返回 `ControlVerdict.Rejected`**（绝不抛异常、绝不触发 `VBX-CTRL-004` 致命故障！）；消费者每次从 Normal 通道读出条目后按种类归还对应 `_completionSlots` 或 `_lifecycleSlots`。
2. **彻底消除 `SortedDictionary`、40ms gap 看门狗与 `_lastSourceTimestamps`**：
   - 依据 `architecture.md` §10.4 `UO-01`，音频线程事件与线程池异步完成本身属于显式无序对，无需用跨通道全局 `IngressSequence` 强行把实时打断卡在被抢占的线程池完成后面。
   - **单通道内天然严格 FIFO**：`BoundedMpscQueue` 读端通过 `_published[pos] == pos + 1` 原生保证单通道严格顺序，无需重排缓冲。
   - **消费者调度策略**：单专属 OS 线程 `ControlLoop`（`voicebox-assistant-control-loop`）在每轮循环中：
     1. 先检查 `_terminalFault` 原子状态（确保任何故障均在**上一条决策完整提交后**收敛，严格保 **EO-16** `Faulted ≺ StateChanged(→Stopped)`！）；
     2. 优先消费 `_critical`（保证实时语音边界与打断零排队抖动，且不饿死 Normal：单次最多连读 Critical 批量上限如 8 条即切看 Normal）；
     3. 消费 `_normalAndLifecycle`；当读到 `Barrier` 哨兵时，先排空 `_critical` 中所有已入队的 pre-barrier 条目，再完成 barrier 的 `TaskCompletionSource`；
     4. 两通道皆空时才进入阻塞等待。
   - **单消费者无丢唤醒证明（闭环 P0-4）**：采用标准单 waiter 唤醒状态机：`int _wakeupSignaled` + `SemaphoreSlim _available(0, 1)`。入队写入发布后调用 `Signal()`：`if (Interlocked.Exchange(ref _wakeupSignaled, 1) == 0) _available.Release();`；单消费者仅在“确认两通道均空且无 terminalFault”后执行 `Volatile.Write(ref _wakeupSignaled, 0); Interlocked.MemoryBarrier();` **再二次复检两通道与 terminalFault**，若仍空才 `_available.Wait(ct)`。因为唯一消费者只有这一个 waiter 且复检在清标志 + 全屏障之后，数学上严格不可能丢失唤醒。
3. **内置完成回执通道与 Benchmark Admission 视图（闭环 P0-2）**：
   - `NormalEnvelope` 直接携带 `TaskCompletionSource<ControlVerdict>? Completion`，其中：
     ```csharp
     internal readonly record struct ControlVerdict(bool Accepted, bool StateChanged, long PublicationSequence)
     {
         public static ControlVerdict Rejected => default;
     }
     ```
   - 生产者（如 `ResponseCoordinator.TryTransitionToSpeakingAsync`）`await mailbox.EnqueueAsync(msg, ct)` 直接拿到精确 `PublicationSequence`，再 `await _events.WaitUntilDeliveredAsync(verdict.PublicationSequence, ct)`，完整保留 **EO-08（R7 首可见增量栅栏）**！
   - `ControlMailbox` 同时维护受控短锁的 `_pendingCompletions` 集合，在 `Stop` / `TerminalFault` / `Dispose` 时调用 `FailAllPending(reason)` 一次性取消所有在途等待者，绝不挂起。
   - `ControlMailbox` 直接维护原子计数 `int _pendingInterruptionAdmissions` 并实现 `IInterruptionAdmissionProgressView`（`HasSettledAllInterruptionAdmissions`）：近端确认入队 `BargeInConfirmed` 前自增，控制线程分派完毕或放弃时自减，无缝承接 `VoiceAssistantBenchmarkProbe` 与 `AecChallenge.Benchmark`。

---

### 3.3 核心设计 #2：不可变引用类 `TurnState` + `TurnStateMachine` + `TurnEngine`（闭环 P0-1、P0-3、P0-5、P0-6、EO-14）

1. **不可变引用类 `TurnState` + 原子发布 `TurnStateStore`（闭环 P0-1）**：
   - **`TurnState` 必须保持 `internal sealed record` 引用类**（绝不使用 `struct`，满足 `Volatile.Read<T>(ref T)` 的 `class` 约束，确保音频线程读取零撕裂，并保持 `TurnStateStore.WaitForChangeAsync` 的 `ReferenceEquals(observed, _snapshot)` + `_changeLock` 语义）。
   - 删除 `TurnStateProjection`；保留精简的共享只读契约 `ITurnStateView`（暴露 `Snapshot`、`ConversationState`、`TurnId`、`IsCurrentTurn`），供 `SpeechBoundaryIngress`、`ActiveNearEndConversationView`、`AssistantEventPublisher` 读取，不引入 `Modules → Runtime` 反向具体依赖。
   - **内置 Per-Turn 幂等位掩码 `TurnOnceFlags`（闭环 P0-3）**：
     ```csharp
     [Flags]
     internal enum TurnOnceFlags
     {
         None = 0,
         RecognitionReady = 1 << 0,
         RecognitionCompleted = 1 << 1,
         ResponseGenerated = 1 << 2,
         PlaybackStarted = 1 << 3,
         AssistantReplied = 1 << 4,
         TurnCompleted = 1 << 5,
     }

     internal sealed record TurnState(
         AssistantState ConversationState,
         AssistantWakeMode WakeMode,
         long TurnId,
         long NextTurnId,
         TurnAuthorizationStatus Authorization, // 仅用于 SingleTalk 并行声纹复核
         bool IsPlaybackBargeIn,                // 取代 ValidationTurnId / BargeInValidationTurnOwner
         TurnOnceFlags CompletedFlags);         // 确定性保证 EO-18 每回合每阶段 <= 1
     ```
   - `TurnStateMachine`（~220 行纯静态类）对每次转移校验 `(ConversationState, TurnId, CompletedFlags)`：例如 `TryRecordResponseGenerated` 检查 `ConversationState is Thinking or Speaking && !CompletedFlags.HasFlag(TurnOnceFlags.ResponseGenerated)`，通过则置位 `CompletedFlags |= ResponseGenerated`——**O(1) 彻底封堵 EO-18 同回合重复完成缺口**，完全取代 125 行、5 个字典的 `OperationCorrelationGate`！(`TurnId == 0` 的唤醒模式变化/致命故障走独立非回合校验分支。)

2. **双槽回合上下文 `Active + Retiring`（闭环 P0-6）**：
   - 取代 326 行的 `TurnContextStore` + 114 行的 `TurnObservationRelease` + 107 行的 `TurnCompletionCoordinator` + 83 行的 `ResponseTurnResources`。
   - `TurnContext`（仅控制线程读写，或少量跨线程字段如识别音频快照用极简并发保护）支持 **`Active`（当前活动回合）+ `Retiring`（至多 1–2 个正在取消收尾的旧回合 CTS / 清理句柄）**：
     - 当新回合打断旧回复时，旧回合上下文移入 `Retiring` 槽等待其 `ResponseRunner` `finally` 释放 CTS，彻底消除两阶段 `_pendingResourceReleases` 字典泄漏与单槽覆盖风险。
     - 显式覆盖三类所有权：
       1. **用户语音回合**（`TurnId > 0`，正常单讲或 `IsPlaybackBargeIn = true`）；
       2. **后台主动回复回合**（`BackgroundResponseStarted` 在 `Idle` 开启无 ASR 的真实回合：`Idle → Thinking → Speaking → Idle`，使用独立 `TurnId > 0`）；
       3. **宿主公开主动播报**（`VoiceAssistant.EnqueueSpeechAsync` 使用 `ownerTurnId == null`，进入 `SpeechPlaybackCoordinator` 共享有序队列但不归属 `ActiveTurn`；`StopOwnedPlayback(turnId)` 严格按 `turnId` 匹配绝不误杀宿主播报，而 `StopCurrentSpeechPlayback()` 仍可按公开契约停止任意当前播放）。

3. **播放期打断单步原子转移与精确顺序（闭环 P0-5、EO-12/13/15/20/21）**：
   `TurnEngine`（拆分为 `TurnEngine` 入口 + `ListeningTurnFlow` + `BargeInTurnFlow` + `ResponseTurnFlow`，每个 ~150–200 行，共享 `TurnStateStore` 与 `TurnSlots`）在单控制线程上执行 `BargeInTurnFlow.HandleBargeInConfirmed(ownerTurnId, lease, source, diagnostics)`，**严格按以下 7 步顺序执行**：
   1. **校验**：验证 `_state.ConversationState == Speaking && _state.TurnId == ownerTurnId`（声纹模式另校验 `lease.Authorized`）；不满足则立即 `_nearEnd.Abort(lease)` 返回，**绝不先提交后回滚**。
   2. **发布 `Heard`（EO-15）**：此时 `TurnState` 仍为 `Speaking`，入队 `BargeInValidation(Heard, source, diagnostics)`（不伴随 `StateChanged`）。
   3. **唯一物理停播**：先 `_playback.StopOwnedPlayback(ownerTurnId)`（含清设备队列与重置 startup guard），再 `_response.Cancel(ownerTurnId)`（旧回合移入 `Retiring`），同一步通知 Benchmark Probe（`"effect.stop-playback"` / `"effect.cancel-response"`）。
   4. **发布 `Accepted`（EO-12 / EO-13）**：入队 `BargeInValidation(Accepted, reason: speaker-match | audio-confirmed)` 到 FIFO `AssistantEventPublisher`。
   5. **提交新 `TurnState` 并发布 `StateChanged(Speaking → Listening)`（EO-13）**：原子发布 `TurnState(Listening, newTurnId, IsPlaybackBargeIn: true, CompletedFlags: None)` 到 `TurnStateStore`，随即入队 `StateChanged(Speaking → Listening)`。
   6. **提交近端采集与清理候选（修复 P0-5 与 Bug #8）**：此时 `TurnStateStore` 已公开为 `Listening / newTurnId`，安全调用 `_nearEnd.CommitCapture(lease, newTurnId)` 并清空 `SpeechCandidateBuffer`（防止 `Thinking → Speaking` 残留候选泄漏）。
   7. **启动 ASR 与解锁预览（闭环 P0-5 / EO-21）**：调用 `_recognition.PrepareAsync(newTurnId)`；当会话就绪后在 `RecognitionSession._previewLock` 内调用 `OpenPreview()`——因 `Accepted` 在步骤 4 已进入单线程 FIFO 发布队列，后续任何 `UserSpeaking` 严格晚于 `Accepted`（EO-21）且在 `BeginTerminalDrain` 关闭（EO-20）。

4. **ASR 整句完成与启动失败恢复（闭环 §8.3.2 & EO-14 退役迁移）**：
   - **打断回合 ASR 完成**：若 `_state.IsPlaybackBargeIn` 为 `true`，直接在 `TurnEngine` 执行 5 行文本过滤：`IsMeaningfulPlaybackBargeInText(text)` 且 `!_echoGuard.Match(text).IsMatch`。有效则发布 `UserSpoke` → `Thinking` → 启动 `ResponseRunner`；无效则静默完成回合回到 `Idle`（含连续对话/唤醒回归判定），**不再发射第二个 `BargeInValidation`**。
   - **ASR 启动失败恢复（迁移原 EO-14 存活语义）**：无论是普通回合还是已接受的播放期打断回合，当 `RecognitionFailed` 到达且 `msg.TurnId == _state.TurnId`：
     1. 转移 `TurnState` 至 `Idle` 并发布 `StateChanged(→Idle)`；
     2. 若为打断回合，调用 `_nearEnd.StopCapture(turnId, startCooldown: true)`；
     3. 释放会话与 `ActiveTurn`、清理候选、重开 `InputGate`；
     4. 若 `!ContinuousConversationEnabled && _wakeup is not null`，调用 `_wakeup.ReturnToWakeWord()` 并发布 `WakeModeChanged(→WaitingForWakeWord)`——**完整保住唤醒回归语义，不会卡死在 `Listening` 或漏退唤醒态**！

---

### 3.4 核心设计 #3：统一生命周期 `AssistantLifecycle`（修复 Bug #6、#9b）

将原 10 个生命周期文件（1,126 行）收敛为 **2 个类**：
- **`AssistantLifecycle`（~320 行）**：
  - 单一 `_lock` 保护 `State`（配 `Volatile` 读）、`_runCts`（配不可逆 `volatile bool _stopping` / `_disposed` 标志，彻底消除 `Detach()` 后 `IsStopping` 翻回 `false` 的竞态！）、`_startupTask`、`_stopTask`、`_subscriptionsAttached`、`_faultLatched`（**唯一全局致命故障闩锁**，解耦 `BargeInDataPlaneController`）、`_startedParticipants`。
  - 固定拓扑启停表（`ConversationLifecycle → Speaker → Wakeup → BargeIn → AudioFrontend`）与失败逆序回滚；仅释放 `AssistantOwned` 对象。
  - **未启动实例 `Dispose()` 零线程启动**：若 `State == Created`，直接标记 `Disposed` 并释放拥有资源，绝不调用 `ControlLoop.EnsureStarted()` 或启动 `AssistantEventPublisher` 线程。
- **`AssistantTaskSupervisor`（~95 行）**：保留后台监管与 `StopAsync` 汇合，删除单值枚举 `AssistantTaskFaultPolicy`。

---

### 3.5 核心设计 #4：`Modules/Recognition` 池化单 Channel 架构（闭环 P0-7）

将 16 文件（2,471 物理行）精简为 **~6 文件（~850 行）**，彻底替代手写 `MemoryBarrier` 双轨与 70 行 `TryAttachCaptureSession` 重试环：

1. **零分配池化块 `PooledAudioChunk`**：
   ```csharp
   internal readonly record struct PooledAudioChunk(float[] Buffer, int Length, bool ReturnToPool)
   {
       public ReadOnlySpan<float> Span => Buffer.AsSpan(0, Length);
       public void Release() { if (ReturnToPool) ArrayPool<float>.Shared.Return(Buffer); }
   }
   ```
   - 来自 `ReadOnlySpan<float>`（如近端采集热路径）时从 `ArrayPool<float>.Shared.Rent(span.Length)` 租借并拷贝（`ReturnToPool = true`），**音频线程零 GC 堆分配**；来自已分配的 `float[]`（如 VAD 回调数组）时直接零拷贝包装（`ReturnToPool = false`）。
   - **4 条出口保证归还**：① 消费线程喂完 `_provider.FeedAudio` 后 `finally` 归还；② `TryWrite` 失败（满/关闭）立即归还；③ 取消/清队时排空 Channel 逐个归还；④ 会话 `Dispose` 兜底排空归还。
2. **有界容量（256）与显式溢出故障映射**：
   - `Channel.CreateBounded<PooledAudioChunk>(new BoundedChannelOptions(256) { SingleReader = true, SingleWriter = false })`。
   - `TryFeedAudio` 纯非阻塞 `TryWrite`：若会话正在关闭返回 `true`（忽略迟到尾帧）；若未关闭却队满，立即归还 chunk 并返回 `false` → 调用方映射为 **`VBX-CTRL-020` 致命故障**（绝不静默丢帧）。
3. **在途写入 quiescence 与 `Finish` 排空协议（解决 P0-7 竞态）**：
   - 保留控制循环在处理 `SpeechEnded` 前先排空 `SpeechBoundaryIngress` 缓冲的顺序（确保已产生的 VAD 帧先入 Channel）。
   - `RecognitionSession` 维护原子 `int _admissionClosed` 与 `int _inFlightWriters` + `TaskCompletionSource _writersIdle`：
     - `TryFeedAudio` 先原子递增 `_inFlightWriters`，若 `_admissionClosed != 0` 则递减（归零时触发 `_writersIdle`）并返回；否则 `TryWrite` 后递减。
     - `BeginFinish()` 先原子置 `_admissionClosed = 1` → 等待 `_inFlightWriters == 0`（带 5s 超时保护）→ 调用 `_audioChannel.Writer.TryComplete()` → `await _feedTask`（自然排空所有已入队预滚与实时 PCM，彻底取代 `DrainFullyAsync` + `WaitForInFlightFeedExitSafelyAsync`）→ 调用 `_provider.FinishSessionAsync(...)`。
   - 真实缓冲层级诚实界定为 **3 层（非旧 6–7 层）**：`候选预滚缓冲 → 单会话 Channel → Provider 内部队列`。
4. **EO-20 / EO-21 预览互斥与统一终态机**：
   - 保留 `RecognitionSession._previewLock`：`OpenPreview()`、`TryPublishPreview()`（直接入队 `AssistantEventPublisher._queueLock`）与 `BeginFinish()` / `BeginCancel()` 关预览共用同一锁，无条件保障 EO-20 与 EO-21。
   - 合并 `CompleteTerminalOperationAsync` 与 `CompleteCancelOperationAsync` 为统一 `RunTerminalAsync(bool finish)`，保留 `AsyncLocal` 防流阅读器自等死锁。

---

### 3.6 核心设计 #5：`Modules/BargeIn` 的 5+1 近端收敛与 `RenderAware` 归位（闭环 P0-8）

1. **`NearEndCoordinator`（5 协作体 + 1 协调器，保留唯一私有状态锁保障复合事务一致！）**：
   - 吸收 P0-8 评审结论：**不拆散复合事务的状态锁**（两路音频回调依赖单锁在 `Discontinuity`、`TryCommitCapture`、`TryActivatePendingCapture` 中保持跨状态原子一致），而是：
     - **保持 `NearEndCoordinator` 持有唯一私有状态锁 `_lock`**，其内部直接组合 **5 个精简无锁协作体**：
       1. `NearEndTimeline`（合并 `NearEndTimelineBuffer` + `NearEndEndpointTracker`）
       2. `NearEndCaptureState`（合并 `NearEndCaptureStateMachine` + `NearEndCapturePlanner` + `PendingTimer`）
       3. `NearEndConfirmationJournal`（确认租约与待提交日志 + 诊断快照 + `_lastCandidateOutcome`）
       4. `PlaybackDuckingPolicy`（仅无声纹模式装配，含每 owner 序列号）
       5. `INearEndTriggerStrategy`：`AcousticNearEndTrigger` / `SpeakerNearEndTrigger`（含候选状态与等待槽，统一使用注入的 `TimeProvider` 替代 `Environment.TickCount64`）
     - **瘦身关键**：彻底消除原 `NearEndState` 57 个方法、10–12 参 `out` 的跨文件搬运层；把 PCM 拷贝（能移出锁的）、数组分配、时钟调用（改为方法外部读取时间戳后传入）以及全部外部调用移出状态锁，锁外使用 `(StreamEpoch, Generation)` 复核；用栈上轻量 struct 指令直接替代堆分配的 `NearEndEffect` record！
   - **7 种原 `NearEndEffect` 与 7 端口的无分配落点映射表（闭环 P0-8）**：

| 原 `NearEndEffect` / 端口 | 新直接落点（均在状态锁与 `_feedGate` 释放后执行） | 并发/顺序保护 |
|---|---|---|
| `DuckPlayback` / `IPlaybackDuckingControl` | `PlaybackDuckingExecutor`（保留原 `_playbackGate` + 每 owner 单调序列号表）→ `SpeechPlaybackCoordinator.TryDuckPlayback` | 过期序列直接跳过，失败回滚；加“旧 restore 不覆盖新 duck”并发单测 |
| `RestorePlayback` / `IPlaybackDuckingControl` | 同上 → `SpeechPlaybackCoordinator.TryRestorePlayback` | 同上 |
| `QueueConfirmation` / `IActiveNearEndSignalSink` | `ControlMailbox.TryEnqueueCritical(ControlMessage.BargeInConfirmed(...))` + 自增 admission 计数 | 零分配、无锁 |
| `PublishSpeechEnded` / `IActiveNearEndSignalSink` | `ControlMailbox.TryEnqueueCritical(ControlMessage.NearEndSpeechEnded(...))` | 零分配、无锁 |
| `FeedRecognition` / `INearEndRecognitionAudioSink` | 直接调 `RecognitionPipeline.TryFeedAudio(turnId, span)`（移除套娃 `RecognitionNearEndAudioSink`） | 保持 `_feedGate` 串行 |
| `CancelSpeakerCandidate` / `ISpeakerVerifier` | 直接调 `ISpeakerVerifier.Cancel(candidateId)` | 锁外执行 |
| `ResetRecognition` / `ReportDataPlaneFault` | 直接调 `RecognitionPipeline.ResetAudio(turnId)` / `ControlMailbox.TryTerminate(failure)` | 锁外执行 |

2. **`RenderAware` 归位与安全整理**：
   - 将 `Realtime/Timeline/` 中 **5 个 DTD 专用文件（826 行）** 迁回 `Modules/BargeIn/RenderAware/`；**保留共享的 `CaptureTimelineReservoir.cs`**（由 `NearEndTimeline` 与 `ProcessedSpeechTimelineLocator` 共用）。
   - **`RenderAwarePlaybackBargeInDetector` 只做文件级/纯函数整理，严禁拆分 `_sync` 单锁**，确保逐帧确定性与数学零漂移；清理 `RuntimeEchoProfile._probability` 死直方图与 `AdaptiveRenderDelayTracker` 重复共识代码及 `num..num9`。
   - 清理 `BargeInDetector` 确证不可达的 Speaking 抑制/裁剪死代码，合并 `BargeInDecisionJournal`（去掉双锁）与 `BargeInDiagnosticsCoordinator`。

---

### 3.7 核心设计 #6：`Modules/Speaker` 纯叶化与无损直通

- **100% 保持 14 个模块 `public` 类型（3 AudioFrontend + 11 Speaker）签名兼容**，保证 `SpeakerEnrollment` 在无 IVT 边界下零改动编译。
- 迁出 `VadSpeakerGate` + `VadSpeakerGateHost` 到 `Runtime/Control/`，使 `Modules/Speaker/` 成为零依赖 `Runtime/TurnBoundary` 的纯净叶模块。
- **静态 `SpeakerDecisionPolicy` 无损直出**（吸收 §8.8.1 提醒）：确保 `SpeakerVerificationResult` 与返回的决策元数据完整保留 `PendingWindow`、`Reason`、`HighConfidence`、`ReportedScore`、`LogLikelihoodRatio`、`CompetitorScore`、`OrthogonalOwnerScore`、`UsedStrongUpstreamEvidence`、`UsedRecentOwnerPrior` 全部语义，通过等价性回归单测证明零信息丢失。
- 合并选窗与读缓存单遍扫描；拆分 `SpeakerInferenceScheduler` 队列与执行器（去掉锁内 LINQ）；将 `SpeakerAudioTimelineBuffer.TryCompactSpeech` 的 `ComputeCompactedQuality` 移出 `_lock`；抽出 `SpeakerSpeechCompactor`；统一 3 处推理超时逻辑；修复 `OwnerSpeakerProfile.WithVariant` 多变体保存或明确保留语义。

---

### 3.8 核心设计 #7：其余能力模块与组合层

- **`Modules/Playback`**：删 `AudioResamplerPool`、`ISpeechSynthesizer`+`SpeechSynthesisStreamAdapter`；`SpeechPlaybackCoordinator` 直持单 `AudioResampleService` + `BoundedPlaybackQueue`，内联冗余别名（保留 `StopCurrentSpeechPlayback` 实际调用路径）；将 `IPlaybackStartedSink` / `IScheduledSpeechSink` 转为**构造注入委托**避免反依赖；拆出 `PrerollGate.cs`。
- **`Modules/Response`**：按 `AGENTS.md` 拆开 `ConversationResponseAdapter.cs` 6 个顶级类型；去掉重复流协议校验与无效 `StartResponseAsync` 往返；融入 `Active/Retiring` 上下文生命周期消除 `_pendingResourceReleases` 字典。
- **`Modules/Wakeup`**：`WakeupDetectorAdapter` 自持 `_enabled` 与 `WakeupSessionGate` 彻底解耦（打破 `_stateLock → _lock` 跨类嵌套）；合并 `WakeupAudioBuffer`（去私锁）到 `WakeupPreRollTimeline`；消除双坐标系与重复 `ClearForStart`/`ClearForRestart`。
- **`Modules/TurnBoundary`**：删 `VadTurnBoundaryAdapter`、`ITurnBoundarySource`、`TurnBoundarySpeechEventArgs`（直接订阅 `IVoiceActivityDetectService`，消除每帧堆分配）；迁出 BargeIn 专用模型字段。
- **`Modules/AudioFrontend`**：删 `IDuplexAudioFrameSource`（事件并入 `IAssistantAudioFrontend`）；合并重复的输入/输出内部包装；保留 3 个 `public` 声纹采点类型。
- **`Composition`**：保留全部公开 `Api/Configuration/*` 与 `AssistantCompositionException`；修复 `VoiceAssistantBuilder.EnsureOptionsUnset` 顺序陷阱；删除 3 个不可达 `VBX-COMP` 分支；消除重复构造 `AssistantAudioFormat`；工厂缩至 ~180 行。
- **`Diagnostics`**：删 `AcousticProcessingDiagnosticsAdapter` + `AcousticProcessingMetricsSnapshot` + `KernelDecisionObservation`；`CaptureConversationPipeline` 移除冗余 `_aecMetrics.SampleIfDue()`；保留并精简 `VoiceAssistantBenchmarkProbe`（完整保持 Benchmark 内部契约）。

---

## 4. 新锁顺序（Lock Hierarchy）

全系统维持严格的 **4 级无环锁序**（由外到内，严禁反向嵌套；严禁持锁执行 `await`、用户回调、日志 I/O；**音频回调路径严禁获取 Level 1 锁或无界阻塞**）：

1. **Level 1 — 生命周期锁**：`AssistantLifecycle._lock`（仅 `StartAsync`/`StopAsync`/`Dispose`/故障收敛获取；实时音频线程永不进入）。
2. **Level 2 — 近端顺序操作门**（三门互斥，严禁互相嵌套）：
   - `NearEndCoordinator._feedGate`（串行化近端 ASR 补喂、直喂与 pending 激活）
   - `SpeakerNearEndTrigger._evalGate`（串行化声纹评估，严禁嵌套在 `_feedGate` 内）
   - `PlaybackDuckingExecutor._playbackGate`（在释放所有近端状态锁与 `_feedGate` 后获取，随后可进入 Level 3 `SpeechPlaybackCoordinator._gate`）
3. **Level 3 — 模块私有短锁**（纯内存快速读写，互不交叉）：
   - `NearEndCoordinator._stateLock`（唯一近端复合状态锁；不内含 PCM 拷贝外的外调或分配）
   - `RecognitionPipeline._lock` → `RecognitionSession._previewLock`
   - `SpeechPlaybackCoordinator._gate`
   - `WakeupSessionGate._lock`（与 `WakeupDetectorAdapter._stateLock` 完全解耦，互不嵌套）
   - `SpeakerAudioTimelineBuffer._lock` / `SpeakerEvidenceCache._lock` / `SpeakerInferenceScheduler._lock`（均无音频质量重计算与 LINQ 分配）
   - `RenderAwarePlaybackBargeInDetector._sync`（保持原单锁，零拆分）
   - `TurnStateStore._changeLock`（仅通知变更等待者）
   - *(注：`ControlMailbox` 音频关键路径使用无锁 `BoundedMpscQueue`，不进入任何 monitor 锁。)*
4. **Level 4 — 发布边界叶锁**：`AssistantEventPublisher._queueLock` / `_progressLock`（允许在 `RecognitionSession._previewLock` 内非阻塞入队以无条件保障 EO-20，零反向回调）。

---

## 5. 外部兼容矩阵与内部契约冻结清单

| 关联项目/资产 | 影响级别 | 精确兼容动作与说明 |
|---|---|---|
| **NuGet / SemVer 公开 API** | **SemVer-major（已确认）** | 1) 删除 `Hosting/`（3 个 public `Add*` 扩展 + `VoiceAssistantRuntimeInfo` + `Hosting.Abstractions` / `Options` 直接引用）；2) 迁出 public `RecognitionAudioRecordingService` 至 Demo；3) EO-14 退役（公开枚举值 `BargeInValidationKind.Rejected` 保留源码兼容，但运行期不再发射）。其余全部 `VoiceAssistant` 方法/事件（含 `EnqueueSpeechAsync` 两重载、`StopCurrentSpeechPlayback`、`UserSpeaking`）、全部 `Api/Configuration` 10 个配置类、全部 `SpeakerEnrollment` 14 个模块公开类型 **100% 保持兼容**。 |
| **`README.md` / `README.en.md`** | 同步更新 | 移除 `README.md:154`、`README.en.md:153` 中对 `VoiceBox.Assistant.Hosting` 的注册说明，保持与代码一致。 |
| **`VoiceAssistantDemo`** | 极小改动 | 迁入 `RecognitionAudioRecordingService.cs` 并同步 `Program.cs` 引用；其余 `Plan01–04`、`AssistantConsolePresenter` 零改动。 |
| **`VoiceBox.Assistant.SpeakerEnrollment`** | **零改动** | 14 个模块公开类型（3 AudioFrontend + 11 Speaker）+ `Api/Configuration` 100% 兼容，无 IVT 边界不变。 |
| **`VoiceBox.Assistant.AecChallenge.Benchmark`** | **冻结内部契约** | 依赖非字符串匹配，而是严格内部契约：① 8 个 internal 类型（`VoiceAssistantBenchmarkProbe`、`VoiceAssistantBenchmarkSnapshot`、`ControlTraceEntry`、`ICapturePositionView`、`IInterruptionAdmissionProgressView`、`BargeInDecision`、`ActiveNearEndDiagnosticSnapshot`、`SpeakerPurposeSet`）；② `RenderAwareBargeInSnapshot` 约 65 个字段；③ `BuildForBenchmark`、`VoiceAssistantOptions.CopyTo`；④ `IInterruptionAdmissionProgressView.HasSettledAllInterruptionAdmissions` 结算时序与 `ObserveControlPlaneProgress` 回调（`SelfChecks.cs:41-73`、`BargeInCorpusEvaluator.cs:395-401`、`EndToEndEvaluator.cs:735-741`）。重构全程保持上述契约完整，同步微调少量命名空间 `using`。 |
| **`VoiceBox.Assistant.Tests`** | 同步演进 | 删除 `HostingTests.cs` 后基线由 49 → 48，并新增 §6.3 的 12 项核心回归测试；重写 `ArchitectureBoundaryTests`：① 移除 `Hosting` 例外，升级为全域严禁 `IServiceProvider`；② 将原 `Kernel` 命名空间规则改写为 `TurnStateMachine` 纯核零外层依赖规则；③ 模块单向依赖规则采用“**基线白名单（记录现有耦合点）+ 零新增违规 + 随 Phase 2–5 逐项清零**”的渐进门禁；④ 保持 `SpeakerEnrollment` 无 IVT 断言。 |

---

## 6. 分阶段实施路线图与硬验收门禁

### 6.1 分阶段计划（Phase 0 ~ Phase 6 + Post-Refactor）

| 阶段 | 核心交付 | 独立提交/回滚粒度 |
|---|---|---|
| **Phase 0：基线冻结与门禁建设（前置必做）** | 1) 冻结 EO-01~EO-21 现行 Golden Trace 基线测试；2) 运行并存档 `AecChallenge.Benchmark --self-test` 与语料黄金指标/证据 CSV；3) 生成 `VoiceBox.Assistant` 公开 API 类型签名快照；4) 增加音频入队 0-alloc 与 `enqueue→dispatch` 延迟探针单测；5) 在 `VoiceBox.Assistant.csproj` 率先启用 `TreatWarningsAsErrors` 并清零当前 warning | 独立 PR/Commit（纯测试与基线，0 生产行为变更） |
| **Phase 1：低风险独立减法 + 热点性能 Bug 修复** | 1) **独立提交 1a**：删除 `Hosting/` + `HostingTests.cs`，先为 `RenderAwareDtdService` 增直接构造重载并移除 `Hosting.Abstractions`/`Options` 直接包引用，同步更新 `README*.md`；2) **独立提交 1b**：迁出 `RecognitionAudioRecordingService` 至 `VoiceAssistantDemo`；3) **独立提交 1c**：删 `KernelDecisionObservation`、`AcousticProcessingDiagnosticsAdapter`、`AudioResamplerPool`、`AssistantTaskFaultPolicy`、`AssistantWakeupObservation` 等确证死代码；修复 `SpeakerAudioTimelineBuffer` 锁内质量计算（#5）、`SpeakerInferenceScheduler` 锁内 LINQ（#12b）、`RuntimeEchoProfile` 死直方图（#12c）、`CaptureConversationPipeline` 冗余采样（#12a） | 拆 3 个独立原子提交，每步可单独回滚 |
| **Phase 2a：控制通道与统一生命周期** | 1) 落地双通道无锁 `ControlMailbox`（Critical 无锁 MPSC + Normal/Lifecycle 配额 24/8 + `ControlVerdict` 完成回执 + `FailAllPending` + `IInterruptionAdmissionProgressView` + 单 waiter 无丢唤醒 + 原子 Stop Barrier），根除 Bug #2（`VBX-CTRL-002`）与 Bug #3（`VBX-CTRL-004`）；2) 合并 10 个生命周期文件为 `AssistantLifecycle` + `AssistantTaskSupervisor`，根除 Bug #6（竞态/Detach 回弹）与 Bug #9b（未启动 `Dispose` 起线程） | 独立提交，先于状态机重写验证并发稳定性 |
| **Phase 2b：`TurnStateMachine` + `TurnEngine` + EO-14 退役** | 1) 保留不可变引用类 `TurnState` + `TurnOnceFlags` 幂等位 + 纯 `TurnStateMachine`；2) 以 `TurnEngine`（`Active + Retiring` 双槽 + `Listening/BargeIn/Response` Flows，纳入 `BackgroundResponseStarted` 与 `owner=null` 播报隔离）取代 `TurnReducer` 翻译链/3 大 Handler/僵尸 `ValidationTurn`；3) 按 P0-5 精确 7 步序实现单步打断；4) 退役 EO-14 并迁移 ASR 启动失败唤醒回归；5) 根除 Bug #4、#7、#8、#9c | 独立提交，配套全量 EO Golden Trace 与打断单测 |
| **Phase 3：识别、播放、回复、唤醒、边界、前端瘦身** | 1) `RecognitionSession` 按 P0-7 规格改池化单 `Channel<PooledAudioChunk>` + 满映射 `VBX-CTRL-020` + 在途写入 quiescence + 统一终态机 + `_previewLock` 保 EO-20/21；删 `RecognitionTurnOwner`；2) `Playback` 抽 `BoundedPlaybackQueue`、直持单 resampler、删 `ISpeechSynthesizer` 壳、`IPlaybackStartedSink`/`IScheduledSpeechSink` 改为委托；3) `Response` 拆 `ConversationResponseAdapter.cs` 6 类型、删重复协议校验与空转 `StartResponseAsync`；4) `Wakeup` 解耦 `WakeupDetectorAdapter` 锁嵌套并合并 `WakeupAudioBuffer`；5) `TurnBoundary` 删 `VadTurnBoundaryAdapter` 消除每帧分配；6) `AudioFrontend` 去重 | 按模块拆 2–3 个清晰提交 |
| **Phase 4：`Modules/BargeIn` 归位与 5+1 收敛（严格分步）** | 1) 先迁 `Realtime/Timeline` 5 个 DTD 类（826L）回 `BargeIn/RenderAware/`（留 `CaptureTimelineReservoir` 共享）；2) 清理 `BargeInDetector` 死逻辑、`BargeInDecisionJournal` 双锁，对 `RenderAwarePlaybackBargeInDetector` 仅做文件级纯函数整理（`_sync` 不动）；3) 最后将 `NearEndState` 及其 21 卫星收敛为 **5 协作体 + 1 `NearEndCoordinator`（唯一私有状态锁）**，按 P0-8 落点表移除堆分配 `NearEndEffect` 与 10 微接口，冷却改用注入 `TimeProvider`（#9a） | 拆 3 个子提交；声学黄金向量逐比特比对 |
| **Phase 5：`Modules/Speaker` 纯叶化与管道直通** | 迁出 `VadSpeakerGate` 到 `Runtime/Control/`；静态 `SpeakerDecisionPolicy` 无损直出（等价性测试覆盖全部字段）；合并选窗与读缓存单遍扫描；拆分 `SpeakerInferenceScheduler` 队列与执行器；抽出 `SpeakerSpeechCompactor`；统一 3 处 `BoundedInferenceDeadline`；修复 `OwnerSpeakerProfile.WithVariant`（#10）；清理 15+ 死成员 | 独立提交，验证 `SpeakerEnrollment` 零改动编译通过 |
| **Phase 6：Composition 整洁化、边界测试与总验收** | 修 `VoiceAssistantBuilder.EnsureOptionsUnset` 顺序陷阱、删 3 个不可达 `VBX-COMP` 分支、精简 `AssistantRuntimeFactory`；清零 `ArchitectureBoundaryTests` 模块依赖白名单；全量门禁总验收并同步收尾 `docs/voicebox-assistant-architecture.md` | 最终收口提交 |
| **Post-Refactor 专项（独立立项）** | 在重构后的新基线上再次冻结 Benchmark 证据，针对 `RenderAwareDtdEvidencePolicy.cs:89-93` 补单测并基于 `AecChallenge.Benchmark` 语料做 A/B 指标验证后独立修复 | 独立分支/PR，不与架构重构混杂 |

### 6.2 逐阶段硬验收门禁（8 项全绿方可进入下一阶段）

1. `dotnet build src/VoiceBox.All.slnx` 0 Error（含 Demo、SpeakerEnrollment、Benchmark、Tests）。
2. `VoiceBox.Assistant` 在 `TreatWarningsAsErrors=true` 下 0 Warning。
3. `dotnet test src/Assistant/Test/VoiceBox.Assistant.Tests` 全绿（Phase 1a 后从 49 更新为 48，随新增回归逐步增长）。
4. 更新后的 `ArchitectureBoundaryTests` 全绿（含全域禁 `IServiceProvider`、纯核隔离、`SpeakerEnrollment` 无 IVT、模块依赖白名单不增反减）。
5. `VoiceBox.Assistant.AecChallenge.Benchmark` 独立 Exe `--self-test` 全绿（且 Phase 4 后声学黄金向量与 Phase 0 基线一致）。
6. EO-01~EO-13、EO-15~EO-21 Golden Trace 零未声明差异；EO-14 差异严格匹配 §1.4 退役说明。
7. 音频入队 0-allocation 断言 + `enqueue → control dispatch` p99 ≤ 1 callback period、max ≤ 2 callback period。
8. 公开 API 快照 diff：除 §1.2 已确认的 `Hosting/` 删除、`RecognitionAudioRecordingService` 迁出外，零未计划的公开签名破坏。

### 6.3 必须新增/改写的 12 项核心回归测试

1. EO-01 ~ EO-13、EO-15 ~ EO-21 端到端 Golden Trace（含 `Heard ≺ Accepted ≺ Listening`、`Accepted ≺ UserSpeaking`、`UserSpeaking ≺ UserSpoke`）。
2. 播放期打断单次停播 + 迟到停播绝不误杀新回合，且绝不误伤 `owner=null` 宿主主动播报。
3. 打断回合 ASR 启动失败 → `Listening → Idle` + 停止近端采集/冷却 + 非连续对话唤醒模式回归 `WaitingForWakeWord`。
4. `StopAsync` 并发在途 completion 不再触发 `VBX-CTRL-004` 致命故障且配额零泄漏。
5. 未 `StartAsync()` 的实例调用 `Dispose()` 零创建控制线程与事件发布线程。
6. `ControlMailbox` `capacity-1 / capacity / capacity+1 / Stop barrier / terminal fault` 并发压力测试。
7. 同回合重复 `ResponseCompleted` / `PlaybackCompleted` 严格只发射一次事件（EO-18 `TurnOnceFlags`）。
8. EO-21（`Accepted ≺ UserSpeaking`）与 EO-20（`BeginTerminalDrain` 后零 `UserSpeaking`）并发测试。
9. 音频回调 `TryEnqueueCritical` 0-allocation + 延迟预算基准断言（确定性时钟）。
10. `NearEndCoordinator` 流断开（`HasDiscontinuity` / `StreamEpoch` 变更）跨组件一致性 + “旧 restore 绝不覆盖新 duck”并发测试。
11. `SpeakerDecisionPolicy` 静态化前后全字段等价性单测（覆盖 `PendingWindow`/`Reason`/`HighConfidence`/`ReportedScore`）。
12. `SpeakerEnrollment` 在无 `InternalsVisibleTo` 下零改动编译与端到端注册单测。

---

## 7. 评审结论吸收与修订追踪表（Review Resolution Log）

下表记录对 v1 外部架构评审（基线 `598c358`）全部关键意见的核查与吸收结果：

| 评审编号 | 评审意见核心 | 核查与采纳结论 | v2 修订落点 |
|---|---|---|---|
| **总评准则** | 以“状态单一所有者、消息单一表示、不变量可执行”为第一目标，文件数降级为结果指标 | **完全采纳** | §1.1 |
| **P0-1** | `TurnState` 不能用 `readonly record struct` + `Volatile`（编译/撕裂/`ReferenceEquals`） | **完全采纳**（已实测 `TurnStateStore.cs:19,50`） | §3.3（保留 `sealed record` 类 + `ITurnStateView`） |
| **P0-2** | 删 `ControlOperationRegistry` 会丢 EO-08 完成回执与 Benchmark admission 视图 | **完全采纳** | §3.2（`ControlVerdict` 回执 + `FailAllPending` + `IInterruptionAdmissionProgressView`） |
| **P0-3** | 删 `OperationCorrelationGate` 会导致同回合重复 `ResponseGenerated` 违反 EO-18 | **完全采纳**（已实测 `TurnReducer.cs:182-192`） | §3.3（`TurnOnceFlags` per-turn 位掩码） |
| **P0-4** | `ControlMailbox` monitor 锁不能进音频路径；须保 3 容量、EO-16 故障定序、配额防泄漏与无丢唤醒 | **完全采纳** | §3.2（Critical 保持无锁 `BoundedMpscQueue` + Normal/Lifecycle 24/8 配额 + 原子 barrier + 单 waiter 证明） |
| **P0-5** | EO-21 不能只靠 `TurnState.PreviewAllowed`；`NearEndCapture` 必须在状态提交之后 | **完全采纳** | §3.3（7 步精确顺序 + 保留 `RecognitionSession._previewOpen`） |
| **P0-6** | 单槽 `ActiveTurn` 覆盖不了退役回合、`BackgroundResponseStarted` 与 `owner=null` 宿主播报 | **完全采纳** | §3.3 & §1.4（`Active + Retiring` 双槽 + 三类所有权显式建模） |
| **P0-7** | `RecognitionSession` 单 Channel 须池化 0-alloc、满映射 `VBX-CTRL-020`、写入 quiescence、修正缓冲层口径 | **完全采纳** | §3.5（`PooledAudioChunk` + `_inFlightWriters` quiescence + 3 层口径） |
| **P0-8** | `NearEndState` 拆 4 协作体遗漏 Journal/诊断/7 端口且跨锁不一致；`Detector._sync` 不可拆 | **完全采纳** | §3.6（**5 协作体 + 1 `NearEndCoordinator` 单私有锁** + 7 端口落点表 + `Detector._sync` 不动） |
| **EO-14 / ASR 失败** | 不能声称“EO-01~21 100% 保留”，须显式退役 EO-14 并迁移 ASR 启动失败唤醒回归 | **完全采纳**（并核实生产路径 `alreadyAccepted` 细节） | §1.4、§3.3、§5 |
| **事实修正 #1–#26** | 362 文件、`NearEndState` 57 成员、`Realtime/Timeline` 6 文件/5 DTD 类 826L、`Options.Create` 依赖、14 模块公开类型口径、死代码误报剔除、`IPlaybackStartedSink`/`IScheduledSpeechSink` 改委托、Bug #6 降级单向锁嵌套、Bug #1/#7/#10/#12a 口径、Benchmark 内部契约（非字符串匹配）、SemVer-major 声明、README 更新、49→48 测试与白名单门禁 | **全部核实并吸收**（附：核实 `VoiceBox.Core` 传递引 `Options`，仍优先在 Phase 1 补 `RenderAwareDtdService(RenderAwareDtdOptions)` 重载彻底脱钩） | §1.2、§2.1、§2.2、§3.6–§3.8、§5、§6 |
| **路线图调整** | 新增 Phase 0 基线冻结、拆 Phase 2a/2b、重排 Phase 4、8 条硬门禁与 12 项必补回归测试 | **完全采纳** | §6.1、§6.2、§6.3 |
