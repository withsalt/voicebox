# VoiceBox.Assistant 深度体检与清理优化清单

> **调研范围**：`src/Assistant/VoiceBox.Assistant`（**504 个 `.cs` 文件**）、`src/Assistant/Test/VoiceBox.Assistant.Tests`（含 15 个 `Architecture/` 架构测试文件）与 `src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark` 的全量符号交叉检索。
>
> **已确认的本轮边界与原则**：
> 1. **坚持“一个类一个文件，文件名与类名一致”**（遵循 `AGENTS.md`）：**不为了压低文件数量去硬合并多个类型**，追求的是文件“精”——通过删除真正多余的类型（假接口、纯透传壳、冗余对象）让每个留存文件都恰到好处。
> 2. **公开配置面暂不处理**：当前处于项目开发期，保留 `Api/Configuration/` 全部公开参数与校验器，方便随时调参。
> 3. **测试项目暂不专门重构**：不花精力拆分/整理测试项目；对生产架构优化时，明确区分 **【Tier 1：零测试改动即可安全落地】** 与 **【Tier 2：采用更优架构设计，仅需清理/微调锁死旧内部结构的反射架构测试】**。
> 4. **保留宿主主动插播 API**：`VoiceAssistant.EnqueueSpeechAsync`、`StopCurrentSpeechPlayback` 及 `Api/Playback/` 完整保留。
> 5. **保留轻量诊断视图**：`Hosting/Diagnostics/VoiceAssistantDiagnostics`、`BuildWithCompositionInfo()` 及 `Hosting/Models/` 快照作为轻量诊断视图保留。
> 6. **允许架构变更，不死板沿用现有架构**：只要有更清爽、自然、优雅的设计，可直接演进架构，不必被旧版的“微内核全套壳子 / 11 跳转发链 / 7 切面端口”束缚。
> 7. **延后硬骨头（留待下阶段啃）**：① 核心巨型协调器定向拆解；② 抛弃非流式 ASR 并收敛至 `IStreamASRService`。

---

## 全景诊断数据

| 指标 | 当前现状 | 问题本质 |
| --- | --- | --- |
| 源码总文件数 | **504 个 `.cs` 文件** | 大量过度切分的内部单实现接口与纯透传适配器 |
| 内部接口泛滥 | **107 个 `interface`，其中 87 个为内部单实现接口（81%）** | 经交叉检索，其中 **31 个内部接口在测试与 Benchmark 中为 0 引用** |
| 巨型类并存 | **42 个 ≥250 行文件**，最大单类 **2,231 行** | 外围薄壳过多，核心逻辑反而集中在少数巨无霸中 |
| 测试锁死效应 | 15 个 `Architecture/` 测试文件（~4,800 行）含大量反射断言 | 锁死了大量内部壳类、端口拆分与禁用委托规则（若不改测试，动刀范围须严格绕开这些反射断言） |

---

## 一、可删除的（Deletable）

严格按 **“测试项目不动”** 的约束拆分为两类：

### A 类：零测试/评测引用，本轮可直接安全删除（约 40+ 个冗余类型/文件）

1. **JSON 配置克隆器（1 文件）**
   - `Composition/Configuration/AssistantOptionsCloneSerializer.cs`（0 测试引用）
   - **原因**：为了深拷贝内存配置对象引入 `System.Text.Json` 序列化+反序列化，并写 `DefaultJsonTypeInfoResolver` Modifier 跳过 `Func<SessionOptions>` 再手工贴回；改为 `VoiceAssistantOptions` / `VoiceAssistantBargeInOptions` 内部手写显式 `Clone()`，更快、零反射、支持 AOT，且完全不改变任何公开配置面与行为。
2. **零引用的纯透传壳与中间类（5+ 文件）**
   - `Runtime/AssistantRuntimeHostSurface.cs`（114 行，0 测试引用）：仅把 `AssistantEventDispatcher` 的 9 个事件和状态转发给 `AssistantRuntime`，再由 `AssistantRuntime` 转发给 `VoiceAssistant`——砍掉此层消除三层同名事件套娃。
   - `Runtime/Lifecycle/Controllers/RuntimeConversationStateMirror.cs`（45 行，0 测试引用）：仅封装一个 `_state` 字段的 `ICommittedTurnObserver` 薄壳，可直接并入 `AssistantRuntimeLifecycle`。
   - `Runtime/Control/Adapters/PlaybackStartedIngressSink.cs`（34 行，0 测试引用）：单方法转发壳，仅投递一条 `PlaybackTransportStarted` 信号。
   - `Hosting/Models/VoiceAssistantHostInstance.cs`（17 行，0 测试引用）：仅用于 DI 内部同时挂 `Assistant` 与 `Diagnostics` 的小包装。
   - `Hosting/Configuration/VoiceAssistantBargeInModuleRegistration.cs`（16 行，0 测试引用）：DI 空标记类（保留注册语义可评估是否替换为轻量内部标识）。
3. **6 个零引用的 `NearEnd*Adapter` 纯转发适配器（6 文件）**
   - `Modules/BargeIn/Adapters/NearEndCaptureAdapter.cs`
   - `Modules/BargeIn/Adapters/NearEndRenderAdapter.cs`
   - `Modules/BargeIn/Adapters/NearEndEndpointAdapter.cs`
   - `Modules/BargeIn/Adapters/NearEndConfirmationAdapter.cs`
   - `Modules/BargeIn/Adapters/NearEndCaptureControlAdapter.cs`
   - `Modules/BargeIn/Adapters/NearEndResetAdapter.cs`
   - **原因**：这 6 个类每个 12~25 行，方法体全部是 `=> _dataPlane.Xxx(...)`！且在测试中均为 **0 引用**。让 `NearEndDataPlane` 直接实现这 6 个接口并填入 `NearEndPorts`，**既直接删掉 6 个无意义文件与一层虚调用，又 100% 满足 `RenderAwareDataPlaneContractTests` 对 `NearEndPorts` 契约的全部断言**（注：`NearEndTimelineAdapter` 在 `VoiceAssistantLifecycleTests` 中有 1 处直接引用，暂保留）。
4. **31 个零测试/零评测引用的内部单实现接口（详见第四节完整清单）**
   - 例如 `ISpeechPlaybackControlPort`、`IPlaybackCancellationPort`、`IPlaybackInterruptionPort`、`IRecognitionBoundaryPort`、`IRecognitionPreparationPort`、`IRecognitionSessionCleanupPort`、`IRecognitionTurnLifecyclePort`、`IBackgroundResponsePlaybackPort`、`IResponsePlaybackSession`、`IResponsePlaybackSessionFactory`、`IBargeInCandidateDiagnosticsPort`、`IBargeInDataPlaneResetPort`、`IBargeInDecisionResetPort`、`IBargeInRecognitionOutcomePort`、`IBargeInValidationOwnershipPort`、`IPlaybackTextEchoResetPort`、`ISpeechCandidatePort`、`ISpeakerGateBoundaryPort`、`ISpeakerGateCapturePort`、`IWakeupReplayAuthorizationPort`、`IWakeupDetectorActivationView`、`IAssistantStateProjectionSink`、`IPublicationFaultSink`、`IRenderAwareFaultSink`、`IRuntimeCancellationView`、`IWakeupDecisionSink`、`IAssistantControlIngressTerminator`、`IAssistantControlSignalSink`、`ITurnCompletionPort`、`IRuntimeStopPort`、`IRenderReferenceFrameSink`。
   - **注意**：删除前需逐一核对是否被 `ShellSurface.Fields` / `ArchitectureOwnershipContractTests` / `ControlLoopContractTests` 的反射断言间接检查，确认无碰撞后直接消除。

### B 类：确实冗余，但被现有测试/Benchmark 锁死（不改测试项目则本轮暂不动，记录备查）

| 冗余项 | 冗余原因 | 锁死它的测试 / 评测位置 |
| --- | --- | --- |
| `AssistantFailure` vs `KernelFailure` | 两个 3 行 record struct 字段**一字不差**，靠 `ProjectFailure` 逐字段互转 | `TurnKernelTests`、`AssistantControlPlaneTests`、`NearEndStateOwnershipTests`、`VoiceAssistantLifecycleTests` 等 7 个测试文件 |
| `ClearPlaybackQueueEffect` vs `StopPlaybackEffect` | `PlaybackEffectHandler` 中两者调用同一个 `_interruption.StopOwnedPlayback(turnId)`，第二个恒被幂等吞掉 | `TurnKernelTests`、`AssistantEffectRunnerTests` |
| `ModuleWiring` + `AssistantEffectBinding` + `AssistantEffectHandlerFamily` | 永远只返回写死的 10 项静态表，运行期无人消费 | `CompositionContractTests`、`ConversationBoundaryContractTests` |
| `CapabilityEdge` + `CapabilityEdgeKind` | 写死静态边列表，无真实图遍历 | `ArchitectureOwnershipContractTests` 断言 `Snapshot.CapabilityEdges` 字符串 |
| `BenchmarkDuplexAudioIngress`（579 行） | 注释明言 `Benchmark-only`，却留在生产库 `VoiceBox.Assistant` | `BenchmarkHooksTests`（Tests）及 `AecChallenge.Benchmark` 3 处引用 |
| `InputGateEffectHandler` / `PlaybackEffectHandler` / `RuntimeOperationEffectHandler` | 19~30 行极薄单方法壳 | `ArchitectureOwnershipContractTests.RuntimeEffectRunner_BindsSevenDistinctCapabilityFamilyHandlers` 反射要求 6 个互异 Handler 实例 |
| `NearEndModule` / `NearEndPorts` / `NearEndTimelineAdapter` | 仅为遮蔽 `NearEndDataPlane` 与测试构造存在 | `RenderAwareDataPlaneContractTests`、`NearEndTestHarness`、`VoiceAssistantLifecycleTests` |
| `VoiceAssistantSpeakerOptions.ServiceName` / `VoiceAssistantWakeupOptions.ServiceName` | 源码 0 处读取的历史死字段 | 属于公开配置面，按规则 2 开发期暂不处理 |

---

## 二、可精简的（Simplifiable）

在严守 **“一个类一个文件”**、**“公开配置面暂不处理”**、**“测试项目暂不处理”** 的前提下，本轮真正能做“精”的方向：

### 1. 保留但优化的公开能力（按规则 4、5 明确）
- **`VoiceAssistant.EnqueueSpeechAsync` / `StopCurrentSpeechPlayback`（及 `Api/Playback/`）**：
  - **保留**作为宿主主动插播公开 API。
  - 可精简内部链路：砍掉零测试引用的 `ISpeechPlaybackControlPort` 中转接口，`AssistantRuntime` 直接持有 `PlaybackModule`（或 `SpeechPlaybackCoordinator`）转发，减少一层无意义接口文件。
- **`Hosting/Diagnostics/VoiceAssistantDiagnostics` 与 `BuildWithCompositionInfo()`**：
  - **保留**作为轻量只读诊断视图（以及 `Hosting/Models/` 三个快照类）。
  - 内部可清理不必要的代码冗余，同时保持 `RuntimeLifecycle`、`Turn`、`Modules`、`ProfileId`、`CapabilityGraphHash` 既有契约以兼容 `HostingDiagnosticsContractTests`。

### 2. 配置克隆与 Builder 内部精简（不动公开属性）
- 用显式手写 `Clone()` 替代 `AssistantOptionsCloneSerializer`（JSON 序列化/反序列化），并消除 `VoiceAssistantBuilder.AddBargeIn`（L157、L160）里**连续两次克隆**同一个 `VoiceAssistantBargeInOptions` 的低效写法。
- 修正 `VoiceAssistantBuilder.AddSpeakerVerification`（L120-124）过时误导的 XML 注释（实际已由 `Speaker.Confirmation.Enable` 统一开关，不再绑定 KWS）。

### 3. `AssistantRuntime` 与事件转发层精简
- 砍掉 `AssistantRuntimeHostSurface.cs`（114 行）后，`AssistantRuntime` 直接对接 `AssistantEventDispatcher` 与状态投影，消除 `VoiceAssistant → AssistantRuntime → AssistantRuntimeHostSurface → AssistantEventDispatcher` 中冗余的一整层。
- 砍掉 `RuntimeConversationStateMirror.cs`，由 `AssistantRuntimeLifecycle` 直接维护生命周期态与对外态衔接，减少状态源分裂。

### 4. `Composition` 内部样板精简（在保持既有公开/内部测试契约前提下）
- 梳理 `AssistantRuntimeCompositionFactory.cs`（516 行）：移除因 31 个零引用单实现接口与 6 个 `NearEnd*Adapter` 产生的大量冗余中间变量、接口强转和无用过渡绑定，让组合根清晰直观。
- 精简 `AssistantSignalKernelProjection.cs`（0 测试引用）：可将无独立复用价值的 83 行纯 `switch` 投影直接收拢到调用方 `AssistantControlLoopRouter`（或保持精简方法），减少一次跨文件跳转。

### 5. 暂缓精简项（记录留待后续阶段）
- **公开配置面收敛**（`Api/Configuration/` 9 个类、55+ 属性及 284 行 `VoiceAssistantOptionsValidator`）：按规则 2，当前开发期暂不处理，待参数稳定后再收敛。

---

## 三、需要拆解的（Needs Decomposition — 建档留待下阶段啃）

> 按约定：**本轮暂不对核心巨型协调器做定向重构**，完整建档供下阶段专攻：

| 巨型文件 | 当前行数 | 核心问题诊断 | 后续拆解方向 |
| --- | ---: | --- | --- |
| `Modules/BargeIn/Controllers/NearEndDataPlane.cs` | **2,231** | 全库最大巨无霸；音频路由、候选流转、确认、回放、ducking 与副作用编排全部集中于此 | 拆为“采集与缓冲”、“打断候选/验证协同”、“主干移交”三块职责 |
| `Modules/BargeIn/RenderAware/Controllers/RenderAwarePlaybackBargeInDetector.cs` | **1,066** | 混杂重采样、时间线检查、延迟追踪、回声画像、DTD 批处理与证据聚合 | 分离“帧对齐预处理”与“DTD 推理/证据评估” |
| `Modules/Recognition/Controllers/RecognitionModule.cs` | **1,020** | 混杂离线/流式适配、pre-ASR 缓冲泵、会话注册表与音频快照 | **下阶段随收敛 `IStreamASRService` 一并重写瘦身** |
| `Modules/Speaker/Enrollment/SpeakerEnrollmentCoordinator.cs` | **849** | 混杂多阶段状态编排、断点续传、校准激励播放与落盘 | 拆分编排流程与断点恢复/存储管理 |
| `Modules/Speaker/Controllers/SpeechGatedSpeakerVerifier.cs` | **754** | 混杂验证策略编排、缓存查询、超时等待、近期先验与诊断 | 分离同步证据查询与异步等待裁决 |
| `Runtime/Control/Controllers/AssistantControlLoopRouter.cs` | **565** | **18 个构造参数**，充当全模块总调度巨型 `switch` | 压平控制链路后按领域分解 |
| `Modules/TurnBoundary/Controllers/SpeechBoundaryCoordinator.cs` | **546** | 兼顾 VAD 过滤、声纹门控协调与唤醒回放协调 | 随边界模块职责理顺后瘦身 |
| `Modules/Response/Controllers/ResponseModule.cs` | **508** | 混杂会话消费、首可见增量栅栏、TTS 播放与取消收尾 | 剥离栅栏协调与状态信号样板 |
| `Modules/BargeIn/Controllers/BargeInTurnCoordinator.cs` | **492** | **16+ 个构造参数**，与 `NearEndDataPlane` / `BargeInValidationTurnOwner` 交互琐碎 | 与 `NearEndDataPlane` 一并重组 |

---

## 四、碎片化、无意义中间层（Fragmentation & Meaningless Middle Layers）

全库 **107 个 `interface` 中 87 个为内部单实现接口**。经全量交叉检索，按“本轮可安全撤除”与“测试锁死延后”精确分类如下：

### 1. 本轮可安全撤除的 31 个零测试引用内部接口 + 6 个纯转发适配器

| 所属模块 | 零测试引用接口 / 转发壳（可直接撤除，直接面向清晰具体类） | 数量 |
| --- | --- | ---: |
| `Modules/BargeIn` | 接口：`IBargeInCandidateDiagnosticsPort`、`IBargeInDataPlaneResetPort`、`IBargeInDecisionResetPort`、`IBargeInRecognitionOutcomePort`、`IBargeInValidationOwnershipPort`、`IPlaybackTextEchoResetPort`、`ISpeechCandidatePort`<br>纯透传适配器：`NearEndCaptureAdapter`、`NearEndRenderAdapter`、`NearEndEndpointAdapter`、`NearEndConfirmationAdapter`、`NearEndCaptureControlAdapter`、`NearEndResetAdapter` | **13 文件** |
| `Modules/Playback` | `IPlaybackCancellationPort`、`IPlaybackInterruptionPort`、`ISpeechPlaybackControlPort` | **3 文件** |
| `Modules/Recognition` | `IRecognitionBoundaryPort`、`IRecognitionPreparationPort`、`IRecognitionSessionCleanupPort`、`IRecognitionTurnLifecyclePort` | **4 文件** |
| `Modules/Response` | `IBackgroundResponsePlaybackPort`、`IResponsePlaybackSession`、`IResponsePlaybackSessionFactory` | **3 文件** |
| `Modules/Speaker` | `ISpeakerGateBoundaryPort`、`ISpeakerGateCapturePort` | **2 文件** |
| `Modules/TurnBoundary` | `IWakeupReplayAuthorizationPort` | **1 文件** |
| `Modules/Wakeup` | `IWakeupDetectorActivationView` | **1 文件** |
| `Modules/AudioFrontend` | `IRenderReferenceFrameSink` | **1 文件** |
| `Runtime` | `IAssistantStateProjectionSink`、`IPublicationFaultSink`、`IRenderAwareFaultSink`、`IRuntimeCancellationView`、`IWakeupDecisionSink`、`IAssistantControlIngressTerminator`、`IAssistantControlSignalSink`、`ITurnCompletionPort`、`IRuntimeStopPort` + `AssistantRuntimeHostSurface` + `RuntimeConversationStateMirror` + `PlaybackStartedIngressSink` | **12 文件** |

> 仅清除以上零测试引用的纯中间壳，在**严格保持“一个类一个文件”且不改动任何测试文件**的前提下，就能直接净减约 **40 个无意义文件**，显著消除阅读时的空转跳转。

### 2. 被测试引用/反射锁死的中间层（延后记录）
- 其余 ~56 个单实现内部接口（如 `Runtime/Effects/Contracts/*`、`Runtime/Control/Contracts/*`、`Modules/BargeIn/Contracts/INearEnd*`、`Modules/Playback/Contracts/*`、`Modules/Recognition/Contracts/IRecognitionProviderAdapter` 等）均被 `Architecture/*.cs` 或单元测试直接引用或反射校验；在不处理测试项目的前提下，本轮保持不动。

---

## 五、形式主义约束与破坏性减法评估（结合“测试项目不用处理”的真实边界）

### 1. 形式主义架构测试盘点（建档备查，本轮不动测试项目）
`VoiceBox.Assistant.Tests/Architecture/` 中存在两类截然不同的测试：
- **真护栏（始终保留）**：`VoiceAssistantGoldenTraceTests`（8 个黄金轨迹）、`ConversationBoundaryContractTests`、Kernel 纯净度检查、不引用 `WebRtc`/`IAudioServiceManager`、`IServiceProvider` 仅限 Hosting、以及各模块运行时行为测试。
- **形式主义教条测试（后续若允许调整测试时优先松绑）**：
  - `BroadCallbackDependencyClosureTests`：全程序集反射禁止任何未入白名单的 `Delegate`/`Action`/`Func`，是催生大量 7~10 行 `I*Sink` 单方法接口的直接元凶。
  - `ArchitectureOwnershipContractTests`：反射硬查 `AssistantEffectHandlers` 必须有 6 个独立 Handler 对象、硬查 `NearEndDataPlane`/`SpeechGatedSpeakerVerifier`/`WakeupSessionGate` 私有字段类型名。
  - `RenderAwareDataPlaneContractTests`：硬锁 `NearEndPorts` 7 个 Facet 接口，禁止 Runtime 持有 `NearEndDataPlane`。
  - `HostingDiagnosticsContractTests.BuilderUsesModulePresence_NotOptionsEnableFlags`：锁死了 `Builder` 强制覆写 `Wakeup.Enable` / `BargeIn.Enable` 的旧语义（与“显式开关控制”原则冲突）。
  - `ArchitectureBoundaryContractTests.ReadmeAndDemoExposeAllSupportedCompositionProfiles`：在单元测试里对 `README.md` 和 `Program.cs` 做字符串断言。

### 2. 破坏性减法决策状态汇总

| 破坏性减法项 | 当前决策 | 原因 |
| --- | --- | --- |
| 抛弃非流式 ASR，收敛至 `IStreamASRService` | **延后（下阶段）** | 随 `RecognitionModule` 重构一起推进 |
| 公开配置面大幅裁剪（含删除 `ServiceName` 死字段） | **延后（开发稳定后）** | 当前开发期需保留全部调参参数方便实验 |
| 统一 `BargeIn.Enable` 显式开关语义（不再被 `AddBargeIn` 强覆写） | **需注意测试冲突（见下方说明）** | `HostingDiagnosticsContractTests.BuilderUsesModulePresence_NotOptionsEnableFlags` 直接断言当前“按注册有无覆写 Enable”的旧行为；**若不改测试项目，本轮不能改这一行语义** |
| 删除 `EnqueueSpeechAsync` / `StopCurrentSpeechPlayback` | **取消删除，永久保留** | 确认保留作为宿主主动插播公开 API |
| 删除 `VoiceAssistantDiagnostics` / `BuildWithCompositionInfo()` | **取消删除，保留轻量视图** | 确认保留轻量诊断视图 |

---

## 六、过长的转发链路（本轮可压平 vs 延后压平）

| 转发链路 | 当前路径 | 本轮可立即压平的部分（不破测试） | 需配合改测试/重构才能彻底压平的部分 |
| --- | --- | --- | --- |
| **1. 对外事件发布** | `TurnKernel → EffectRunner → PublicEventEffectHandler → OrderedPublicationBoundary → EventDispatcher → HostSurface → AssistantRuntime → VoiceAssistant` | **砍掉 `AssistantRuntimeHostSurface`**，缩短事件订阅与状态读取路径 | 进一步合并 `AssistantRuntime` 与 `VoiceAssistant` 受 `ShellSurface` 反射测试约束 |
| **2. 全双工音频 → 打断** | `Duplex → DuplexFrontend → AudioFrameRouter → RenderReferencePipeline → NearEndRenderAdapter → NearEndDataPlane` | **撤除 6 个 `NearEnd*Adapter` 透传壳**（`NearEndDataPlane` 直接实现对应端口）与 `IRenderReferenceFrameSink` | 彻底合并 `NearEndPorts` 7 切面受 `RenderAwareDataPlaneContractTests` 约束 |
| **3. 宿主插播控制** | `VoiceAssistant → AssistantRuntime → ISpeechPlaybackControlPort → PlaybackModule → SpeechPlaybackCoordinator` | **撤除 `ISpeechPlaybackControlPort`**（以及 `IPlaybackCancellationPort` / `IPlaybackInterruptionPort` 等零引用接口） | — |
| **4. 控制面信号 → 决策 → 副作用** | `Module → I*ControlSignalPort → Gateway → Ingress → Loop → Router → Projection → TurnWriter → Kernel → EffectRunner → EffectHandlers → *EffectHandler → Module` | **撤除零引用的 `IAssistantControlSignalSink`、`IAssistantControlIngressTerminator`、`ITurnCompletionPort`、`PlaybackStartedIngressSink`、`AssistantSignalKernelProjection`** | 撤除 `I*EffectHandler`、合并 `AssistantFailure`/`KernelFailure` 与 `AssistantSignal`/`TurnSignal` 受 `ArchitectureOwnershipContractTests` / `TurnKernelTests` 约束 |

---

## 七、其他不合理的地方（本轮可修 vs 延后记录）

### 本轮可直接修复（零测试破坏）
1. **用 JSON 序列化做内存深拷贝 + 重复克隆**：
   - `VoiceAssistantOptions.Clone()` 与 `VoiceAssistantBuilder.CloneBargeInOptions()` 改用手写显式深拷贝，删除 `AssistantOptionsCloneSerializer.cs`，消除 `AddBargeIn` 中连续两次 JSON 往返。
2. **误导性过时注释**：
   - 修正 `VoiceAssistantBuilder.AddSpeakerVerification` 仍宣称“仅在 `AddWakeup` 开启时生效”的过时文档注释。
3. **`AssistantRuntimeHostSurface` 与 `RuntimeConversationStateMirror` 造成的多重门面与状态拼凑**：
   - 删掉这两个零测试引用的薄壳后，生命周期状态与事件分发路径明显变直、变清晰。

### 延后处理（受限于开发期配置或测试项目不动）
1. **`BenchmarkDuplexAudioIngress`（579 行）留在生产程序集**：迁出到 Benchmark 项目需同步调整 `BenchmarkHooksTests` 与 `AecChallenge.Benchmark` 的引用，留待后续清理测试项目时一起搬迁。
2. **`UseOptions` 必须在 `Add*` 之前调用的限制 & 错误文案不准确**：`CompositionContractTests.BuilderRegistrationInvariants_RejectDuplicateAndLateOptionsRegistrations` 直接断言此限制，若不改测试则本轮保持兼容。
3. **`AddBargeIn` 覆写 `BargeIn.Enable` 与 `Speaker.Confirmation.Enable` 语义不统一**：被 `HostingDiagnosticsContractTests.BuilderUsesModulePresence_NotOptionsEnableFlags` 锁死，留待后续放开测试调整时统一。
4. **`AssistantControlLoopRouter`（18 参）与 `BargeInTurnCoordinator`（16+ 参）构造参数爆炸**：随下阶段巨型协调器拆解一并收口。

---

## 八、更优架构演进设计（打破现有僵硬范式的 5 项架构级优化）

现有架构虽然沉淀了很多优秀工程资产（纯状态决策、单控制线程、分数延迟对齐、声纹预取调度、Owner-Scoped 播放协调），但整体套上了过重的“Elm/Redux 式全套壳子 + 静态 CapabilityGraph + 细粒度微端口”范式，导致代码**看似严谨、实则机械僵硬**。在允许架构变更的前提下，推荐以下 5 项更自然、优雅的设计替代方案：

### 架构优化 1：单一控制 Actor + 统一信号模型（取代 11 跳双信号搬运链）
- **现版问题**：围绕纯函数 `TurnKernel` 硬套了 `AssistantSignal`（190 行）+ `TurnSignal`（292 行）+ `AssistantSignalKernelProjection`（83 行）+ `AssistantFailure`/`KernelFailure` 双份拷贝 + `AssistantControlSignalGateway`（4 接口）+ `AssistantControlLoopHost` + `AssistantControlLoop` + `AssistantControlLoopRouter`（18 参）+ `AssistantControlLoopTurnWriter` + `AssistantEffectRunner` + `AssistantEffectHandlers` + 6 个薄 `*EffectHandler` 壳。
- **更优设计**：
  - **保留精髓**：纯函数 `TurnKernel.Reduce`（确定性、无副作用）、单专用控制线程、音频热路径零分配有界入队、`TimeProvider` 确定性时钟、`OperationCorrelationGate` 与 `AssistantTaskSupervisor`。
  - **架构瘦身**：
    1. **统一单一信号与故障模型**：废除 `AssistantSignal` vs `TurnSignal`、`AssistantFailure` vs `KernelFailure` 的双套平行结构，消除 `AssistantSignalKernelProjection` 翻译层；
    2. **直接 Effect 分派**：由 `AssistantEffectRunner` 直接持有各模块核心协作者执行闭合 `switch`，彻底撤除 `AssistantEffectHandlers`、6 个薄 `*EffectHandler` 和 10 个单实现 `Runtime/Effects/Contracts/*` 接口；同时合并重复的 `ClearPlaybackQueueEffect` 与 `StopPlaybackEffect`；
    3. **收敛控制循环外壳**：合并 `AssistantControlLoopHost`、`ControlPlaneAvailability` 与 `AssistantControlLoop`，消除多层生命周期互持。

### 架构优化 2：单通道有序事件发布器（取代 `SortedDictionary` 序列号重排 + 11 个 Publication 壳）
- **现版问题**：为了保序引入了全局 `ReserveSequence` + 乱序缓冲 `SortedDictionary` + 40ms gap 看门狗自毁机制 + 11 个 3~4 行 `*Publication` 子类 + `PublicationIngress` + `AssistantEventDispatcher` + `AssistantRuntimeHostSurface` + `AssistantRuntime` 四层中转。
- **更优设计**：
  - 事实上，所有状态型事件本来就在**单一控制线程**按因果顺序依次产生，天然全序；唯一跨线程并发的只有高频 `AssistantText` 流式增量，且它仅需在每轮首次出现可见文本时与 `StateChanged(Thinking → Speaking)` 做一次轻量的**首可见增量栅栏**（一个 `TaskCompletionSource` 即可表达）。
  - 改为：**单一有序有界发布队列（单发布专用线程 + 逐订阅者 try/catch 异常隔离） + 首可见增量栅栏 + 直连 `VoiceAssistant` 订阅者**。
  - **收益**：100% 保持 EO-01~EO-19 事件序与“订阅者慢不阻塞音频/响应线程”，同时彻底去掉序列号乱序重排、gap 看门狗、11 个微 `Publication` 类与 `AssistantRuntimeHostSurface`。

### 架构优化 3：直白清晰的组合根（取代 `CapabilityGraph` 静态边 + `ModuleWiring` + 5 处二阶段 `Bind`）
- **现版问题**：只有 6 个必选角色 + 3 个可选模块，却写了 490 行 `AssistantCapabilityGraph`、11 个 `Plans/` 文件、从不被运行期消费的 `ModuleWiring` 静态数组，以及 516 行 `AssistantRuntimeCompositionFactory`（含 5 处 `Bind(...)` 解决人为循环依赖）。
- **更优设计**：
  - 保留 `Borrowed` / `AssistantOwned` 显式所有权铁律、引用去重、拓扑启停与失败逆序回滚、`VoiceAssistantDiagnostics` 轻量诊断视图（`ProfileId` / `Capabilities` / 状态快照）；
  - 废除写死的 `CapabilityEdge` 边集合与空转的 `ModuleWiring`，改用直接、易读的**静态组合校验器（格式 + 能力前提 Fail-Fast 校验）+ 单一装配对象**；
  - 理顺“数据流向下、控制信号向上”的单向依赖，逐步消除 5 处二阶段 `Bind(...)`；
  - `VoiceAssistantOptions.Clone()` 改手写显式深拷贝，彻底移除 `AssistantOptionsCloneSerializer` 与重复 JSON 往返。

### 架构优化 4：按业务模块收敛粗粒度清晰边界（取代 87 个单实现微接口）
- **现版问题**：为了避免“引用具体类”和应付禁止委托的反射测试，在 `BargeIn`、`Playback`、`Recognition`、`Response`、`Runtime` 下造了 87 个内部单实现接口（大量 7~15 行只有 1 个方法的 `I*Sink`/`I*View`/`I*Port`）和 7 个 `NearEnd*Adapter` 纯透传壳。
- **更优设计**：
  - 遵循“**只有存在真实多实现、硬件/外部隔离或清晰架构边界时才定义接口**”的原则（如 `IAssistantAudioFrontend`、`IPlaybackBargeInDetector`、`IRenderDelayEstimator`、`ISpeakerEnrollmentStimulusPlayer`、`ISpeakerEnrollmentPacer`）；
  - 模块内部与同程序集内单一具体协作者之间直接面向具体内部类（或极简聚合接口），撤除“1 方法 1 接口 + 15 行纯转发 Adapter”的噪音层；
  - 严格维持 **一个类一个文件、文件名与类名一致**，让每个现存文件都有不可替代的清晰职责。

### 架构优化 5：单点可插拔观察接口（消除 `BenchmarkProbe` 满天飞渗透）
- **现版问题**：`VoiceAssistantBenchmarkProbe?` 作为可选参数渗透到了 7 个生产核心类，`BuildForBenchmark` 在 `VoiceAssistantBuilder` / `VoiceAssistant` / `AssistantRuntimeFactory` 留下长参数重载。
- **更优设计**：
  - 收敛为单一轻量的内部观察口（仅在控制循环 commit 边界与音频入队边界接入），其余核心类不再感知 Benchmark 存在；后续条件成熟时将 579 行的 `BenchmarkDuplexAudioIngress` 移回 Benchmark 项目。

---

## 九、分档落地路线（清晰平衡“架构变清爽”与“测试项目约束”）

因为现有 `VoiceBox.Assistant.Tests/Architecture/` 中存在大量**用反射锁死旧内部类/私有字段/接口数量的测试**，落地可分为清晰的两档供你拍板：

### 档位一（Tier 1）：完全不改动测试项目，安全精简冗余壳（零测试风险）
- **Batch 1 — 清除 JSON 克隆器与零引用套娃壳**：
  - 手写 `VoiceAssistantOptions.Clone()` / `VoiceAssistantBargeInOptions.Clone()`，删除 `AssistantOptionsCloneSerializer.cs`，消除 `AddBargeIn` 重复克隆，修正过时注释；
  - 删除 `AssistantRuntimeHostSurface.cs`、`RuntimeConversationStateMirror.cs`、`PlaybackStartedIngressSink.cs`、`VoiceAssistantHostInstance.cs`。
- **Batch 2 — 撤除 6 个 `NearEnd*Adapter` 纯转发壳**：
  - 由 `NearEndDataPlane` 直接实现 6 个对应端口接口，删除 6 个纯透传 Adapter 文件，保留 `NearEndPorts` 契约与现有架构测试全绿。
- **Batch 3 — 清理 31 个零测试引用内部单实现接口**：
  - 逐批核对反射边界后移除第四节列出的 31 个零引用内部接口（如 `ISpeechPlaybackControlPort`、`IPlaybackCancellationPort`、`IRecognition*Port`、`IBargeIn*Port`、`Runtime/Contracts/*` 等），同步压平 `AssistantRuntimeCompositionFactory` 冗余绑定。
- **预期效果**：不改一行测试代码，净删 **~40 个无意义文件**，全量 1055+ 测试 100% 绿灯。

### 档位二（Tier 2）：在 Tier 1 基础上落地第八节 5 项更优架构演进（彻底清爽、自然、优雅）
- **前提说明**：**依然不重构业务测试项目**（5992 行的 `VoiceAssistantLifecycleTests` 及所有业务/Golden Trace 测试原封不动作为行为护栏），**仅需同步清理/适配 `Architecture/` 下锁死旧内部反射结构的教条测试**（如要求必须存在 6 个独立 EffectHandler 对象、`CapabilityEdge` 静态边、`ModuleWiring` 静态表、7 个 NearEnd 切面接口等反射断言）。
- **落地步骤**：
  1. 架构优化 1：统一 `TurnSignal`/`KernelFailure`，直连 `AssistantEffectRunner` 撤除薄 EffectHandler 与冗余控制壳；
  2. 架构优化 2：重构 `OrderedPublicationBoundary` 为简洁单通道有序发布器 + 首可见增量栅栏，撤除 11 个微 `Publication` 类与序列号乱序重排；
  3. 架构优化 3：将 `AssistantCapabilityGraph` + 11 个 `Plans/` 收敛为直观的静态校验与装配计划，撤除 `ModuleWiring` / `CapabilityEdge` 与多余二阶段 `Bind`；
  4. 架构优化 4 & 5：进一步清理剩余无多态价值的单实现内壳，收敛 `BenchmarkProbe` 接入点。
- **预期效果**：在严守“一个类一个文件”且保留全部核心能力、公开配置面、主动插播 API、轻量诊断与 100% 业务/Golden Trace 行为等价的前提下，彻底根治过度分层与碎片化，整个 `VoiceBox.Assistant` 结构清澈直白、极具可维护性。

