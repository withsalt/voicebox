# VoiceBox.Assistant 架构重构设计评审（红队）

> **评审对象**：`docs/voicebox-assistant-redesign.md` v2.2
> **评审日期**：2026-12-02
> **评审方式**：逐条对照仓库实际源码、测试与 Benchmark 交叉取证；不采信文档中的行号、调用结论与"零生产调用"断言。
> **评审前提（项目负责人已澄清）**：
> 1. `src/Assistant/Test/VoiceBox.Assistant.Tests` 为**有意删除**，不恢复旧测试套件；
> 2. 项目处于开发期，**不保留任何灰度、双跑、兼容开关**，以代码干净整洁为准；
> 3. 四项 ADR 前提可被推翻。
>
> **评审结论**：**v2.2 不能按当前形态进入实施。** 模块边界与"去转发壳"的判断基本正确；但文档把承载并发、时序、生命周期语义的机制当成可压缩的仪式（过度精简），同时把已接线生产代码和可选功能误判为死码（误删风险）。在补全状态模型、文件级去向和验证门禁之前，Phase 5 不是重构，而是行为重写。

---

## 1. 结论摘要

### 1.1 判断正确的部分

- 保留 8 个业务模块与 `Runtime / Composition / Hosting / Api / Diagnostics / Realtime` 顶层边界，拒绝把所有逻辑塞进一个 `TurnCoordinator`；这是对的。
- 保留 `NearEnd` 的 5 个子状态机（Timeline / Endpoint / Candidate / Capture / Journal），只删除纯转发的 Module/Factory/Coordinator 壳；这是对的。
- 删除 `PlaybackModule`、`WakeupModule`、`VadTurnBoundaryAdapter`、`AcousticProcessingDiagnosticsAdapter`、`AssistantRuntime` 等 1:1 转发层；这是对的。
- `Speaker` 单点打分、消除 Scheduler/Reader 双端打分；这是对的，且确认现网确实重复（`SpeakerInferenceScheduler.cs` 与 `SpeakerEvidenceReader.cs` 均调用 `SpeakerScoringBackend.Score`）。
- 修复 EO-13（Accepted 与 StateChanged 顺序颠倒）；已确认现网确有该 Bug（`Kernel/TurnKernel.cs:451-466`）。

### 1.2 必须拦下的问题

| 级别 | 问题 | 主要后果 |
|---|---|---|
| P0 | 文档的测试基线与验收门禁已失效 | §9.1/§11 引用的测试项目已删除，slnx 仍引用不存在的项目，验收命令无法执行 |
| P0 | `ActiveTurn` / `ControlMessage` 不足以表达现网状态机 | 打断验证、SingleTalk parking、ASR 失败、取消、近端排空等路径会丢失或错误合流 |
| P0 | 播放期 barge-in 的 `Heard` / `Rejected` 被新模型吞掉 | EO-12/14/15 无法兑现；未通过声纹的打断不再有公开事件；事件诊断字段丢失 |
| P0 | "纯同步 Dispatch"没有异步完成/排空状态 | 句末可能先于最后一帧 PCM 完成，重复现网正在避免的竞态 |
| P0 | 音频线程的 lock-free 读模型被一个 `volatile int` 替代 | 音频回调无法安全读取 turn/candidate/validation 状态 |
| P1 | EventPublisher / AssistantLifecycle / AudioCapturePipeline 预算失真 | 为达到 LOC 目标只能删除行为，而不是去套壳 |
| P1 | ADR-02 用 IVT 拆分，不是解耦 | Enrollment 仍依赖在线运行时内部类型，重构即同步破裂 |
| P1 | ADR-03 把生产诊断和可选功能当死码 | 删除 `BuildWithCompositionInfo` 会直接打断 Hosting；Cohort/Prefix 是功能删除，不是清死码 |
| P1 | 量化目标与文件去向自相矛盾 | 每区域目标相加约 175 个文件，与 210–230 合计不一致；大量承载状态的类无去向 |

---

## 2. 文档断言核实

| # | 文档断言 | 仓库事实 | 判定 |
|---|---|---|---|
| 1 | `BuildWithCompositionInfo` / `VoiceAssistantDiagnostics` 仅契约测试调用 | `Hosting/VoiceAssistantServiceCollectionExtensions.cs:58` 生产 DI 构造链调用；`:35-38` 把 `VoiceAssistantDiagnostics` 注册为 DI 服务；`Hosting/Lifecycle/VoiceAssistantHostedLifecycle.cs:14-44` 使用它的 lifecycle/profile/hash | **假** |
| 2 | "BargeInDetector 砍掉 100% 死掉的 Speaking 态分支" | `Modules/BargeIn/Policies/BargeInDetector.cs` 内不存在 Speaking 分支；活的 Thinking 打断候选分支在 `SpeechCandidateOwner.cs:228-236` | **假 / 描述旧代码** |
| 3 | Enrollment 的 `nearEndDetector` 死耦合"~200 行" | 实际约 20 行：`Modules/Speaker/Enrollment/SpeakerEnrollmentCaptureSession.cs:195-212` | **夸大** |
| 4 | `IRenderReferenceSource`、`IDuplexAudioFrameSource`、`ISpeakerCaptureFrameSink`、`IAssistantAudioInput` 都是空标记接口 | 只有 `IRenderReferenceSource` 是空继承；其余三个有事件/方法/格式属性（`Modules/AudioFrontend/Contracts/`） | **假** |
| 5 | Cohort/AS-Norm、PrefixHighConfidence 是"死配置、死持久化" | Cohort 全链路接线：`SpeakerModule.cs:61-64`、`SpeakerScoringBackend.cs:155`；Prefix 亦然：`SpeakerEvidenceReader.cs:745-749`、`SpeakerDecisionPolicy.cs:173`。默认关闭，但实现完整 | **可选功能，非死码** |
| 6 | EO-13 顺序颠倒 | `Kernel/TurnKernel.cs:451-466` 先加 `StateChanged` 后加 `BargeInValidation(Accepted)` | **真** |
| 7 | 重复 Track `recognition.audio-feed-pump` | `AssistantRuntimeLifecycle.cs:154-157` 对 `RecognitionHandler.StartAudioPump` 再 Track 一次，而 `RecognitionHandler.cs:76-77` 已经 Track | **真** |
| 8 | 重复 `ActivateSessionAudio` | `Modules/Recognition/Controllers/RecognitionModule.cs:102` 与 `:376` | **真** |
| 9 | `ResetDoubleTalkForRebuild` 误清 `CleanConfirmationPassed` | `SpeakerEnrollmentCheckpoint.cs:30-35` 确实清错字段 | **真** |
| 10 | `ResponseTurnResources` 重复赋值 | `ResponseTurnResources.cs:44-53` 先 `TrySetResponseCts` 再直接写 `slot.ResponseCts` | **真** |
| 11 | 每帧 2 次 `GetRecentDecision` / 2 次 `IsFreshDelayHint` | `NearEndDataPlane.cs:93,116,141-142` 各一次 + `RenderReferencePipeline.cs:140`；freshness 在 `:94` 与 detector `:162` 各算一次 | **真** |
| 12 | Architecture 契约测试 16 文件 / 5,774 行是行为安全网 | commit `a6150d1` 已随测试项目整体删除；HEAD 中不存在，且 `VoiceBox.Assistant.slnx:42-45` 仍引用四个已删除项目 | **已失效** |

> 附注：文档的"463 文件 / 39,970 物理行 / 55 接口（40 单实现）"与仓库一致，审计基线本身是可靠的。问题集中在**目标预算、文件去向与死代码判定**，不是基线统计。

---

## 3. P0 阻塞项（开工前必须解决）

### P0-1 文档的测试基线与验收门禁已失效

**证据**

- `src/Assistant/Test/VoiceBox.Assistant.Tests` 已被有意删除（commit `a6150d1`，163 文件 / 43,861 行），其中包括 `Architecture/` 16 个契约文件（5,774 行）与 Golden Trace 的 `Schedules/`、`Schemas/` 资产。
- `src/Assistant/VoiceBox.Assistant.slnx:42-45` 仍列出四个已不存在的测试项目；`dotnet build src/Assistant/VoiceBox.Assistant.slnx` 实测报 4 个 `MSB3202`。
- 文档 §9.1 逐份处置这 16 个文件，§11 的 Phase 验收门禁写的是 `dotnet test src/Assistant/VoiceBox.Assistant.slnx`。这两处在 HEAD 上均不成立。

**影响**

- 文档声称"保留全部行为安全网（4 份）"（§9.1）是假的；Golden Trace 与 960 行识别行为测试已不存在。
- Phase 1–5 的"全绿"验收无法执行；任何行为回归只能靠 AecChallenge.Benchmark 的一部分场景兜底。
- 这不是要求恢复旧测试套件，而是要求文档不能继续引用不存在的东西。

**改法**

1. 从 `VoiceBox.Assistant.slnx` 删除四个已删除测试项目的引用，保证解决方案可构建。
2. 删除或重写文档 §9.1；§11 的验收门禁改为当前可执行的命令：`dotnet build`（Assistant / Demo / Benchmark）+ `AecChallenge.Benchmark` 自检。
3. 新建一个精简测试项目（不恢复旧套件），只覆盖四类不变量：EO 事件顺序、启停/回滚、barge-in 验证路径、识别/播放交接；测试项目规模按当前开发期需要控制，不引入旧反射/IL 契约测试。
4. 文档明确声明"旧测试项目已删除，不在本次重构基线内"，避免后续评审继续按 16 文件/5,774 行做承诺。

### P0-2 `ActiveTurn` / `ControlMessage` 不足以表达现网状态机

**证据**

- 现网 `AssistantSignalKind` 有 26 种（`Runtime/Control/Models/AssistantSignalKind.cs`），`TurnSignalKind` 有 17 种（`Kernel/Signals/TurnSignalKind.cs`）；新 `ControlMessageKind` 约 17 种（文档:358-382），转移表只有 10 行（文档:421-432）。
- 5 个 Handler 合计 1,663 行：`BargeInHandler` 533、`TurnBoundaryHandler` 446、`RecognitionHandler` 333、`SingleTalkAuthorizationHandler` 216、`WakeupHandler` 135；`TurnKernel` 582 行。
- 新 `ActiveTurn`（文档:386-414）缺少以下现网状态字段：
  - `ValidationTurnId`（验证回合 id）
  - `CandidateId`（打断候选关联）
  - `PreviousState`（拒绝后恢复状态）
  - pending 验证音频 / `NearEndConfirmationLease`
  - `PhysicalStopIssued` / `PhysicalStopTrigger`（停止恰好一次）
  - `ResponseLifecycle`、`NextTurnOrdinal`
- `BargeInValidationTurnOwner.cs:16-25` 的字段不是日志辅助，而是打断验证的核心；`SingleTalkAuthorizationHandler.cs:88-205` 的 parking 逻辑也没有对应转移行。

**影响**

- 播放期 PendingSpeaker → Authorized/Denied、SingleTalk 暂存识别结果、ASR 启动失败回滚、`OperationCanceled/ResponseFailed/ValidationCancelled/TurnCompleted`、近端捕获句末排空等路径都无法在新模型里正确表达。
- 若实现者按 10 行表落地，这些分支只能被删除或临时塞回模块，形成新的隐式状态。

**改法**

- 保留纯 reducer：`Reduce(ActiveTurn, ControlMessage) -> Decision`，`TurnCoordinator` 只负责单线程执行与分发。
- 补全 `ActiveTurn` 字段到与 `TurnSnapshot` 等价，至少包括 `ValidationTurnId`、`CandidateId`、`PreviousState`、`PhysicalStopIssued/Trigger`、pending 验证音频/lease、`ResponseLifecycle`。
- 产出逐信号的 `old signal → new message → state transition → effects → public events` 全量映射表，覆盖全部 26 种信号；不能用"10 个场景"代替。
- 260 行预算必须在全量映射表完成后重算，而不是先定行数再删逻辑。

### P0-3 播放期 barge-in 的 `Heard` / `Rejected` 被模型吞掉

**证据**

- 现网 `Heard` 在候选确认时发布，早于 speaker 裁决：`TurnKernel.cs:297-329`（`publishHeard`）与 `BargeInHandler.cs:253-355`。
- 现网拒绝路径发布 `Rejected` 并按需恢复状态：`TurnKernel.cs:400-435`。
- 新表第 6 行把 `Heard` 放在 `BargeInAuthorized` 之后（文档:428），且新消息枚举没有 Heard/Rejected。
- `BargeInDecisionJournal` 被列入删除，而 `AssistantRuntimePublicEventEffectHandler.cs:81-115` 正是靠它补齐 `BargeInValidationEventArgs` 的 `AudioFrameCount`、`AudioAcceptedDurationMs` 等公开字段。

**影响**

- KWS 开启时，未通过声纹的打断不再产生任何公开 `BargeInValidation(Rejected)`；`Heard` 被延迟到授权后。
- EO-12（Heard ≺ Accepted/Rejected）、EO-14（Rejected ≺ StateChanged）、EO-15（Heard 不伴随 StateChanged）无法兑现。
- 公开事件的声学诊断字段失去数据源。

**改法**

- 至少拆出 `BargeInHeard`、`BargeInAuthorized`、`BargeInRejected` 三个消息（或一个显式的候选状态消息），并保留验证上下文与诊断日志。
- `BargeInDecisionJournal` 可以改名/下沉，但不能在没有替代数据源的情况下删除。
- 为 EO-12..15 各写一条行为测试，覆盖 KWS 开启/关闭、授权/拒绝、播放完成与验证并发的场景。

### P0-4 "纯同步 Dispatch"与现网的"排空先于句末/状态"冲突

**证据**

- 现网控制循环用 `Complete(DispatchAsync(...))` 阻塞等待 handler（`AssistantControlLoop.cs:282-291`）。
- `SpeechStarted` / `SpeechEnded` 分支先 `await _recognition.DrainAudioAsync()` 再推进状态（`AssistantControlLoopRouter.cs:122-133,142-148`）。
- 识别/回复的异步启动交给 supervisor（`RecognitionEffectHandler.cs:49-61`、`ResponseEffectHandler.cs:49-71`）。
- 近端打断还要等 `DrainActiveNearEndSpeechAsync` 完成后才报告句末（`BargeInHandler.cs:229-251`）。

**影响**

- 文档:353 要求 `Dispatch(in ControlMessage)` 纯同步；但上述"完成前不得推进"的时序没有承载状态。
- 若改为 fire-and-forget，句末可能先于最后一帧 PCM 完成；若保留阻塞等待，则"消除 `.AsTask().GetAwaiter().GetResult()`"的收益不成立。

**改法**

- 显式引入 `PendingOperation` / `PendingSpeechEnd` 状态：协调器只发起操作并记录，模块完成用带序号的 Async 消息回传。
- 为"句末前必须排空"设计 `DrainBarrier` 或 `PendingFinish` 状态，保证最后一帧先于识别完成。
- 不要同时承诺"纯同步"和"不阻塞"；二者只能选一个作为控制线程模型。

### P0-5 音频线程的 lock-free 读模型被一个 `volatile int` 替代

**证据**

- `AssistantRuntime.cs:47-52` 对 `State` 有 `HasPendingListeningProjection` 特判。
- `SpeechBoundaryIngress.cs:61-66,112-115` 用该投影保证起音到控制面处理之间不出现 Idle 空窗。
- 音频/回调线程还要读 turnId、nextOrdinal、candidate/validation 状态：`RenderReferencePipeline.cs:112-126`、`NearEndDataPlane.cs:100`、`SpeechCandidateOwner.cs:228-236`、`ActiveNearEndConversationView.cs`。
- 文档:417 只保留 `volatile int _publishedState`，并规定 `ActiveTurn` 为控制线程独占。

**影响**

- 音频线程无法安全读取 `ActiveTurn`；退回锁会破坏实时路径，读投影又会丢失 candidate/validation 信息。
- `State`、近端触发条件、候选分类行为都会变化。

**改法**

- 定义不可变 `TurnView`（State、TurnId、NextTurnOrdinal、ValidationTurnId、CandidateActive/Authorized、InputGate），由控制线程在 commit 点原子发布；音频线程只读 `TurnView`。
- 保留或明确替代 `HasPendingListeningProjection`；如果选择接受行为变化，必须在文档中写明并补 `State` 轮询测试。

---

## 4. 过度精简：把承载语义的机制当套壳

### O-1 `EventPublisher` 748 行 → 180 行不成立

**证据**

- 现网：`OrderedPublicationBoundary` 363 + `AssistantEventDispatcher` 215 + `AssistantRuntimePublicEventEffectHandler` 137 + `RecognitionPreviewSink` 33 = **748 行**。
- 不能省的四块：
  1. 发布器故障 → 同线程发 `Faulted` → latch 控制面（`OrderedPublicationBoundary.cs:325-348`）；
  2. `StateChanged` 同时更新 `TurnStateProjection`（`AssistantRuntimePublicEventEffectHandler.cs:52-68`）；
  3. `BargeInValidation` 从 journal 补诊断（`:81-115`）；
  4. R7 的 `WaitUntilDeliveredAsync`（`OrderedPublicationBoundary.cs:118-149`）。
- 新 `EventPublisher` 若直接持有 mailbox，而 mailbox 的故障又要收敛到 publisher，会形成构造顺序环；文档未说明。

**改法**

- 预算改为 350–450 行；保留故障 latch、状态投影、EO-20 预览、R7。
- 泛型 `SafeInvoke` 只替换 10 个 `RaiseXxx`；不要连故障路径一起合并掉。
- 补三条测试：订阅者抛异常、发布线程故障、Stop 时 `StateChanged(→Stopped)` 最后发布。

### O-2 `AssistantLifecycle` 1,155 行 → 220 行会把停启竞态删掉

**证据**

- 现网：`AssistantRuntimeLifecycle` 394 + `AssistantRuntimeLifecycleCoordinator` 274 + `AssistantFaultConverger` 91 + `AssistantRuntimeLifecycleStateMachine` 73 + `AssistantRuntimeSubscriptionOwner` 91 + `AssistantTaskSupervisor` 135 + `RuntimeRunScope` 76 ≈ **1,134 行**。
- 真实竞态修复：Stop-during-Start（`AssistantRuntimeLifecycle.cs:133-223`）、Stop 幂等（`:225-283`）、Dispose 顺序（`:244-283`）、启动失败逆序回滚（`:303-345`）。

**改法**

- 保留 3 个职责文件：`AssistantLifecycle`（状态机 + 启停编排）、`TaskSupervisor`、`FaultConverger`；预算按 700–900 行。
- 写出显式启动状态表（Created → Starting → Running → Stopping → Stopped → Disposed + Faulted），并覆盖 stop-during-start、启动失败回滚、Dispose 期间并发 Stop。
- 不保留新旧两套生命周期实现或兼容开关。

### O-3 `AudioCapturePipeline` 合并收益被夸大

**证据**

- 当前四个类按实际文件是 61 + 16 + 177 + 298 = **552 行**（文档写的 54/165/298 是旧值）。
- 合并后仍要调用 detector 的三次锁（`RenderAwarePlaybackBargeInDetector.cs:151,256,266`）、NearEndState 内部锁、Speaker 捕获/质量锁。**合并类不会减少这些锁**；"单帧 1–2 锁"只对 `NearEndState` 成立。
- 合并后的构造依赖至少 20 个：两个现有管道分别已有 13/11 个（`RenderReferencePipeline.cs:43-56`、`CaptureConversationPipeline.cs:38-49`），是新的依赖枢纽。

**改法**

- 保留两个物理入口（duplex / processed），或只合并 `AudioFrameRouter` + `SpeakerCapturePipeline` 这 77 行。
- "双次决策"用小改解决：`NearEndDataPlane.ObserveDuplexAudio` 增加 `in BargeInDecision decision` 参数，直接使用 `RenderReferencePipeline` 已算好的 decision；`delayHint` 一次解析后传入 detector。
- 先量化锁次数与帧耗时，再决定是否合并；不要先定 260 行目标。

### O-4 控制面 3,233 行 → 260 行，且模块目标同时缩水

**证据**

- 控制面实际：5 Handler 1,663 + `TurnKernel` 582 + Router 285 + Loop 292 + Ingress 295 + Writer 116 = **3,233 行**；尚未计 `TurnContextStore` 313、`OperationCorrelationGate` 125、`ControlOperationRegistry` 152、`Publications` 635、`Lifecycle` 1,155、`Pipelines` 552。
- 文档给整个 Runtime 的预算仅 ~2,200 行（§10），同时 `BargeIn` 10,606→5,800、`Speaker` 9,587→4,200。
- 两边同时缩水，但 Handler 里的条件逻辑没有去向：要么删除行为，要么下沉后模块超预算。

**改法**

- 先做"行为去向表"：Handler 每个分支标 `delete / move to module X / stays in coordinator`；按表重算 Runtime 与模块预算。
- 260 行只能在大量删除行为后成立；如果保留现网行为，必须提高预算并说明新增文件。

### O-5 `ActiveTurn` 取代 `TurnContextStore` 忽略了资源生命周期

**证据**

- `TurnContextStore` 在 turn 退休后仍暂存 response CTS，等 response owner 取回（`TurnContextStore.cs:107-155`），并承载 `RecognitionAudio` / `RawText` / `SpeechDuration`（`:157-260`）。
- `ResponseTurnResources.cs:44-69` 与后台响应（`BackgroundResponsePlayback.cs:21-40`）依赖"turn 已结束、operation 仍活着"。

**改法**

- 保留每个 response operation 的资源 scope（由 ResponseCoordinator 所有）；`ActiveTurn` 只持有不可变识别交接快照。
- 明确 turn 结束 / 取消 / 后台响应三种释放路径，避免把 CTS 生命周期塞进控制线程独占对象。

### O-6 Recognition "4 队列合 1"丢掉 bootstrap 优先级

**证据**

- `RecognitionSession` 的 `_bootstrapAudio` 与 `_pendingAudio` 是两段优先级（`RecognitionSession.cs:12-13,232-270,394-412`）。
- 另有 `RecognitionCaptureState._pendingAudio` 与 `RecognitionTurn.FeederPending`。
- bootstrap 必须先喂，否则 provider 启动期积累的 live 帧会插到 pre-roll 前面。

**改法**

- 不要用无优先级 FIFO；用 `Deque` 支持 bootstrap 前插，或保留"admission gate + 一次性 bootstrap 批"。
- 为 `speech-end-vs-asr-start` 场景补一条顺序测试。

---

## 5. 精简不足 / 误删风险

### U-1 ADR-03 混入了"可选功能删除"和"生产诊断删除"

**证据**

- `VoiceAssistantDiagnostics` 确有伪 `"Ready"` 模块健康字典（`VoiceAssistantDiagnostics.cs:29-38`），但 `RuntimeLifecycle` / `Turn` 是真实数据，且被 Hosting 启动日志和 DI 使用（`VoiceAssistantServiceCollectionExtensions.cs:35-38,58`；`VoiceAssistantHostedLifecycle.cs:14-44`）。
- Cohort/AS-Norm 与 PrefixHighConfidence 是**已实现、默认关闭的可选功能**，且 `SpeakerScoringOptions` / `VoiceAssistantSpeakerOptions` 是公开类型。

**改法**

- 外科手术：只删伪 `Modules` 健康字典，保留 `ProfileId` / `CapabilityGraphHash` / `Status`，或替换成 `IVoiceAssistantRuntimeInfo`；`BuildWithCompositionInfo` 的删除必须与 Hosting 改造同阶段完成。
- Cohort/Prefix 删除作为独立功能决策：列出被删公开属性、评分路径与回归证据；开发期可以直接 breaking，但文档必须明确这是功能删除，不是"清死码"。

### U-2 死代码审计不能再以已删除测试为依据

**证据**

- 测试项目是有意删除，但文档仍以"全仓仅单测使用"作为 Cohort/Prefix/`nearEndDetector` 的删除理由（§1.1、§7.2）。
- 另有两条已证实为假/过时：`BargeInDetector` 没有 Speaking 分支；四个"空标记接口"中只有 `IRenderReferenceSource` 是空继承。

**改法**

- 审计结论必须基于当前生产代码的调用图，分为三类：生产零调用、仅公开可选功能、仅测试调用（且注明测试已删除）。
- 不要用"测试不存在"反推"功能死"；`nearEndDetector` 的唯一调用者原本是测试，但它属于内部测试缝，不是生产死码。

### U-3 ADR-02 的独立项目不是解耦，是把 IVT 制度化

**证据**

- 新项目 `SpeakerEnrollment → VoiceBox.Assistant`，并通过 IVT 使用 7–8 个 internal：`SpeakerProfileStore`、`OwnerSpeakerProfile`、`SpeakerPrototypeBank`、`SpeakerEmbeddingMath`、`SpeakerWindowQualityEvaluator`、`SpeakerCaptureDescriptor`、`SpeakerCaptureFrameFactory`。
- 依赖方向仍是 Enrollment → 整个在线运行时；Assistant 内部重构会同步破裂。
- 真正的收益（删掉死 `nearEndDetector`）不需要新项目。

**改法（二选一，均不保留 IVT 反窥）**

1. 简单：留在同程序集，只删死 ctor/分支；
2. 彻底：新建 `VoiceBox.Assistant.Speaker.Core`（Descriptor、ProfileStore、PrototypeBank、Math、Quality），在线与离线都依赖它。

### U-4 量化目标自相矛盾，且没有文件级去向

**证据**

- §10 每区域目标相加：36+42+12+15+13+8+23+26 = **175 个文件**，但合计写"210–230 文件"。
- `Composition+Hosting+Diagnostics+Facade` 基线写 38 文件/2,400 行，实际是 **40 文件/2,872 行**（Composition 1,771 + Hosting 385 + Diagnostics 587 + VoiceAssistant 129）。
- `Runtime` 基线写 103/8,660，实际（含 Kernel）104/8,868。

**改法**

- 产出 463 文件逐行去向表（Keep / Delete / Move / Merge + 目标文件），由表汇总目标。
- 不要用估算 LOC 作为验收指标；验收用行为不变量、benchmark 指标与编译/运行结果。

### U-5 接口 55→16–20 没有清单，单实现≠套壳

**证据**

- 55 个接口中约 40 个单实现（与文档一致），但 `IRecognitionPreviewSink`（EO-20 解耦）、`ITurnStateView`（音频线程只读视图）、`IPlaybackBargeInDetector(Factory)`（benchmark 注入）、`IActiveNearEndConversationView` 都是合理端口。
- 真正该删的是 `IBoundedPlaybackQueue`、`IPlaybackDeviceControl`、`ISpeechPlaybackRequestExecutor` 这类纯转发。

**改法**

- 列出 55 个接口逐项处置与理由；区分"纯转发接口"、"测试/benchmark 端口"、"跨模块只读视图"。

### U-6 目标树遗漏了承载状态的类

**证据**

- `SpeechCandidateOwner`（332 行，Idle 候选 + Thinking 打断候选）、`VadSpeakerGateHost`、`ControlOperationRegistry` / `OperationCorrelationGate` / `TurnContextStore`、`Runtime/Telemetry/AssistantRuntimeEventIds`、`Runtime/Contracts/*`、`ConversationResponseAdapter`（120 行）、`PlaybackInterruptionController`、`BargeInDecisionJournal` 的诊断职责，均无明确去向。
- `Modules/BargeIn` 目标 38–42 文件，但其列出的文件数（RenderAware 19 + NearEnd 12 + 顶层 6 + Models）已接近或超过该数，`SpeechCandidateOwner` 等再加就会超。

**改法**

- 先把这些类逐个标注"保留 / 改名 / 下沉到哪个文件 / 删除"，再确认区域文件数。

---

## 6. 并发与迁移返工坑

### C-1 `_lastQuery` 竞态的修法不成立

- **证据**：`VadSpeakerGateCoordinator.cs:29,83,109-110,145-151,272-274` 的 `_lastQuery/_hasLastQuery` 无锁；真正的跨线程写来自音频回调线程的 `Reset()`：`SpeechBoundaryIngress.cs:160`（`OnSpeechEnded`）。
- **影响**：把 `SpeakerVerificationState` 并入 `VadSpeakerGate` 并不能消除这个写，除非同时把 `_lastQuery` 纳入同一把锁，或停止在音频线程 `Reset()`。
- **改法**：二选一——(a) `SpeechBoundaryIngress` 的 `Reset` 改为控制面消息；(b) `_lastQuery` 迁移到与 `_version` 同一把锁下的不可变快照。保留现网版本化的 `SpeakerVerificationState` 设计。

### C-2 "锁内不调用 Provider"与现网 `_evalGate` 矛盾

- **证据**：`SpeakerNearEndTrigger.cs:156-175` 在 `_speakerEvaluationGate` 内调用 `_effects.EvaluateSpeaker`（`ISpeakerService`）。文档 §8 却把 `_evalGate` 列为 Level 2 状态锁并规定"严禁在锁内调用 Provider"。
- **改法**：在锁序表中明确"provider 串行门"这一类别；`_evalGate` 要么改名为 provider gate，要么改成 `TryReadQuery` + 锁外 Evaluate + 版本化回写。

### C-3 4 级锁序表不完整

- **证据**：仓库现有 347 处 `lock (`、44 个锁对象；文档只列了约 10 个。至少 `NearEndEffectExecutor._playbackGate → SpeechPlaybackCoordinator._gate`（`NearEndEffectExecutor.cs:25,142-158`）、`ControlOperationRegistry._lock`、`OperationCorrelationGate._lock`、`TurnContextStore._lock`、`SpeakerAudioTimelineBuffer._lock`、`SpeakerEvidenceCache` 锁、`WakeupDetectorAdapter._stateLock` 都没有归级。
- **改法**：用脚本生成锁清单，逐项标注层级与持有期间的调用；补锁序压力测试。

### C-4 Critical 邮箱的"每帧音频可用"消息与 16 槽容量

- **证据**：现网 `SpeechAudioAvailable` 用 `Interlocked` 合并（`SpeechBoundaryIngress.cs:203-221`），不是每帧一条。新设计写 `SpeechAudioReady`，若按 VAD 帧投递，16 槽在 10–20ms/帧下只有 160–320ms 缓冲；控制线程被 GC/调试器/长操作抢占就触发 `VBX-CTRL-001` 终态故障。同时保留的 40ms gap 看门狗也可能把"取号后被抢占"误判为缺口。
- **改法**：明确 `SpeechAudioReady` 必须合并（只在 0→1 时投递或在控制端 drain 标志）；规定"取号与入队"不可分割，或让看门狗只在序号缺口确实无法补齐时触发；为这两条写压力测试。

### C-5 后台响应：新表只写 `_current == null`，会改变现网"等待 Idle"语义

- **证据**：`BackgroundResponsePlayback.cs:21-40` 在非 Idle 时等待 `WaitForChangeAsync` 后重试，不丢消息；`ConversationBackgroundBridge.cs:47-56` 现在先发 `AssistantText` 再准入（抢跑 bug）。新表第 9 行只写"仅当 `_current == null` 时创建"。
- **改法**：在协调器里加有界 pending-background FIFO，保留 `WaitForForegroundBoundaryAsync`；后台文本在 `BackgroundResponseRequested` 被接受并完成 R7 后才发布。

### C-6 Phase 顺序不自洽（开发期一次性切换，不留双轨）

- **证据**：
  - Phase 1 删除 `BuildWithCompositionInfo` / `VoiceAssistantDiagnostics`，但 Hosting 的替代改造在 Phase 5（`VoiceAssistantServiceCollectionExtensions.cs:58` 会直接断）。
  - Phase 2 把公开类型移到新程序集（`SpeakerEnrollmentCoordinator` 等），属于 source/binary breaking；文档 §7 只写"加项目引用 + 2 处 using"。
  - Phase 5 一次性替换 `TurnKernel`/Handler/EffectRunner/Composition。
- **改法**：
  - 要么把 Hosting 改造并入 Phase 1，要么把 `BuildWithCompositionInfo` 删除推迟到 Phase 5；每个 Phase 必须独立可构建。
  - Phase 2 明确"命名空间不变、程序集变"的影响，并同步更新 Demo / Benchmark / 任何 `using`。
  - Phase 5 在完成信号映射表与最小场景测试后**一次性切换**；不保留新旧两套协调器、不保留兼容开关或死代码。

### C-7 Benchmark 缝隙清单不完整，且 `BuildForBenchmark` 校验口径会错

- **证据**：
  - 文档 §9.2 只列 3 个缝隙，实际 benchmark 还依赖 `probe.GetControlTrace()`（`EndToEndEvaluator.cs:617`）→ `ControlTraceEntry`；`AttachInterruptionAdmissionView` / `InterruptionAdmissionsSettled`（`SelfChecks.cs:589` 等）→ `IInterruptionAdmissionProgressView`；`AttachCapturePosition`、`GetSnapshot`、`ObserveControlPlaneProgress`。
  - `BuildForBenchmark` 现在先用 options 的 `EffectiveSpeakerPurposes`（通常含 SingleTalk）做几何校验，再用覆盖工厂以 `SingleTalk:false` 的 purposes 装配（`EndToEndEvaluator.cs:218-220` vs `AssistantCapabilityGraph.cs:91-94,262-275`）。
- **改法**：列出全部 probe API；新签名改为 `SpeakerPurposeSet?` 后，用覆盖后的 purposes 作为校验输入；保留控制轨迹的等价观测点，否则 benchmark 的时序断言会失真。

---

## 7. 四项 ADR 复核结论

| ADR | 结论 | 理由 |
|---|---|---|
| **ADR-01 控制面 Actor 化** | **部分推翻 / 修改** | "单一控制线程 + 单一权威 ActiveTurn"可以保留，但**不要淘汰纯 reducer**。`TurnKernel` 的纯函数性是确定性测试与 Golden Trace 回放的基础；问题在 12 个 Owner、四阶段仪式和 Handler 分裂，不在 reducer 本身。建议：`Reduce(ActiveTurn, ControlMessage) -> Decision` 保持纯函数，`TurnCoordinator` 只做单线程执行与消息分发。 |
| **ADR-02 Enrollment 独立项目** | **推翻** | 不解决耦合，反而用 IVT 依赖 Assistant 内部；死耦合删除不需要新项目。要么同程序集，要么抽 `Speaker.Core` 共享小项目。 |
| **ADR-03 三处删除** | **部分推翻** | 伪 `ModuleHealth` 可删；`RuntimeLifecycle/Turn/ProfileId` 有生产用途，必须保留或替换；Cohort/Prefix 是可选功能删除，需单独决策与评分回归，不能以"仅单测使用"为由。 |
| **ADR-04 公共 API 100% 兼容** | **修改** | 与 ADR-02/03 的公开类型迁移、公开属性删除、`VoiceAssistantDiagnostics` DI 注册删除直接冲突。开发期可以直接 breaking，但文档必须列出 breaking 清单并同步更新 Demo/Hosting/Benchmark，不保留 Obsolete/转发 shim。 |

---

## 8. 开工前必须补的交付物

1. **清理解决方案**：从 `VoiceBox.Assistant.slnx` 移除已删除测试项目；保证 `dotnet build` 可执行。
2. **全量信号映射表**：26 个 `AssistantSignalKind` → 新 `ControlMessageKind` → 状态迁移 → effects → 公开事件；缺一不可。
3. **`ActiveTurn` 补全**：`ValidationTurnId`、`CandidateId`、`PreviousState`、`PhysicalStopIssued/Trigger`、pending 验证音频/lease、`ResponseLifecycle`；并为音频线程定义 `TurnView`。
4. **行为去向表**：Handler 1,663 行逐分支标注 delete/move/stay；据此重算 Runtime 与模块 LOC 目标。
5. **锁清单**：347 个 lock 语句 / 44 个锁对象逐项归级；明确 provider gate 例外；补锁序测试。
6. **发布器预算**：350–450 行，保留故障 latch、状态投影、EO-20、R7；补三条故障测试。
7. **完整文件处置表**：463 个文件逐行 Keep/Delete/Move/Merge；修正 §10 的 175 vs 210–230 矛盾。
8. **Benchmark 契约**：列出全部 probe API、控制轨迹点、admission progress；`BuildForBenchmark` 用覆盖后的 purposes 校验。
9. **ADR 重写**：ADR-01 保留纯 reducer；ADR-02 撤项目/改共享 Core；ADR-03 拆分"去伪诊断"与"功能删除"；ADR-04 改为 breaking 清单。
10. **Phase 5 一次性切换门禁**：先完成映射表与最小场景测试，再整体替换；不保留新旧两套实现、开关或兼容 shim。

---

## 附录 A：Phase 1 可直接修的现网 Bug（已核实）

| Bug | 位置 | 说明 |
|---|---|---|
| EO-13 顺序颠倒 | `Kernel/TurnKernel.cs:451-466` | 先 `StateChanged` 后 `BargeInValidation(Accepted)`，与 EO-13 相反 |
| 双次 Track 音频泵 | `AssistantRuntimeLifecycle.cs:154-157` + `RecognitionHandler.cs:76-77` | 同一任务被 Track 两次 |
| 重复 `ActivateSessionAudio` | `RecognitionModule.cs:102,376` | provider 会话启动路径重复激活 |
| `ResetDoubleTalkForRebuild` 清错字段 | `SpeakerEnrollmentCheckpoint.cs:30-35` | 应清 `DoubleTalkConfirmation*`，实际清 `CleanConfirmation*` |
| `ResponseTurnResources` 重复赋值 | `ResponseTurnResources.cs:44-53` | `TrySetResponseCts` 后再次直接写 `slot.ResponseCts` |
| 每帧双次决策/新鲜度计算 | `NearEndDataPlane.cs:93,116,141-142`；`RenderReferencePipeline.cs:94,140` | 传入已算好的 `BargeInDecision` / `RenderDelayHint` 即可消除 |
| 未清 `InterruptedTurnId` | `TurnKernel.cs:466-478` | accepted 分支未清零，可能被后续回合继承；建议补测试确认影响面 |

> 注意：以上 Bug 的修复本身不需要等待架构重构；建议在 Phase 1 前单独小 commit 修复并验证，避免与控制面大改混在一起。

## 附录 B：关键证据索引

- 测试删除：commit `a6150d1`；`src/Assistant/VoiceBox.Assistant.slnx:42-45`。
- 控制面规模：`Kernel/TurnKernel.cs`、`Runtime/Control/Handlers/*.cs`、`Runtime/Control/Controllers/*.cs`。
- 状态字段：`Kernel/Models/TurnSnapshot.cs`、`Runtime/Control/Models/AssistantSignalKind.cs`、`Modules/BargeIn/Controllers/BargeInValidationTurnOwner.cs`。
- 事件与发布：`Runtime/Publications/Dispatching/OrderedPublicationBoundary.cs`、`AssistantRuntimePublicEventEffectHandler.cs`、`RecognitionPreviewSink.cs`。
- 采集管线：`Runtime/Pipelines/RenderReferencePipeline.cs`、`CaptureConversationPipeline.cs`、`SpeakerCapturePipeline.cs`、`Realtime/Routing/AudioFrameRouter.cs`。
- 近端与打断：`Modules/BargeIn/Controllers/NearEndDataPlane.cs`、`SpeakerNearEndTrigger.cs`、`SpeechCandidateOwner.cs`、`BargeInHandler.cs`。
- Speaker：`Modules/Speaker/Controllers/VadSpeakerGateCoordinator.cs`、`State/SpeakerVerificationState.cs`、`Policies/SpeakerScoringBackend.cs`。
- Recognition：`Modules/Recognition/Controllers/RecognitionModule.cs`、`RecognitionSession.cs`、`State/RecognitionCaptureState.cs`。
- Hosting/Diagnostics：`Hosting/VoiceAssistantServiceCollectionExtensions.cs`、`Hosting/Lifecycle/VoiceAssistantHostedLifecycle.cs`、`Hosting/Diagnostics/VoiceAssistantDiagnostics.cs`。
- Benchmark：`src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark/EndToEndEvaluator.cs`、`BargeInCorpusEvaluator.cs`、`SelfChecks.cs`。
