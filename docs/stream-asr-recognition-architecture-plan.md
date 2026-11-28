# VoiceBox.Assistant `IStreamASRService` 收敛与 `RecognitionModule` 重写架构方案（第二版）

> **版本说明（第二版）**：在第一版调研与源码精读基础上，完整吸收独立架构评审报告 [`stream-asr-recognition-architecture-plan-review.md`](file:///e:/Projects/voicebox/docs/stream-asr-recognition-architecture-plan-review.md) 的全部 P0/P1 阻断项与 P2 核心优化，并叠加 4 项二次源码核实加固：
> 1. **根治 2 项 P0 死锁**：每会话 `_streamReadCts` 与 `runToken`（同时兼容 `StartAudioPump` 与 `PrepareAsync` 传入 token）做 `CreateLinkedTokenSource`，彻底消除停机死锁（R-P0-1）；流阅读器故障走独立私有入口且 claim 失败同步 return、绝不 `await` terminal task，辅以 `AsyncLocal<RecognitionSession?>` Debug 防自等断言（R-P0-2）；
> 2. **闭环 6 项 P1 正确性**：引入 `OpenPreview()` / `ClosePreview()` 接受闩锁，且区分普通回合（`RecognitionHandler.HandleSessionStarted` Stage 3）与验证回合（`BargeInHandler.ApplyValidationAccepted` Stage 3），同时封死被拒误发与 `Accepted` 顺序洞（R-P1-1 / R-P1-3 / EO-21）；U1 提升为 `Kernel/Extensions/TurnPreviewPolicy.cs` 纯函数；EO-20 采纳严格版（在 `RecognitionSession._lock` 内完成去重与非阻塞入队，严守 §9.2 Level 4 → Level 5）；`RecognitionOutcome` 增加 `bool AlreadyPublished` 实现单一上报源（覆盖 `RecognitionEffectHandler` 与 `BargeInRecognitionOutcomeCoordinator`，彻底杜绝 `Idle→Idle`）；`CleanupProviderSessionAsync` 全 4 条 `PrepareAsync` 出口统一转 `CancelSessionAsync`；CTS 采用“cancel-only + 最后退出者释放”规则（R-P1-2/4/5/6）；
> 3. **采纳单锁 `RecognitionTurn` 聚合替代拆锁**：放弃会新增锁层级的 `RecognitionCaptureLedger`，将 `_sessionsByTurn` / `_pendingAudioByTurn` / `_captureByTurn` 合并为受 `RecognitionModule._lock` 单锁保护的 `RecognitionTurn` + 无自锁纯状态对象 `RecognitionCaptureState`（与 Phase 2 `NearEndDataPlane` 同构）；保留精简后的 `IRecognitionCaptureOwner` 作为 `RecognitionTurnOwner` 耦合上限；引入 `IRecognitionPreviewSink` 消除 `Modules → Runtime` 具体类反向依赖与多可选 null 参数（R-P2-1/2/3）；
> 4. **补齐清理、基线与文档**：统一基线为 `HEAD = aeab1d9`，删除无引用死代码 `RecognitionSessionStartResult.cs`，同步更新 `README.md` / `README.en.md`、补破坏性变更与独占流契约说明，按修订后的 5 步路线与 12 项附加验收测试推进（R-P2-4）。
>
> **调研基线（`HEAD = aeab1d9`）**：[`AGENTS.md`](file:///e:/Projects/voicebox/AGENTS.md)、[`voicebox-assistant-architecture.md`](file:///e:/Projects/voicebox/docs/voicebox-assistant-architecture.md)、[`voicebox-assistant-cleanup-audit.md`](file:///e:/Projects/voicebox/docs/voicebox-assistant-cleanup-audit.md)，全库 4 个生产 ASR Provider（`Confucius4`、`DoubaoOnline` 含 `SeedAsrConnectionWorker`、`Qwen3`、`FireRedASR2`），以及 `VoiceBox.Assistant`、`VoiceAssistantDemo`、`AecChallenge.Benchmark` 与 16 个架构契约测试。

---

## 一、现状深层诊断（基于 `HEAD = aeab1d9` 实测）

### 1.1 公开接口与组合面滞后于组件层演进

`VoiceBox.Assistant` 在 TTS 侧早已收敛至 `UseTts(IStreamTTSService)`，但 ASR 侧仍停留在旧版非流式 `IASRService` 与 `OfflineRecognitionProviderAdapter`：

- [`VoiceAssistantBuilder.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Composition/Builder/VoiceAssistantBuilder.cs#L33)（L33, L92, L246）：仅接受 `UseAsr(IASRService)`；
- [`VoiceAssistantServiceCollectionExtensions.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Hosting/VoiceAssistantServiceCollectionExtensions.cs#L73)：从 DI 解析 `IASRService`；
- [`AssistantCapabilityGraph.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Composition/Graph/AssistantCapabilityGraph.cs#L45)（L45, L113）：包装为 [`OfflineRecognitionProviderAdapter.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Adapters/OfflineRecognitionProviderAdapter.cs)；
- [`RecognitionAudioRecordingService.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Diagnostics/Recording/RecognitionAudioRecordingService.cs#L15)：仅实现 `IASRService`，在 [`Program.cs`](file:///e:/Projects/voicebox/src/Assistant/Demos/VoiceAssistantDemo/Program.cs#L83) 包装真实 Provider 时直接擦除 `IStreamASRService` 能力；
- [`AssistantRequiredServices.cs`](file:///e:/Projects/voicebox/src/Assistant/Demos/VoiceAssistantDemo/AssistantRequiredServices.cs#L69)：仍调用 `manager.GetOfflineASRServiceInstance()`；[`README.md`](file:///e:/Projects/voicebox/README.md#L126)（L126, L137）与 [`README.en.md`](file:///e:/Projects/voicebox/README.en.md#L125)（L125, L136）示例仍使用 `IASRService`。

**而组件层实际已经完成流式统一**：全库 4 个生产 ASR Provider 均已继承 [`BaseASRService`](file:///e:/Projects/voicebox/src/Components/VoiceBox.Core/Services/ASRService/BaseASRService.cs) + [`AsrSession`](file:///e:/Projects/voicebox/src/Components/VoiceBox.Core/Services/ASRService/AsrSession.cs) 并实现 [`IStreamASRService`](file:///e:/Projects/voicebox/src/Components/VoiceBox.Core/Services/ASRService/IStreamASRService.cs)，DI 扩展也全部默认注册 `IStreamASRService`（`IASRService` 仅作次级别名保留）。

### 1.2 四大真实 `IStreamASRService` Provider 语义矩阵（全部逐行核实）

| Provider | `FeedAudio` 行为 | `GetStreamResultAsync` 语义 | `FinishSessionAsync` 语义 | `CancelSessionAsync` 语义 | 关键特殊约束 |
| --- | --- | --- | --- | --- | --- |
| [`Confucius4ASRService`](file:///e:/Projects/voicebox/src/Components/VoiceBox.ASR.Confucius4/Streaming/Confucius4Session.cs) | 拷贝至 `ArrayPool` 写入无界 channel；超 `MaxBufferedMilliseconds` **同步抛异常** | **严格单消费者**（二次调用抛异常）；周期解码写入累计快照 `DropOldest(32)`；结束或故障完成 channel | 关闭输入，执行最终解码，返回 `_latest`（同时写入流） | 关闭输入并取消 `CancellationToken`，立即中止解码与释放 | **`RetainAfterFinishWaitCancellation = true`**（L89）：取消 `Finish` 等待 token **不释放会话**，必须显式调用 `CancelSessionAsync` |
| [`DoubaoOnlineASRService`](file:///e:/Projects/voicebox/src/Components/VoiceBox.ASR.DoubaoOnline/Session/SeedAsrSession.cs) + [`SeedAsrConnectionWorker`](file:///e:/Projects/voicebox/src/Components/VoiceBox.ASR.DoubaoOnline/Session/SeedAsrConnectionWorker.cs#L233-L280) | 拷贝至 `ArrayPool` 写入 channel；超 `MaxBufferedSamples` 触发 `FailAsync` 并**同步抛异常** | **单消费者**（`SingleReader=true`）；接收循环收到消息先 `PublishResult`，若 `IsLastPackage` 则立即 `TrySetFinalResult` 完成 channel；对端无终包关闭或收 Error 包调 `FailAsync` | 发尾包并等待 `_finalResult`（超时回退 `LatestResult` + Abort），停 worker 后返回终值 | 中止 WebSocket worker、完成结果 channel 并释放连接 | 服务端可在 `Finish` 前主动断连报错或主动下发终包关闭结果流 |
| [`Qwen3ASRService`](file:///e:/Projects/voicebox/src/Components/VoiceBox.ASR.Qwen3/Session/Qwen3AsrSession.cs) | 拷贝至 `ArrayPool` 写入有界 `DropWrite` channel（满时丢帧打日志，不抛异常） | **单消费者**（`SingleReader=true`）；周期滚动重解码写入累计快照 `DropOldest(64)` | 排空音频泵、执行最终解码、`PublishResult(final)`、释放后返回终值 | 取消 `_workStop`、完成 channel、归还缓冲 | 结果 channel 的 `TryComplete()` 发生在 `ReleaseSessionAsync → MarkFinished()`（L218），晚于 `PublishResult` |
| [`FireRed2ASRService`](file:///e:/Projects/voicebox/src/Components/VoiceBox.ASR.FireRedASR2/Session/FireRedSession.cs) | 拷贝至 `ArrayPool` 写入有界 `DropOldest` channel（不抛异常） | **严格单消费者**（二次调用抛异常）；**final-only 模式**——说话期间 0 输出，仅在 `Finish` 时写入 1 条终值并完成 channel | 排空特征泵、执行离线全句推理、`PublishFinalResult` 并返回终值 | 取消 `_workStop`、完成空结果 channel、释放原生 `OfflineStream` | 离线模型通过 final-only 模式纳入 `IStreamASRService`，无需离线兼容分支 |

**6 条协议硬事实**：
1. `GetStreamResultAsync` 是**独占单消费者资源**（每会话最多认领一次，Assistant 接管后调用方不得再并发订阅同一会话）；
2. [`AsrResult`](file:///e:/Projects/voicebox/src/Components/VoiceBox.Core/Services/ASRService/Models/AsrResult.cs) 是**可变累计快照且无 `IsFinal` 字段**，消费端必须立即复制为不可变值对象；
3. `FinishSessionAsync` 是全 Provider 唯一的终结触发与释放栅栏；
4. `CancelSessionAsync` 在全 Provider 上天然幂等（[`AsrSessionManager.cs#L134-L149`](file:///e:/Projects/voicebox/src/Components/VoiceBox.Core/Services/ASRService/AsrSessionManager.cs#L134-L149)），但**其 `CancellationToken` 仅取消调用方等待，底层清理会在后台继续并保留并发槽位直到在途工作退出**；
5. 故障通过 `FinishSessionAsync` 与 `GetStreamResultAsync` 双通道同时传播（[`FireRedStreamAsrServiceTests.cs#L117-L141`](file:///e:/Projects/voicebox/src/Assistant/Test/VoiceBox.Assistant.Tests/ASR/FireRedStreamAsrServiceTests.cs#L117-L141)）；
6. 停机顺序为 `_runScope.Cancel()` → `await _modules.StopAsync()`（含 `await _tasks.WaitForCompletionAsync()`）→ `CleanupAbandonedSessionAsync`（[`AssistantRuntimeLifecycle.cs#L356-L369`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Runtime/Lifecycle/Controllers/AssistantRuntimeLifecycle.cs#L356-L369)），任何以 `awaitOnStop: true` 登记的任务**必须**监听 `runToken` 才能在停机时退出。

### 1.3 现行 `RecognitionModule`（1,020 行）的 6 类核心缺陷

1. **D1 — 全弃用/取消/失败路径仍触发 `FinishSessionAsync` 无效推理**：[`RecognitionModule.cs#L79,85,104,110,116`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Controllers/RecognitionModule.cs#L79-L116)、[`#L825`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Controllers/RecognitionModule.cs#L825)、[`#L875-L893`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Controllers/RecognitionModule.cs#L875-L893) 全部经 `CleanupProviderSessionAsync → FinishCoreAsync` 触发完整解码，阻塞单并发 `_inference` 信号量；
2. **D2 — 完全未消费 `GetStreamResultAsync`**：既无实时流式中间字幕，又无法在中途断网/推理崩溃时提前暴露故障；
3. **D3 — 三张同键 turn 字典并存与逻辑堆砌**：`_sessionsByTurn`、`_pendingAudioByTurn`、`_captureByTurn`（L27-32）均以 `turnId` 为键受同一 `_lock` 保护，却分裂在三张字典中，需在 `RetireSession` 四路同步删除；捕获期状态逻辑（375 行）散落在模块主文件中；
4. **D4 — 重复入口、忙等自旋与死代码**：`CleanupAsync(long, string)` 与 `CleanupAbandonedAsrSessionAsync(string)`（L726-748）逐字重复；`DrainSessionAudioFullyAsync`（L956-966）用 `while (true) await Task.Yield()` 忙等自旋；[`RecognitionSessionStartResult.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Models/RecognitionSessionStartResult.cs) 全库 0 引用；
5. **D5 — 诊断装饰器切断流式能力**：[`RecognitionAudioRecordingService.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Diagnostics/Recording/RecognitionAudioRecordingService.cs) 仅实现 `IASRService`。

---

## 二、总体目标架构与反过度设计边界

### 2.1 核心架构原则

1. **Assistant 全栈单一流式路径（无兼容双轨）**：`VoiceBox.Assistant`（Builder / Hosting / Composition / Diagnostics / Recognition / Demo / Benchmark / Tests / README）100% 收敛至 `IStreamASRService`，删除 `OfflineRecognitionProviderAdapter` 与 `RecognitionSessionStartResult`，不保留 `UseAsr(IASRService)` 重载。**不动 `VoiceBox.Core` 的 `IStreamASRService : IASRService` 与 `BaseASRService` 基础继承**。
2. **单锁聚合 + 无锁状态对象（不新增锁层级）**：吸取 Phase 2 `NearEndDataPlane` 的经验与评审 R-P2-1，将三张 turn 字典合并为受既有 `RecognitionModule._lock` 唯一保护的 **`RecognitionTurn`** 聚合（内含无自锁纯状态对象 **`RecognitionCaptureState`**），**不新增 `RecognitionCaptureLedger._lock`**。锁层级维持简洁的两层（`Module._lock → Session._lock`）+ 严格版 EO-20 的既定叶锁下探（`Session._lock → OrderedPublicationBoundary._queueLock`，遵循架构文档 §9.2 Level 4 → Level 5）。
3. **保持清晰依赖方向与耦合上限**：
   - 保留精简后的 **`IRecognitionCaptureOwner`** 作为 `RecognitionTurnOwner` 访问 `RecognitionModule` 捕获能力的明确上限（避免把 `PrepareAsync`/`FinishAsync`/`CancelSessionAsync` 暴露给路由桥接层）；
   - 将预览门控规则提升为 **`Kernel/Extensions/TurnPreviewPolicy.cs`** 纯函数（与 `TurnKernel` 同源，杜绝规则漂移）；
   - 定义窄接口 **`IRecognitionPreviewSink`**（`Modules/Recognition/Contracts/`），由 Runtime 侧 **`RecognitionPreviewSink`** 组合 `ITurnStateView` + `TurnPreviewPolicy` + `OrderedPublicationBoundary` 实现，既把 2 个可选参数收口为 1 个，又避免 `Modules/Recognition` 直接反向引用 `OrderedPublicationBoundary` 具体类；
   - 不拆出独立 `RecognitionAudioPump` 或 `RecognitionSessionRegistry`，不以行数作僵化验收指标。
4. **严格遵守项目红线**：[`AGENTS.md`](file:///e:/Projects/voicebox/AGENTS.md)（单类单文件、≤160 字符单行、无不必要 `Func`/`Action`）、[`BroadCallbackDependencyClosureTests.cs`](file:///e:/Projects/voicebox/src/Assistant/Test/VoiceBox.Assistant.Tests/Architecture/BroadCallbackDependencyClosureTests.cs)（0 新增白名单）、G1 命名空间提交边界（`Modules.Recognition` 零引用 `TurnCommitter`/`TurnKernel`）、防腐蚀红线（仅 `StreamRecognitionProviderAdapter` 接触 `VoiceBox.Core.Services.ASRService.*`）。

### 2.2 目标架构全景图

```mermaid
flowchart TB
    subgraph Composition["Composition & Hosting & Diagnostics"]
        BUILDER["VoiceAssistantBuilder.UseAsr(IStreamASRService)"]
        DI["VoiceAssistantServiceCollectionExtensions\nGetRequiredService IStreamASRService"]
        REC_SVC["RecognitionAudioRecordingService : IStreamASRService\n(透明转发 GetStreamResultAsync)"]
        GRAPH["AssistantCapabilityGraph"]
    end

    subgraph KernelLayer["Kernel (纯策略单一事实源)"]
        POLICY["TurnPreviewPolicy.AllowsSpeakingPreview\n(Kernel/Extensions 纯函数)"]
    end

    subgraph RuntimePreview["Runtime/Publications (非状态型流事件通道)"]
        PSINK["RecognitionPreviewSink : IRecognitionPreviewSink\n(组合 ITurnStateView + TurnPreviewPolicy + Boundary)"]
        PUB["OrderedPublicationBoundary.RaiseUserSpeaking\n(Level 5 叶锁 _queueLock，单线程 FIFO)"]
        DISP["AssistantEventDispatcher -> AssistantRuntime -> VoiceAssistant.UserSpeaking"]
    end

    subgraph Control["Runtime/Control & Effects"]
        RH["RecognitionHandler\n(普通回合 Stage 3 调 ConfirmSessionAccepted)"]
        BH["BargeInHandler\n(验证回合 Accepted Stage 3 调 OpenPreview)"]
        WH["WakeupHandler"]
        REH["RecognitionEffectHandler\n(识别 AlreadyPublished 单一上报源)"]
        BROC["BargeInRecognitionOutcomeCoordinator\n(识别 AlreadyPublished 单一上报源)"]
        SUP["AssistantTaskSupervisor (IRuntimeTaskTracker)"]
    end

    subgraph Recognition["Modules/Recognition (单锁聚合重写)"]
        RTO["RecognitionTurnOwner\n(无状态视图与 Pre-Roll 桥接)"]
        MOD["RecognitionModule\n唯一模块锁 _lock: _turns + _sessionsByProviderId + _terminalOperations\n音频泵 + 流阅读编排 + Finish/Cancel 终结"]
        TURN["RecognitionTurn (无自锁聚合)\nFeederPending + RecognitionCaptureState + Session"]
        SESS["RecognitionSession (叶锁 _lock)\n双段队列 + WaitForFeedIdleAsync + OpenPreview/ClosePreview + 快照去重"]
        ADAPTER["StreamRecognitionProviderAdapter\n(唯一接触 IStreamASRService / AsrResult)"]
    end

    PROVIDER["IStreamASRService\n(Confucius4 / DoubaoOnline / Qwen3 / FireRed2)"]

    BUILDER & DI --> GRAPH
    REC_SVC -.-> BUILDER
    GRAPH --> ADAPTER --> PROVIDER

    RH & BH & WH -->|"IRecognitionSessionControl"| MOD
    REH & BROC -->|"FinishAsync / ReleaseCaptureTurn"| MOD
    SUP -.->|"IRuntimeTaskTracker"| MOD
    RTO -->|"IRecognitionCaptureOwner (耦合上限)"| MOD

    MOD --> TURN
    MOD -->|"Level 1 -> Level 2"| SESS
    SESS -->|"Session._lock 内严格版 EO-20"| PSINK
    PSINK --> POLICY
    PSINK -->|"Level 4 -> Level 5"| PUB --> DISP
    MOD -->|"IRecognitionProviderAdapter"| ADAPTER
```

---

## 三、核心组件与契约设计

### 3.1 外部 API、组合根与诊断装饰器收敛

| 文件 | 变更内容 |
| --- | --- |
| [`VoiceAssistantBuilder.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Composition/Builder/VoiceAssistantBuilder.cs) | `_recognition` 与 `UseAsr(IStreamASRService recognition)` 全面收敛，与 `UseTts(IStreamTTSService)` 对称。 |
| [`VoiceAssistantServiceCollectionExtensions.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Hosting/VoiceAssistantServiceCollectionExtensions.cs) | L73 改为 `.UseAsr(provider.GetRequiredService<IStreamASRService>())`。 |
| [`AssistantCapabilityGraph.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Composition/Graph/AssistantCapabilityGraph.cs) | 构造/字段改为 `IStreamASRService`，L113 实例化 `new StreamRecognitionProviderAdapter(_recognition)`。 |
| [`RecognitionAudioRecordingService.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Diagnostics/Recording/RecognitionAudioRecordingService.cs) | 改为 `public sealed class RecognitionAudioRecordingService : IStreamASRService`，构造接收 `IStreamASRService provider`，透明转发 `GetStreamResultAsync(sessionId, ct)`。 |
| [`AssistantRuntimeCompositionFactory.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Composition/Wiring/AssistantRuntimeCompositionFactory.cs) | 创建 `RecognitionPreviewSink(snapshots, publications)`，注入 `RecognitionModule(installed.Recognition, controlSignals, logger, turnContexts, tasks, previewSink)`。 |

### 3.2 流式防腐蚀适配层与纯预览策略

1. **`Modules/Recognition/Models/RecognitionTranscriptSnapshot.cs`**：
   ```csharp
   internal readonly record struct RecognitionTranscriptSnapshot(string Text, string? CommittedText, string? UncommittedText, string Language);
   ```
2. **`Modules/Recognition/Contracts/IRecognitionProviderAdapter.cs`**：
   - `Task<string> StartSessionAsync(CancellationToken cancellationToken);`
   - `void FeedAudio(string sessionId, ReadOnlySpan<float> audio);`
   - `IAsyncEnumerable<RecognitionTranscriptSnapshot> ReadStreamResultsAsync(string sessionId, CancellationToken cancellationToken);`
   - `Task<RecognitionTranscriptSnapshot?> FinishSessionAsync(string sessionId, CancellationToken cancellationToken);`
   - `Task CancelSessionAsync(string sessionId, CancellationToken cancellationToken);`（**强制一等方法**，废除 `TryCancelSessionAsync` 默认 `false`）。
3. **`Modules/Recognition/Adapters/StreamRecognitionProviderAdapter.cs`**（替代已删 `OfflineRecognitionProviderAdapter.cs`）：
   - 模块内唯一引用 `VoiceBox.Core.Services.ASRService` 的类型；立即将可变 `AsrResult` 复制为不可变 `RecognitionTranscriptSnapshot`（忽略 `null` 项，保留 `CommittedText`/`UncommittedText` 可空语义）。
4. **`Kernel/Extensions/TurnPreviewPolicy.cs`**（R-P1-3 纠偏）：
   ```csharp
   internal static class TurnPreviewPolicy
   {
       public static bool AllowsSpeakingPreview(this TurnSnapshot snapshot, long sessionTurnId)
           => sessionTurnId > 0
               && snapshot.TurnId == sessionTurnId
               && snapshot.ConversationState is AssistantState.Listening or AssistantState.Recognizing
               && snapshot.Authorization is TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.Authorized;
   }
   ```
5. **`Modules/Recognition/Contracts/IRecognitionPreviewSink.cs` + `Runtime/Publications/Dispatching/RecognitionPreviewSink.cs`**（R-P2-3 纠偏）：
   - `IRecognitionPreviewSink` 仅暴露 2 个非阻塞方法：`bool AllowsPublish(long turnId)` 与 `void Publish(UserSpeakingEventArgs args)`；
   - `RecognitionPreviewSink` 在 Runtime 侧实现：`AllowsPublish` 无锁读取 `TurnSnapshotStore.Snapshot`（`Volatile.Read`）并调用 `TurnPreviewPolicy.AllowsSpeakingPreview`；`Publish` 转发至 `OrderedPublicationBoundary.RaiseUserSpeaking(args)`（停机不可用时按 R5 吞掉 `ObjectDisposedException`/`InvalidOperationException`）。

### 3.3 单锁聚合状态模型：`RecognitionTurn` + `RecognitionCaptureState`（替代 `RecognitionCaptureLedger`）

放在 `Modules/Recognition/State/`（单类单文件，均**无自锁**，严格仅在 `RecognitionModule._lock` 内读写）：

- **`RecognitionTurn.cs`**：
  ```csharp
  internal sealed class RecognitionTurn
  {
      public Queue<float[]> FeederPending { get; } = new();
      public RecognitionCaptureState Capture { get; } = new();
      public RecognitionSession? Session { get; set; }
      public bool IsEmpty => Session is null && FeederPending.Count == 0 && Capture.IsIdle;
  }
  ```
- **`RecognitionCaptureState.cs`**：封装全部捕获期纯状态转换（`ObserveAudio`、`ObserveSpeechEnded`、`DrainPendingInto`、`PublishAttachedSession`、`CanEnterRecognizing`、`CommitEnterRecognizing`、`CommitStartFailure`、`Prepare`、`ClearSessionId`、`TryTakeSessionAndClear`），零锁、零外部依赖，可直接独立单测。
- **结构收益**：
  - `RecognitionModule` 从 3 张 turn 字典收口为 1 张 `_turns: Dictionary<long, RecognitionTurn>`；
  - `RetireSession` 只需删除 `_turns.Remove(session.TurnId)` 与 `_sessionsByProviderId`，天然原子；
  - `TryAttachCaptureSession` 退回单模块锁 + 会话锁协议，无三锁接力；
  - 保留精简后的 `IRecognitionCaptureOwner`（移除纯无状态 `CanObserveCaptureStartFailure`，由 `RecognitionTurnOwner` 内联判定）作为 `RecognitionTurnOwner` 的明确能力上限，同步保持 `ArchitectureOwnershipContractTests` 边界清晰。

### 3.4 会话运行时状态机：`RecognitionSession`（叶锁）

纯状态机（零 Provider / Control / Logger 依赖），升级以下 4 项核心能力：

1. **run-token 链接的流取消源与安全释放（R-P0-1 + R-P1-6）**：
   - 构造接收 `CancellationToken runToken`（无 runToken 时用 `CancellationToken.None`），通过 `CancellationTokenSource.CreateLinkedTokenSource(runToken)` 创建 `_streamReadCts`；
   - `BeginCancel()` / `MarkTerminal()` **只调用 `Cancel()`，绝不提前 `Dispose()`**；
   - 通过双标志（`_terminal && (!_streamReaderClaimed || _streamReaderExited)`）确保仅当终结与阅读器退出**两者都完成**后，由最后一方安全 `Dispose()` `_streamReadCts`（即使 join 超时也不会让阅读器触发未处理 ODE；阅读器同时对已取消后的 `ObjectDisposedException` 静默兜底）。
2. **接受闩锁 `OpenPreview()` / `ClosePreview()` 与严格版 EO-20 发布（R-P1-1 + R-P1-2 + R-P1-6）**：
   - `_previewOpen` 初始为 `false`；
   - `OpenPreview()` 仅在未关闭时打开；
   - `ClosePreview()` 在 `BeginTerminalDrain()`、`BeginCancel()`、`MarkStreamFailed()`、`RetireSession()` 四处全部同步调用；
   - `TryPublishPreview(in RecognitionTranscriptSnapshot raw, IRecognitionPreviewSink? previewSink)` 在 `RecognitionSession._lock` 内原子执行：
     1. 更新 `_latestSnapshot = raw`；
     2. 校验 `_previewOpen && !_finishing && !_terminal && previewSink is not null`；
     3. 规范化 `text = AsrTextNormalizer.Sanitize(raw.Text)`，为空直接返回；
     4. 校验 `previewSink.AllowsPublish(TurnId)`（无锁 `Volatile.Read` + `TurnPreviewPolicy`）；
     5. 规范化可选 `committed` / `uncommitted`，与 `_lastPublishedKey` 比对判重；未变化则返回；
     6. 更新 `_lastPublishedKey`，**在锁内直接调用 `previewSink.Publish(args)`**（仅入队 `OrderedPublicationBoundary._queueLock`，零用户回调，与 `BeginTerminalDrain()` 严格互斥，从而无条件保障 EO-20！）。
3. **零忙等 `WaitForFeedIdleAsync(CancellationToken)`**：
   - 在途 `DirectFeed` / `Drain` 结束时在 `_lock` 下完成懒创建的 `_feedIdleWaiter` TCS；无竞争热路径零分配，彻底取代 `while (...) await Task.Yield()`。
4. **单消费者流阅读认领**：`TryClaimStreamReader(out CancellationToken streamToken)` 保证每会话至多启动 1 个 `ReadStreamResultsAsync` 消费者。

### 3.5 协调根重写：`RecognitionModule` 与单一上报源

```csharp
public RecognitionModule(
    IRecognitionProviderAdapter provider,
    IRecognitionSignalPublisher control,
    ILogger logger,
    IRecognitionAudioSnapshot? audioSnapshots = null,
    IRuntimeTaskTracker? taskTracker = null,
    IRecognitionPreviewSink? previewSink = null)
```

1. **runToken 捕获与生命周期（R-P0-1）**：
   - `StartAudioPump(CancellationToken cancellationToken)` 保存 `_pumpRunToken`；`PrepareAsync(..., CancellationToken cancellationToken)` 为新会话创建 linked CTS 时同时链接 `_pumpRunToken` 与 `PrepareAsync` 的 `cancellationToken`（两者相同或单测只传后者时均自动生效），确保停机 `_runScope.Cancel()` 在 `WaitForCompletionAsync()` 前即立刻唤醒并退出全部流阅读器！
2. **接受点与附着点严格分离（R-P1-1 + R-P1-3）**：
   - `IRecognitionSessionControl` 新增 `void OpenPreview(long turnId, string? sessionId = null)`，同时将 `CleanupAbandonedAsrSessionAsync` 统一命名为 `CancelSessionAsync`；
   - **普通回合**：[`RecognitionHandler.HandleSessionStarted`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Runtime/Control/Handlers/RecognitionHandler.cs#L96-L145) 在 Stage 3 Apply（`sessionAccepted && !isValidationTurn && _turnContexts.TryAttachAsrSession(...)` 成功后，Kernel `RecognitionSessionReady` 已提交且 effect 已入队）调用 `_recognition.OpenPreview(signal.TurnId, sessionId)`；
   - **打断验证回合**：`HandleSessionStarted` 时**不打开**预览；推迟到 [`BargeInHandler.ApplyValidationAccepted`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Runtime/Control/Handlers/BargeInHandler.cs) Stage 3 Apply（`InterruptionResolved(Accepted)` 已提交且 `BargeInValidation(Accepted)` 已入队之后）再调用 `_recognition.OpenPreview(turnId)` —— 一次封死被拒误发与 `Accepted` 顺序洞（保障 **EO-21：`BargeInValidation(Accepted) ≺ 该回合首条 UserSpeaking`**）！
3. **`AlreadyPublished` 单一上报源（R-P1-4）**：
   - [`RecognitionOutcome.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Models/RecognitionOutcome.cs) 增加 `bool AlreadyPublished = false`；
   - 凡由 `RecognitionModule` 内部直接完成并已自行发布 `RecognitionFailed`（中途流故障、泵 feed 失败）或由外部主动取消（`CancelSessionAsync`、停机/唤醒清理）产生的终结结果，均设 `AlreadyPublished = true`；
   - [`RecognitionEffectHandler.FinishAsync`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Runtime/Effects/Handlers/RecognitionEffectHandler.cs#L59-L105) 与 [`BargeInRecognitionOutcomeCoordinator.RunRecognitionOutcomeAsync`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/BargeIn/Controllers/BargeInRecognitionOutcomeCoordinator.cs#L34-L103) 见到 `outcome.AlreadyPublished` 时立即静默返回，**不提交任何重复 `RecognitionFailed` 或 `OperationCancelled`**（彻底杜绝 `Idle→Idle` 状态事件）。
4. **阅读器故障独立入口与防自等（R-P0-2）**：
   - `RunStreamReaderAsync` 在 `AsyncLocal<RecognitionSession?> CurrentStreamReaderSession` 作用域内运行；
   - 收到非本方取消异常时：
     1. 调用 `session.MarkStreamFailed(ex)`（同步关预览、关音频准入）；
     2. 仅调用专用原子抢占 `TryClaimTerminalOperationForStreamFault(session, sessionId, out owner)`；
     3. **若抢占失败**（`FinishAsync` 或 `CancelSessionAsync` 已认领）：记录 Debug 日志后**直接同步 return，绝不 `await` 既有 terminal task**；
     4. **若抢占成功**：全链路以 `calledFromStreamReader: true` 执行 `CancelCoreAsync`（仅 `Cancel` 不自等待 join），生成 `RecognitionOutcome(Failed, AlreadyPublished: true)`，退场会话并调用 `_control.PublishRecognitionFailedAsync(...)`。
   - `StopAndJoinStreamReaderAsync(session, calledFromStreamReader)` 内置 Debug 断言：`Debug.Assert(calledFromStreamReader || !ReferenceEquals(CurrentStreamReaderSession.Value, session))`。
5. **`PrepareAsync` 全 4 条失败/拒绝/取消路径统一改 Cancel（R-P1-5）**：
   - 删除原走 `Finish` 的 `CleanupProviderSessionAsync` 和重复的 `CleanupAsync(long, string)`；
   - `PrepareAsync` 的 attach 失败（`:79`）、取消（`:85`, `:110`）、`PublishRecognitionStartedAsync` 被拒（`:104`）、异常（`:116`）全部统一调用 `TeardownProviderSessionAsync(session, providerSessionId)` → 走 `CancelSessionAsync` 路径（`FinishCount == 0`），并尊重 `CancelSessionAsync` 的有界超时等待语义。

---

## 四、并发模型、锁层级与关键竞态证明

### 4.1 严格无环锁层级（同步更新架构文档 §9.2）

```text
[控制/生命周期侧 — 既有]
  AssistantRuntime._lifecycleLock
    └── TurnContextStore._lock

[识别模块内部 — 零新增锁层级，严格遵从 §9.2 Level 4 -> Level 5]
  Level 4a（模块唯一状态锁）: RecognitionModule._lock
    ├── 保护: _turns (Dictionary<long, RecognitionTurn>，内含 FeederPending + RecognitionCaptureState + Session)
    │         _sessionsByProviderId / _terminalOperations / _completedTerminalOperations
    └──► Level 4b（会话叶锁）: RecognitionSession._lock
           ├── 保护: _bootstrapAudio / _pendingAudio / _capturedAudio / _providerSessionId
           │         _previewOpen / _streamReadCts / _latestSnapshot / _lastPublishedKey / _feedIdleWaiter
           └──► Level 5（发布边界叶锁）: OrderedPublicationBoundary._queueLock
                  仅在 TryPublishPreview 内做非阻塞入队（零用户回调、零反向锁）

[跨模块顺序门]
  NearEndDataPlane._feedGate ──► RecognitionModule._lock ──► RecognitionSession._lock（方向不变）
```

**锁安全与零死锁铁律**：
1. `RecognitionTurn` 与 `RecognitionCaptureState` 无自锁，所有状态一致性由唯一的 `RecognitionModule._lock` 保障；
2. `RecognitionSession._lock` 仅可向内读取无锁的 `TurnSnapshotStore.Snapshot`（`Volatile.Read`）和调用 `OrderedPublicationBoundary.RaiseUserSpeaking`（仅取 Level 5 `_queueLock`，非阻塞且永不反向调用任何模块）；
3. `_provider.*`、`_control.*`、`_audioSnapshots.Store` 与 `_logger` 严禁在持有任何锁时调用（Debug 构建加 `Debug.Assert(!Monitor.IsEntered(_lock))`）。

### 4.2 关键时序图（修订版）

```mermaid
sequenceDiagram
    participant Ctrl as RecognitionHandler / BargeInHandler / Effect
    participant Mod as RecognitionModule
    participant Sess as RecognitionSession
    participant Reader as StreamReaderTask (runToken linked)
    participant Pub as OrderedPublicationBoundary
    participant Prov as IStreamASRService

    Ctrl->>Mod: PrepareAsync(turnId, opId, runToken)
    Mod->>Prov: StartSessionAsync()
    Prov-->>Mod: sessionId
    Mod->>Ctrl: PublishRecognitionStartedAsync()
    Note over Ctrl,Mod: HandleSessionStarted 先 TryAttach (单模块锁+会话锁)，启动阅读器但 _previewOpen=false
    Mod--)Reader: Track(RunStreamReaderAsync, linked with runToken)
    Reader->>Prov: GetStreamResultAsync(sessionId, linkedStreamCt)
    alt Kernel 接受 (普通回合 Stage 3 / 验证回合 Accepted Stage 3)
        Ctrl->>Mod: OpenPreview(turnId)
        Mod->>Sess: OpenPreview() (_previewOpen = true)
    else Kernel 拒绝
        Note over Mod,Sess: _previewOpen 保持 false -> 0 UserSpeaking; Teardown 走 CancelSessionAsync
    end

    par 说话期间并发
        Mod->>Prov: DirectFeed / Pump FeedAudio(...)
        Prov-->>Reader: AsrResult cumulative snapshots
        Reader->>Sess: TryPublishPreview (Session._lock 内校验闩锁+TurnPreviewPolicy+去重+入队)
        Sess->>Pub: RaiseUserSpeaking (Level 4 -> Level 5，零用户回调)
    end

    alt 正常语音结束 (FinishAsync)
        Ctrl->>Mod: FinishAsync(turnId, sessionId)
        Mod->>Mod: 原子认领 _terminalOperations[key]
        Mod->>Sess: BeginTerminalDrain() (Session._lock 内置 _finishing=true & _previewOpen=false)
        Note over Sess,Pub: 互斥保证此时之后绝无新 UserSpeaking 入队 -> 无条件 EO-20
        Mod->>Sess: WaitForFeedIdleAsync() + Drain
        Mod->>Prov: FinishSessionAsync(sessionId, ct)
        Prov-->>Mod: final AsrResult
        Mod->>Reader: StopAndJoinStreamReaderAsync(fromReader=false, bounded)
        Mod->>Mod: RetireSession (单 _lock 删 _turns[turnId] + ClosePreview)
        Mod-->>Ctrl: RecognitionOutcome(Completed/Empty, AlreadyPublished=false)
    else 中途流故障 (Doubao 断网 / ONNX 崩溃)
        Prov--xReader: Exception
        Reader->>Sess: MarkStreamFailed(ex) (关预览+关准入)
        Reader->>Mod: TryClaimTerminalOperationForStreamFault
        alt 抢占成功 (Finish 尚未认领)
            Mod->>Sess: BeginCancel() + WaitForFeedIdleAsync()
            Mod->>Prov: CancelSessionAsync(sessionId, cleanupCt)
            Mod->>Mod: RetireSession + 完成 outcome(Failed, AlreadyPublished=true)
            Mod->>Ctrl: PublishRecognitionFailedAsync (唯一上报源)
        else 抢占失败 (Finish 已认领)
            Note over Reader: 同步 return，绝不 await existing terminal task
        end
    else 说话中 StopAsync
        Note over Ctrl,Reader: _runScope.Cancel() 先触发 linkedStreamCt -> Reader 静默退出 -> WaitForCompletionAsync 通过 -> L369 CancelSessionAsync
    end
```

### 4.3 十类边界与竞态证明表

| # | 竞态/边界场景 | 精确处理策略 | 保证不变量 |
| --- | --- | --- | --- |
| 1 | **说话中 `StopAsync`（R-P0-1）** | `_streamReadCts` 与 `runToken` 链接；`runToken` 触发取消时阅读器静默退出（不报 `RecognitionFailed`） | `WaitForCompletionAsync` 在 L365 不挂死，随后 L369 `CancelSessionAsync` 快速收口 |
| 2 | **阅读器与 `Finish` 双通道故障（R-P0-2）** | 阅读器走专用 `OnStreamFaultedAsync`，claim 失败直接同步退出、永不 `await` terminal task；`AsyncLocal` Debug 断言防回归 | 绝不自等待死锁 |
| 3 | **attach 早于 Kernel 接受（R-P1-1）** | 阅读器启动时 `_previewOpen = false`，仅在 Stage 3 Apply 才打开 | 被拒 `RecognitionStarted` 严格 0 次 `UserSpeaking` |
| 4 | **`Accepted` 快照先于事件（R-P1-3）** | 验证回合推迟到 `BargeInHandler.ApplyValidationAccepted`（`PublishBargeInValidationEffect` 入队后）才 `OpenPreview` | 严格保障 **EO-21：`BargeInValidation(Accepted) ≺ 首条 UserSpeaking`** |
| 5 | **join 超时与迟到快照（R-P1-2）** | `TryPublishPreview` 在 `Session._lock` 内完成去重与非阻塞入队，与 `BeginTerminalDrain()` 严格互斥 | **无条件保障 EO-20：`UserSpeaking ≺ UserSpoke`**；不合规 Provider 仅记警告不泄漏死锁 |
| 6 | **流故障后迟到 `SpeechEnded`（R-P1-4）** | 阅读器路径产出 `Failed + AlreadyPublished=true`；`RecognitionEffectHandler` 与 `BargeInRecognitionOutcomeCoordinator` 见标记直接返回 | 仅 1 次 `RecognitionFailed`、0 次 `Idle→Idle`、`StateChanged(→Idle)` 恰 1 次 |
| 7 | **`PrepareAsync` 4 条异常/拒绝路径（R-P1-5）** | 全部走 `TeardownProviderSessionAsync → CancelSessionAsync` | `CancelCount == 1 && FinishCount == 0` |
| 8 | **CTS 过早 Dispose 引发 ODE（R-P1-6）** | `BeginCancel`/`MarkTerminal` 仅 `Cancel()`，由“终结 + 阅读器退出”最后一方 `Dispose()`；阅读器对已取消后 ODE 静默 | 零未处理 `ObjectDisposedException` |
| 9 | **Confucius4 取消 Finish 等待** | `FinishCoreAsync` 捕 OCE 无条件执行 `CancelSessionAsync(sessionId, cleanupCt)` | 正确回收 `RetainAfterFinishWaitCancellation = true` 槽位 |
| 10 | **四段音频顺序与热路径预算** | `RecognitionTurn` 显式分段（`BootstrapPreRoll → CapturePending → FeederPending → LiveAudio`），单锁保护；`WaitForFeedIdleAsync` 按需分配 | 160/256/320 分配与 p99/max 预算零退化 |

---

## 五、公开契约、破坏性变更与前序尾巴收口

### 5.1 公开事件 `VoiceAssistant.UserSpeaking`（默认公开，无需配置）

- **`Api/Events/UserSpeakingEventArgs.cs`**：保留 `Text`（与 `UserSpokeEventArgs.Text` / `AsrResult.Text` 一致）、`CommittedText`、`UncommittedText`、`Language`，并在 XML 注释明确写清：**`Text` 是实时累计快照（非增量 delta），后续事件可能修订前文，不触发状态转移；最终确认整句结果以 `UserSpoke` 为准**。
- **独占流契约（公开文档明示）**：`VoiceAssistant` 接管 `IStreamASRService` 后，对每个由助手创建的会话**独占消费 `GetStreamResultAsync`**（`Confucius4`、`FireRed2` 等严格单消费者实现禁止宿主并发二次订阅同一 `sessionId`）。
- **新增顺序不变量**：
  - **EO-20**：同一回合内所有 `UserSpeaking` 严格先于 `UserSpoke`（`UserSpeaking ≺ UserSpoke`），流内 FIFO；`FireRed2` final-only 模式下说话期间 0 次 `UserSpeaking`，句末不重复发射；
  - **EO-21**：已接受打断回合的首条 `UserSpeaking` 严格晚于 `BargeInValidation(Accepted)`（`BargeInValidation(Accepted) ≺ UserSpeaking`）。

### 5.2 破坏性变更与迁移说明

| 变更项 | 旧 API / 行为 | 新 API / 行为 | 迁移指引 |
| --- | --- | --- | --- |
| `VoiceAssistantBuilder.UseAsr` | `UseAsr(IASRService)` | `UseAsr(IStreamASRService)` | 全部 4 个官方 ASR Provider 均已实现 `IStreamASRService`，直接传入即可 |
| DI 解析 (`AddVoiceBoxAssistant`) | 解析 `IASRService` | 解析 `IStreamASRService` | 使用官方 `Add*ASRService()` 扩展注册已默认提供 `IStreamASRService` |
| `RecognitionAudioRecordingService` | 实现 `IASRService`，构造收 `IASRService` | 实现 `IStreamASRService`，构造收 `IStreamASRService` | 传入 `IStreamASRService` 即可，录音文件格式与行为不变 |
| 弃用/停机/取消会话清理 | 内部触发 `FinishSessionAsync` | 内部触发 `CancelSessionAsync` | 自定义测试 Fake 需实现 `IStreamASRService` 并将停机/取消断言改为校验 `CancelSessionAsync` |

### 5.3 前序 Phase 1–4 轻量尾巴与死代码清理（同步纳入）

1. 删除无引用死代码 [`RecognitionSessionStartResult.cs`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Modules/Recognition/Models/RecognitionSessionStartResult.cs)；
2. 移除 [`BargeInHandler.cs#L35`](file:///e:/Projects/voicebox/src/Assistant/VoiceBox.Assistant/Runtime/Control/Handlers/BargeInHandler.cs#L35) 冗余的 `: IActiveNearEndConversationView`（保留内部仍在使用的 `CurrentTurnId`）；
3. 清理 [`voicebox-assistant-architecture.md`](file:///e:/Projects/voicebox/docs/voicebox-assistant-architecture.md) 中 `ModuleWiring` / `AssistantFailure.cs` 旧提及并同步 §7/§8/§9.2/§10.2–10.3/§11；勾选 [`speaker-verifier-evaluate-core-refactoring.md`](file:///e:/Projects/voicebox/docs/speaker-verifier-evaluate-core-refactoring.md#L321-L331) §11；同步 [`README.md`](file:///e:/Projects/voicebox/README.md#L126) 与 [`README.en.md`](file:///e:/Projects/voicebox/README.en.md#L125)。

---

## 六、修订后的 5 步实施路线与强制验收门禁（R1–R6）

| Step | 实施内容 | 阶段验收重点 |
| --- | --- | --- |
| **Step 1 — 契约收敛 + Cancel 一等化** | 新增 `RecognitionTranscriptSnapshot`、`StreamRecognitionProviderAdapter`；升级 `IRecognitionProviderAdapter`；删除 `OfflineRecognitionProviderAdapter` 与 `RecognitionSessionStartResult`；`CleanupProviderSessionAsync` 全 4 路径转 `TeardownProviderSessionAsync`（走 Cancel），删除重复 `CleanupAsync(long, string)`，`IRecognitionSessionControl` 收口为 `CancelSessionAsync`；`Builder` / `Hosting` / `CapabilityGraph` / `RecognitionAudioRecordingService` / `Demo` / `Benchmark` / `README` 收敛至 `IStreamASRService`；翻转 4 处旧 `FinishCount` 断言为 `CancelCount==1 && FinishCount==0`。 | Assistant 生产代码 `IASRService` 引用 = 0；Demo 与 Benchmark 0 警告 0 错误；既有测试全绿。 |
| **Step 2 — 状态模型收敛（零新增锁）** | 新增 `Modules/Recognition/State/RecognitionTurn.cs` 与 `RecognitionCaptureState.cs`（无自锁）；合并 `RecognitionModule` 三张 turn 字典为 `_turns`；精简 `IRecognitionCaptureOwner`（移除纯无状态 `CanObserveCaptureStartFailure`）；同步更新 `ArchitectureOwnershipContractTests` 与补 `RecognitionCaptureStateTests`。 | 零新增锁；`RecognitionModuleContractTests`、`ArchitectureOwnershipContractTests`、并发/分配预算全绿。 |
| **Step 3 — 流式阅读器 + 终结去重 + 零忙等（并发核心）** | `RecognitionSession` 接入 linked `_streamReadCts`（cancel-only + 最后退出者释放）、`WaitForFeedIdleAsync` 零忙等、单消费者流认领；`RecognitionOutcome` 增 `AlreadyPublished`（覆盖 `RecognitionEffectHandler` 与 `BargeInRecognitionOutcomeCoordinator`）；`RecognitionModule` 实现受监管 `RunStreamReaderAsync`、独立 `OnStreamFaultedAsync`（claim 失败同步退出）与 `AsyncLocal` Debug 防自等断言。 | 全部 P0/P1 并发测试（停机死锁、双通道故障防自等、双上报防 `Idle→Idle`、Confucius4 取消回收、join 超时）全绿。 |
| **Step 4 — 预览事件 `UserSpeaking` 与接受闩锁** | 新增 `Kernel/Extensions/TurnPreviewPolicy.cs`、`Api/Events/UserSpeakingEventArgs.cs`、`Modules/Recognition/Contracts/IRecognitionPreviewSink.cs`、`Runtime/Publications/Dispatching/RecognitionPreviewSink.cs`；贯通 `OrderedPublicationBoundary` → `AssistantEventDispatcher` → `AssistantRuntime` → `VoiceAssistant.UserSpeaking`；实现 `OpenPreview/ClosePreview`（普通回合在 `RecognitionHandler.HandleSessionStarted` Stage 3、验证回合在 `BargeInHandler.ApplyValidationAccepted` Stage 3）及 `Session._lock` 内严格版 EO-20 入队。 | `TurnPreviewPolicy` 单测、U1–U4 / EO-20 / EO-21、`SingleTalk PendingSpeaker→Authorized`、被拒 `RecognitionSessionReady` 零预览、`FireRed2` final-only 端到端全绿。 |
| **Step 5 — 尾巴收口 + 文档同步 + 全量门禁** | 移除 `BargeInHandler` 冗余 `: IActiveNearEndConversationView`；更新 `voicebox-assistant-architecture.md`、`speaker-verifier-evaluate-core-refactoring.md` §11；执行 `AGENTS.md` 风格审计、R1–R6 全量门禁与 12 项附加验收测试。 | 全量 `VoiceBox.Assistant.Tests` + Demo + Benchmark + `git diff --check` 100% 通过。 |

### 强制验收门禁（R1–R6，含评审 §8 全部 12 项附加测试）

- **R1 — 全栈 `IStreamASRService` 收敛与防腐蚀**：生产代码零 `IASRService` / `OfflineRecognitionProviderAdapter` / `RecognitionSessionStartResult`；仅 `StreamRecognitionProviderAdapter` 接触 `VoiceBox.Core.Services.ASRService.*`；`RecognitionModule` 不直接引用 `OrderedPublicationBoundary` 具体类；`BroadCallbackDependencyClosureTests` 0 新增白名单。
- **R2 — 单锁聚合、无死锁与停机收敛**：零新增模块锁；覆盖评审 #1/#2 停机死锁测试（说话中 Stop + 永不完成流 / Stop 撞 Cancel）、#3 FireRed2 双通道故障防自等、#12 `MarkTerminal` 后 OCE/ODE 静默。
- **R3 — `Cancel` 零无效推理**：停机、唤醒打断、被拒 `RecognitionStarted`（含 `PrepareAsync` 四条退出路径 #11）、Finish 前取消、Direct/Pump feed 失败、中途流故障全部验证 `CancelCount == 1 && FinishCount == 0`；Confucius4 取消 Finish 正确回收容量。
- **R4 — 预览门控与严格版 EO-20 / EO-21**：覆盖 #4 被拒 `RecognitionSessionReady` 零 `UserSpeaking`、#5 join 超时 + 迟到快照 `UserSpoke` 后无 `UserSpeaking`、#9 Accepted 打断 `BargeInValidation(Accepted) ≺ UserSpeaking`、#10 SingleTalk `PendingSpeaker → Authorized` 抑制与同文本解禁、FireRed2 final-only 端到端 0 多余 `UserSpeaking`。
- **R5 — 单一上报源与零退化**：覆盖 #6 中途流故障 + `SpeechEnded`（1 次 `RecognitionFailed`、0 次 `Idle→Idle`、`StateChanged(→Idle)` 恰 1 次）、#7 `Recognizing` 中途流故障恢复输入门、#8 验证回合中途流故障唯一收敛；G1 / G2 / 8 Golden Traces / G4（160/256/320 + Barge-in）100% 绿灯。
- **R6 — 文档与风格一致性**：架构文档 §7/§8/§9.2/§10.2–10.3（EO-20/EO-21）/§11、`speaker-verifier-evaluate-core-refactoring.md` §11、`README.md`/`README.en.md` 同步完成；全量新增/修改 C# 文件严格遵守 [`AGENTS.md`](file:///e:/Projects/voicebox/AGENTS.md)（≤160 字符单行、单类单文件、0 警告）。
