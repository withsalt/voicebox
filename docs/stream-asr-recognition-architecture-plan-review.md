# `IStreamASRService` 收敛与 `RecognitionModule` 重写方案 — 严格架构评审

> **文档定位**：对 [`stream-asr-recognition-architecture-plan.md`](stream-asr-recognition-architecture-plan.md) 的独立架构评审，面向方案作者与实现者。评审结论不是"能否做"，而是"按现文能否安全落地、哪里会挂、哪里是伪保证、哪条拆解是净增复杂度"。
>
> **评审基线**：`HEAD = aeab1d9`（`fix: FireRed2ASR 支持 IStreamASRService`）。方案声明基线为 `9a8573d`，但其 FireRed2 语义行依赖 `aeab1d9`，两者不一致；本文所有行号以 `aeab1d9` 为准，方案合入前需整体重核一遍。
>
> **评审方法**：逐行精读 `Modules/Recognition/*`、`Runtime/Control/*`、`Runtime/Effects/*`、`Runtime/Lifecycle/*`、`Runtime/Publications/*`、`Kernel/*`、4 个 Provider 的 `AsrSession` 实现、`AsrSessionManager`、Composition/Hosting/Diagnostics/Demo/Benchmark，以及 16 个架构契约测试；所有结论附源码位置。未逐行核实的项集中在 §10 明示。

---

## 0. 评审结论

**方案的问题诊断基本属实，方向正确，但不能按现在的文本直接开工。**

- **诊断成立**：D1（弃用路径仍触发 Provider 终局推理）、D2（流未被消费）、D4（`Task.Yield` 忙等）、D5（诊断装饰器切断流式）均可在源码中复现；四个生产 Provider 确实全部实现 `IStreamASRService`，语义矩阵逐行核对基本准确。
- **三类阻塞**：
  1. **P0：一个确定性的停机死锁**——方案要求把流阅读器交给 `AssistantTaskSupervisor` 监管（`awaitOnStop: true`），但停机顺序是"先等任务、后取消 ASR 会话"，而阅读器只认会话级 CTS。任何"说话中 Stop"都会挂死。方案的测试计划恰好绕开了这一点。
  2. **P1：三处"保证"与源码不符或依赖未声明的前提**——"被拒 `RecognitionStarted` 时阅读器从未启动"与 `RecognitionHandler` 的实际顺序相反；EO-20 在 join 超时路径不成立；"终结失败单通道上报"在阅读器与 effect handler 之间存在双通道，且 `Cancelled` outcome 回灌会制造 `Idle→Idle` 的 `StateChanged`。
  3. **P2：`RecognitionCaptureLedger` 拆锁是净增复杂度**——新增一把锁、一个跨三锁的 attach 重试协议，换来的只是文件行数；模块真正复杂的原因是三张 turn 键字典并存，而不是"账本住在模块里"。

**建议**：先修 P0/P1；用"turn 聚合 + Kernel 纯预览策略 + 接受闩锁"替代 ledger 拆锁；按 §7 的修订顺序落地，每步独立可回滚。

---

## 1. 评审范围与论断核实表

### 1.1 已核实的论断

| 方案论断 | 核实结果 | 证据 |
| --- | --- | --- |
| 4 个生产 Provider 均 `BaseASRService + AsrSession + IStreamASRService`，DI 默认注册 `IStreamASRService`、`IASRService` 作别名 | **成立** | `Confucius4ASRService.cs`、`DoubaoOnlineASRService.cs`、`Qwen3ASRService.cs`、`FireRed2ASRService.cs`；各 `*ASRServiceExtension.cs` |
| 语义矩阵（严格单消费者、累计快照、`RetainAfterFinishWaitCancellation`、final-only、服务端提前终结） | **基本成立**（Doubao worker 细节见 §10） | `Confucius4Session.cs:89,115-128`；`SeedAsrSession.cs:91-125,190-201`；`Qwen3AsrSession.cs:129-158,196-219`；`FireRedSession.cs:93-106,108-129` |
| D1：弃用/被拒/停机路径仍调用 `FinishSessionAsync`，触发一次无意义终局推理 | **成立** | `RecognitionModule.cs:79,85,104,110,116` → `CleanupProviderSessionAsync:875-893` → `FinishCoreAsync` → `_provider.FinishSessionAsync:794` |
| D2：`GetStreamResultAsync` 无消费方 | **成立** | 全库仅 Provider 实现与测试/组件 Demo 调用，Assistant 无调用 |
| D4：`while (true) { ... await Task.Yield(); }` 忙等 | **成立** | `RecognitionModule.cs:956-966` |
| D5：`RecognitionAudioRecordingService` 只实现 `IASRService` | **成立** | `RecognitionAudioRecordingService.cs:15` |
| U1 的授权事实（SingleTalk 并行复核、Accepted 后 TurnId 切换、ValidationTurnId 归零） | **成立** | `TurnKernel.cs:97-108,142-165,338-398,400-470`；`SingleTalkAuthorizationHandler.cs:119-160`；`TurnBoundaryHandler.HandleSpeaking` |
| 方案 §3.5.1 收益①："若 `PublishRecognitionStartedAsync` 被拒绝，流阅读器从未启动" | **不成立** | 见 R-P1-1，`RecognitionHandler.cs:96-145` |
| 方案 §5.2 U2："StreamReader 已完全退出 → 数学保证 `UserSpeaking ≺ UserSpoke`" | **部分成立**，join 超时路径不成立 | 见 R-P1-2，方案 §4.3 第 5 条 |
| 方案 §2.1 "重写后 `RecognitionModule` ~500–540 行" | **不成立 / 不可作为验收指标** | 见 R-P2-4 |
| 方案声明基线 `HEAD = 9a8573d` | **不一致** | FireRed2 行依赖其后提交 `aeab1d9` |

### 1.2 判定口径

- **P0**：会导致挂死/数据损坏/不可恢复状态，必须随方案修正，否则不得开工。
- **P1**：会产生错误事件、重复上报、越权/泄漏或依赖未声明前提；必须修正或显式降级契约措辞。
- **P2**：抽象退化、耦合扩大、文档/兼容性缺口；可与主体并行处理，但不应被"顺带完成"掩盖。

---

## 2. P0：确定性的并发缺陷

### R-P0-1 停机死锁：流阅读器 `awaitOnStop: true` + 未链接 run token

**方案原文**：§3.5.1 第 1 步"……立即启动 `RunStreamReaderAsync(...)` 并通过 `_taskTracker?.Track(task, "recognition.stream-reader", session.TurnId)` 登记到 `AssistantTaskSupervisor`"。

**源码事实链**：

1. `IRuntimeTaskTracker.Track` 的显式实现走 `AssistantTaskSupervisor.Track(..., AssistantTaskFaultPolicy.ObserveAndLog)`，`awaitOnStop` 取默认值 `true`（`AssistantTaskSupervisor.cs:32,79`）。
2. 停机顺序（`AssistantRuntimeLifecycle.cs:347-369`）：
   ```
   _runScope.Cancel();                    // :356
   ...
   await _modules.StopAsync();            // :365
   string? abandonedSession = _recognition.TakeAbandonedSession();      // :367
   if (abandonedSession is not null)
       await _recognition.CleanupAbandonedSessionAsync(abandonedSession); // :369
   ```
3. `_modules.StopAsync()` → `AssistantRuntimeLifecycleCoordinator.StopAsync`（`:104`）→ `await _tasks.WaitForCompletionAsync()`（`:116`）。
4. 阅读器阻塞在 `await foreach (_provider.ReadStreamResultsAsync(sessionId, streamToken))`，`streamToken` 来自会话级 `_streamReadCts`；只有 `BeginTerminalDrain` / `BeginCancel` / `MarkTerminal` 才会取消它，而这些都发生在 `Finish` 或 **:369 的 cleanup**。

**结果**：`WaitForCompletionAsync` 等待一个没有任何人取消的任务。**任何"Listening/Recognizing 状态下 Stop"都会挂死**。现有测试 `VoiceAssistantLifecycleTests.StopWhileListeningWithActiveAsrSession_CleansAsrSession`（`VoiceAssistantLifecycleTests.cs:424-441`）正处在这个路径上；方案把 `FakeAsrService` 升级为 `IStreamASRService` 后，如果它的 `GetStreamResultAsync` 立即完成，测试会"变绿"但掩盖真实故障。

**必须修正**（二选一，推荐 A）：

- **A（推荐）**：会话级 `_streamReadCts` 与 **run token** 链接。模块在 `StartAudioPump(CancellationToken)`（`AssistantRuntimeLifecycle.cs:154` 已传 `runCts.Token`）或首次 `PrepareAsync` 的 token 上保存 run token，为每个会话创建 `CancellationTokenSource.CreateLinkedTokenSource(runToken)`。`Dispose` 时要释放链接源。
- **B**：阅读器以 `awaitOnStop: false` 登记，并在 Stop 路径显式 cancel-and-join。不推荐：Dispose 期间阅读器仍可能触碰已释放的 publication boundary / logger。

**验收**：新增"说话中 Stop + Provider 流永不完成"的测试，Stop 必须在有界时间（建议 ≤ `CleanupTimeout` + 1s）内完成；再补"Stop 时阅读器正好在 Provider cancel 中"的用例。

---

### R-P0-2 阅读器自等待：`calledFromStreamReader` 只覆盖 join，不覆盖"等待既有终结任务"

**方案原文**：§3.5.2 Cancel 第 1 步"若已被 `FinishAsync` 认领则直接等待既有终结任务返回（完全幂等）"；§4.3 第 2 条只规定 `calledFromStreamReader == true` 时"仅取消 `_streamReadCts` 而不 `await _streamReaderTask`"。

**风险链**：流故障路径 → 阅读器尝试 claim 终结操作 → 失败（`FinishAsync` 已认领）→ 若实现者"顺理成章"地调用共享的 `CancelSessionAsync` 入口，该入口会 `await` 既有 terminal task → 而 `FinishAsync` 正在 `StopAndJoinStreamReaderAsync` 等阅读器退出 → **自死锁**。方案只防了 join 这一半，没防 claim 等待这一半。

**必须修正**：

- 写成硬规则：**阅读器线程永不 `await` 任何 terminal operation task，也永不调用会等待既有 terminal task 的内部 cancel 入口**。claim 失败分支同步记录 Debug 日志并退出。
- `fromReader` 标志必须从 claim 开始贯穿到 provider cancel、join 的每一步，而不是只在 join 处判断。
- 在 `StopAndJoinStreamReaderAsync` 内部加 Debug 断言：若当前线程是阅读器线程且 `calledFromStreamReader == false`，视为编程错误直接断言（避免未来回归）。
- 补测试：Provider 的 `FinishSessionAsync` 故意等待结果流被读完（模拟 FireRed2 双通道故障），同时结果流抛错；断言 Finish 返回、阅读器退出、无死锁。

---

## 3. P1：正确性与事件顺序

### R-P1-1 两个"接受点"混淆：attach 早于 Kernel 接受，阅读器会先启动

**方案原文**：§3.5.1"① 若 `PublishRecognitionStartedAsync` 被拒绝，流阅读器**从未启动**，直接 `CancelSessionAsync`"。

**源码事实**（`RecognitionHandler.HandleSessionStarted`，`RecognitionHandler.cs:96-145`）：

```
L100  TryAttachStartedSession(...)     // 生产路径在此 attach、OpenAudioAdmission、DrainSessionAudio
L122  _commit.TryCommit(readySignal)   // Kernel 级接受在这里才发生
L127  bool sessionAccepted = isValidationTurn || recognitionReadyWasDeferred || kernel.Accepted;
L128  if (!sessionAccepted) return ControlSignalOutcome.Rejected;   // 但 attach 已经发生
```

`PublishRecognitionStartedAsync` 返回的是 handler 处理完后的 `Accepted`，而 attach（以及方案要加的阅读器启动）发生在其之前。因此"被拒则阅读器从未启动"**与源码相反**；更根本的是：被拒/未接受的回合也可能通过 U1（`Listening` + TurnId 匹配）发布 `UserSpeaking`。对四个流式 Provider 该窗口极小（需要先解码出结果），但对任意 `IStreamASRService` 实现是真实漏洞。

**必须修正**：

- `RecognitionSession` 增加"预览准入"闩锁：`OpenPreview()` / `ClosePreview()`；阅读器在发布前检查。闩锁只在 **Kernel 接受点** 打开——即 `HandleSessionStarted` 的 `sessionAccepted` 分支（Stage 3 Apply，在 Commit 返回之后），建议通过 `IRecognitionSessionControl.ConfirmSessionAccepted(turnId, sessionId)` 或在 `TryAttachCaptureSession` 的返回值上携带接受结果。
- **不要**用 `ConversationState == Recognizing` 替代：验证回合 Acceptance 后一直停留在 `Listening`（`HandleSessionStarted` 对 `isValidationTurn` 跳过 Ready 提交），改用 Recognizing 会把 Accepted 后的预览全部抑制。
- 补测试：`RecognitionStarted` 通过 ingress，但 `RecognitionSessionReady` 被 Kernel 拒绝 → 零 `UserSpeaking`。

### R-P1-2 EO-20 不是"数学保证"

**方案原文**：§5.2 U2"StreamReader 已完全退出 → 数学保证 `UserSpeaking` 严格先于 `UserSpoke`（EO-20）"；§4.3 第 5 条"自定义 `IStreamASRService` 忘记关闭结果流 → `CleanupTimeout` 预算内等待阅读任务退出"。

在 join 超时路径上，`FinishAsync` 会带着仍存活的阅读器返回。此时存在 `TryClaimPartialPublish` 返回 true 与 `RaiseUserSpeaking` 入队之间被抢占的微窗口：阅读器稍后恢复 → `UserSpeaking` 入队 → 可能落在 `UserSpoke` 之后。**"数学保证"目前只在"Provider 在 `CleanupTimeout` 内可 join"这一未声明前提下成立。**

**必须修正**（二选一，明确写进方案与架构文档）：

1. **严格版**：把 `RaiseUserSpeaking` 的入队放进 `RecognitionSession._lock` 内完成（边界 enqueue 非阻塞、无用户代码；锁序 `Session._lock → Publication admission`，与架构文档 §9.2 第 5 级一致，需补进文档）。这样 `BeginTerminalDrain` 与"入队"互斥，EO-20 才真正成立。
2. **诚实版**：保留锁外入队，但把 U2 改述为"对在 `CleanupTimeout` 内可 join 的 Provider 成立"；join 超时按内部 fault（建议 `VBX-CTRL-021` 家族）收敛，并把该 Provider 视为违反 `GetStreamResultAsync` 契约。**不能继续写"数学保证"。**

同时补测试：join 超时的自定义 Provider + 迟到快照 → `UserSpoke` 之后不得出现 `UserSpeaking`。

### R-P1-3 U1 把 Kernel 策略复制进模块；Accepted 事件存在顺序洞

**事实**：

1. U1 在模块/session 内重写了 `ReduceRecognitionCompleted`（`TurnKernel.cs:142-165`）与 `ReduceSingleTalkAuthorizationResolved`（`:378-398`）的判定。Kernel 演进（新增状态、授权语义变化）时，预览门会**静默漂移**；这是典型的抽象退化。
2. `AssistantControlLoopTurnWriter.Commit` 在 **L81 发布 snapshot、L83 之后才执行 publish effect**。因此 `InterruptionResolved(Accepted)` 的提交里，阅读器可能先看到 `TurnId/Listening` 的新快照并发出预览，而 `BargeInValidation(Accepted)` 事件尚未入队。

**修正**：

- 把 U1 提升为 Kernel 旁边的**纯函数**，配 Kernel 级单元测试；模块只调用它：
  ```csharp
  // Kernel/Extensions/TurnPreviewPolicy.cs
  internal static bool AllowsSpeakingPreview(this TurnSnapshot snapshot, long sessionTurnId)
      => sessionTurnId > 0
          && snapshot.TurnId == sessionTurnId
          && snapshot.ConversationState is AssistantState.Listening or AssistantState.Recognizing
          && snapshot.Authorization is TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.Authorized;
  ```
- Accepted 顺序洞由 R-P1-1 的"接受闩锁在 Commit 之后打开"自然解决（Stage 3 Apply 晚于 effect 入队）；若不做闩锁，则必须新增顺序约束（如 EO-21：`BargeInValidation(Accepted) ≺ 该回合首条 UserSpeaking`）并接受其实现代价。

### R-P1-4 终结失败双通道上报，且 `Cancelled` outcome 可能制造 `Idle→Idle` 的 StateChanged

**事实**：

1. 阅读器流故障路径：claim 成功 → 自行 `PublishRecognitionFailedAsync`（`AssistantControlSignalGateway.cs:211`）→ 完成 terminal op。之后 VAD 端点触发的 `RecognitionEffectHandler.FinishAsync`（`RecognitionEffectHandler.cs:50-110`）拿到同一终结结果并**再次**提交 `OperationFailed(RecognitionFailed, effect.OperationId, ...)`。
2. 两边 operationId 不同（session op vs SpeechEnded effect op），`OperationCorrelationGate.TryAdmit`（`OperationCorrelationGate.cs:24-55`）按 `(turn, opId, kind)` 记录，**不会去重**。第二次被 Kernel 拒绝（`ReduceRecognitionFailed` 需要 Listening/Recognizing），但 `HandleRecognitionFailed` 仍会再跑一遍 `UnwindAsrStartFailure`。
3. 更危险：如果实现者把阅读器路径的 terminal op 完成成 `Cancelled`（"Cancel 语义"很自然），effect handler 会提交 `OperationCancelled` → `TurnSignal.CancelRequested(..., "response-cancelled")` → `ReduceCancelled`（`TurnKernel.cs:512`）**没有 Idle 守卫**，其通用分支在 `TurnKernel.cs:552` 无条件发布 `PublishStateChangedEffect(current.ConversationState, Idle)` → 在已 Idle 的回合制造 `Idle→Idle`，违反 EO-18。

**修正**：

- `RecognitionOutcome` 增加"已上报"事实（`bool AlreadyPublished` 或独立 `RecognitionOutcomeKind`）；`RecognitionEffectHandler` 对该事实不发 signal。**每个语义结果只允许一个上报源。**
- 明确阅读器 claim 路径的 outcome 必须是 `Failed + AlreadyPublished`；内部 `CancelSessionAsync`（Wakeup/停机）的 `Cancelled` 同样带 `AlreadyPublished`，且调用方不得把 outcome 回流到 effect handler。
- 补测试：中途流故障 + 随后 `SpeechEnded` 到达 → 仅 1 次 `RecognitionFailed`、0 次 `Idle→Idle`、`StateChanged(→Idle)` 恰好 1 次。

### R-P1-5 D1 只修了一半：`CleanupProviderSessionAsync` 未列入改动清单

方案只写了"被拒 `RecognitionStarted` 直接 `CancelSessionAsync`"，但 `CleanupProviderSessionAsync` 同时服务：

- `PrepareAsync` attach 失败（`RecognitionModule.cs:79`）
- `PublishRecognitionStartedAsync` 被拒（`:104` → `CleanupAsync:726`）
- start 等待被取消（`:110`）
- start 抛异常（`:116`）

这四条路径现在都会触发一次 Provider `Finish`。§6.1 的变更表里没有它。必须显式改成 Cancel 语义（建议重命名为 `TeardownProviderSessionAsync`，与"快路径 Cancel"区分），并注意 `IASRService.CancelSessionAsync` 的文档语义：**token 只取消等待，Provider 清理会继续并保留容量直到在途工作退出**——不要假设 Cancel 返回即已释放。

### R-P1-6 阅读器生命周期细节（CTS / Retire / Provider 释放语义）

- **CTS 释放**：方案称 `_streamReadCts` "在 `MarkTerminal()` 中统一释放"。若先 `Dispose` 后阅读器下一次 `ReadAllAsync` 注册，会抛 `ObjectDisposedException` 而不是 `OperationCanceledException`。规则应改为：`MarkTerminal` 只 cancel；`RetireSession`（join 之后）或 `Dispose` 时才 dispose；阅读器对"token 已取消后的 ODE"按静默处理。
- **Retire 时关闭预览**：`RetireSession` 必须同步 `ClosePreview`，否则 join 超时后阅读器仍可能发布。
- **不可假设 Provider 立即释放**：`AsrSessionManager.CancelAsync` 用 `WaitAsync(ct)`，超时后底层清理仍在继续并占容量；`Stop`/`Cleanup` 的时间预算应按此建模。

---

## 4. P2：抽象退化与方案自身的不自洽

### R-P2-1 `RecognitionCaptureLedger` 拆锁是净增复杂度，不是简化

**方案论据**：`_captureByTurn` 占 37% 代码量、与会话注册表混锁、"形式主义"中间接口。

**核实与反驳**：

- 现有 `_lock` 同时保护三张 turn 键字典（`RecognitionModule.cs:26-35`）：`_sessionsByTurn`、`_pendingAudioByTurn`、`_captureByTurn`。**单锁是正确性优点**：`RetireSession`（`:895-913`）一次移除三张表 + provider 表，天然原子。
- 拆出独立叶锁后，`TryAttachCaptureSession` 变成方案 4.3.1 描述的三锁接力 + 重试循环（`DrainPendingForAttach → TryEnqueueOwnedBootstrap → Module._lock → Ledger._lock 复核后发布 SessionId`），比现在 `:410-464` 的单锁 + 会话锁版本**更难证明**，并把 attach 原子性从一把锁扩散到两把。
- 方案以"85 行泵拆出会制造双向耦合"为由拒绝拆泵，却把"捕获期状态模型"拆出去——逻辑上不成立：泵是纯循环，账本是状态模型，后者才应留在状态的唯一所有者里。

**替代设计（见 §5.1）**：把三张 turn 键字典合并成一个 `RecognitionTurn` 聚合，仍由模块 `_lock` 保护。收益：三表生命周期一致性问题结构性消失、attach 协议回到一把锁、少掉三份字典维护与 `RetireSession` 的四路删除；**且不需要架构文档新增锁层级**。

### R-P2-2 删除 `IRecognitionCaptureOwner` 的耦合代价被低估

该接口是同命名空间单实现，确实有形式主义成分；但它是 `RecognitionTurnOwner` 能做什么的**唯一上限**（12 个方法）。删掉后让 router 同时持 `RecognitionCaptureLedger` + `RecognitionModule`，等于让路由层可以看到模块的全部内部方法。并且 `ArchitectureOwnershipContractTests.TurnObservationOwners_KeepFeatureResourcesWithTheirSoleModuleOwner` 明确断言 router 持有 `IRecognitionCaptureOwner`（`ArchitectureOwnershipContractTests.cs:432`）。

**建议**：配合 §5.1 的 turn 聚合，保留一个 3–5 方法的窄 capture 端口（`GetCaptureSessionId` / `ObserveAudio` / `ObserveSpeechEnded` / `TryAttach`），把"删 10 处透传"和"扩大耦合面"区分开。若要彻底删接口，则必须同时引入 turn 聚合，否则是纯耦合扩大。

### R-P2-3 可选依赖的 null 语义 + 模块直接依赖 Runtime 具体类

方案构造器：`IRecognitionAudioSnapshot? audioSnapshots = null, IRuntimeTaskTracker? taskTracker = null, OrderedPublicationBoundary? partialStream = null, ITurnStateView? turnState = null`。四个可选参数、四个 null 分支，生产/测试组合成倍，且"null = 不提供预览"这类语义散落在模块方法里。

**建议**：

- 把预览能力收成一个可选协作者 `RecognitionPreviewOutput?`（内部持有 boundary + 状态视图 + 门控策略），一个 null 分支；或设为必需，测试传静态 view / 空 boundary。
- `Modules` 依赖 `Runtime/Publications/Dispatching/OrderedPublicationBoundary` 具体类违反架构文档 §8 的依赖方向（`Runtime ▶ Modules`）。虽然 `ResponseModule` 已这么干（属既存债务），但方案在"架构收敛"名义下扩大该债务，至少应同步 §8 文本，或引入一个 2–3 方法的 `IStreamEventPublisher` 契约。

### R-P2-4 其他必须随文档修正的事项

| 项 | 事实 | 处置 |
| --- | --- | --- |
| 行数目标 | 去掉 375 行捕获 + 22 行重复 Cleanup 后，还要新增阅读器编排（~120）、Finish/Cancel 分叉（~60）、预览门控（~40）、task tracker 接入；`FinishCoreAsync`（~100）与 `_terminalOperations`（~60）方案明确不搬。落点约 **700–760 行** | 删除"~520 行"表述，不以行数作验收 |
| 死代码 | `Modules/Recognition/Models/RecognitionSessionStartResult.cs` 全库仅声明、无引用 | 随收敛删除 |
| 基线 | 方案自称 `9a8573d`，FireRed2 行依赖 `aeab1d9` | 更新基线并重核全部行号 |
| README | 示例仍用 `IASRService`（`README.md:126,137`、`README.en.md:125,136`） | 加入文档同步清单 |
| 公开 API 破坏 | `UseAsr(IASRService)` → `UseAsr(IStreamASRService)`、`RecognitionAudioRecordingService` 类型/构造、`IRecognitionSessionControl` 改名 | 增加"破坏性变更"章节与迁移说明 |
| 流的独占消费 | Assistant 接管后 `GetStreamResultAsync` 成为独占资源（Confucius4/FireRed 二次订阅直接抛异常） | 写入公开契约文档 |
| 事件语义 | `UserSpeakingEventArgs.Text` 是累计快照，`AssistantTextEventArgs.Delta` 是增量 | XML 注释明确"文本可被后续快照修订"；字段名可考虑 `SnapshotText` |
| 预览关闭点 | 方案只写了 `BeginTerminalDrain` / `BeginCancel` | 还需覆盖 `MarkStreamFailed`、`RetireSession` |

---

## 5. 推荐替代设计（更简洁、可落地）

### 5.1 状态模型：`RecognitionTurn` 聚合（替代 `RecognitionCaptureLedger` + 独立锁）

```csharp
// Modules/Recognition/Controllers/RecognitionTurn.cs
// 受 RecognitionModule._lock 保护，无自锁；与 RecognitionSession 形成 module→session 的两层锁序。
internal sealed class RecognitionTurn
{
    public Queue<float[]> FeederPending { get; } = new();   // 原 _pendingAudioByTurn
    public CapturePhase Capture { get; } = new();           // 原 _captureByTurn
    public RecognitionSession? Session { get; set; }        // 原 _sessionsByTurn
}

internal sealed class CapturePhase
{
    public Queue<float[]> PendingAudio { get; } = new();
    public string? SessionId { get; set; }
    public bool IsValidation { get; set; }
    public bool SpeechEndedBeforeAsrReady { get; set; }
    public TimeSpan PendingSpeechDuration { get; set; }
}
```

模块保留 `_lock`、`_turns: Dictionary<long, RecognitionTurn>`、`_sessionsByProviderId`、`_terminalOperations`。移除 `GetOrCreateCaptureLocked` 的两处独立创建逻辑与 `RetireSession` 的三表删除；attach 协议退回 `:410-464` 的单模块锁版本。`RecognitionTurnOwner` 通过窄 capture 端口操作 `CapturePhase`。

**不变量**（写进架构文档）：

- `RecognitionTurn` 的字段只允许在 `RecognitionModule._lock` 内读写；`RecognitionSession` 只在 `RecognitionModule._lock` 内被查找/替换，其内部字段由其自身叶锁保护。
- 同一 turnId 的 `RecognitionTurn` 在 `RetireSession` 之后不得重建（沿用现有"迟到音频不复活记录"的判定）。
- 音频四段顺序（`BootstrapPreRoll → CapturePending → FeederPending → LiveAudio`）由聚合中的显式分段队列表达，而不是由三张表 + 锁序隐含推导。

### 5.2 预览策略：Kernel 纯函数 + 接受闩锁

- `Kernel/Extensions/TurnPreviewPolicy.cs`：纯函数（见 R-P1-3），模块与 Kernel 测试共用同一语义。
- `RecognitionSession.OpenPreview()/ClosePreview()`：`OpenPreview` 只在 `HandleSessionStarted` 的 `sessionAccepted` 分支调用；`ClosePreview` 在 `BeginTerminalDrain`、`BeginCancel`、`MarkStreamFailed`、`RetireSession` 调用。
- 阅读器发布顺序：`IsPreviewOpen` + `TurnPreviewPolicy` 双门 → `TryClaimPartialPublish`（去重）→ 入队。若采纳严格版 EO-20，入队也在会话锁内完成。

### 5.3 终结语义：`AlreadyPublished` + 单一上报源

- `RecognitionOutcome` 增加 `bool AlreadyPublished`（或 `RecognitionOutcomeKind.AlreadyReported`）。
- 规则：**凡是由模块直接调用 `PublishRecognitionFailedAsync` 的路径，其 terminal outcome 必须标记 `AlreadyPublished`，effect handler 见到该标记不再提交 signal。**
- 保留 `_terminalOperations` 的 exactly-once 语义不变。

### 5.4 流读取任务：run-token 链接 + claim/join 规则

- 每个会话的 `_streamReadCts` 由 `runToken` 与自身 cancel 组成链接源（R-P0-1）。
- 阅读器线程禁止 await terminal task（R-P0-2），claim 失败同步退出。
- join 在 provider Finish 之后；`fromReader` 贯穿全链路；超时按 R-P1-2 选择严格版或诚实版。

### 5.5 方案中应保留的部分

- `StreamRecognitionProviderAdapter` 薄防腐蚀层与 `RecognitionTranscriptSnapshot`（`AsrResult` 可变快照必须立即复制）。
- `Finish`/`Cancel` 语义分离、`WaitForFeedIdleAsync` 零忙等、`Cancel` 强制一等契约。
- `UserSpeaking` 作为非状态型流事件走 `OrderedPublicationBoundary`（与 `AssistantText` 同构），默认公开。
- 删除 `CleanupAsync(long, string)` 重复入口与 `OfflineRecognitionProviderAdapter`。

---

## 6. 方案逐节修订映射

| 方案位置 | 处置 | 依据 |
| --- | --- | --- |
| §1.2 语义矩阵 | 保留；更新基线并逐行重核（尤其 Doubao worker 行） | §10 |
| §2.1 架构原则 2"端到端流式闭环" | 保留；删除"数学保证"类措辞或条件化 | R-P1-2 |
| §2.1 架构原则 3"明确拆出 RecognitionCaptureLedger" | **改为** §5.1 的 turn 聚合；不新增独立锁 | R-P2-1 |
| §3.1 外部 API/组合/诊断收敛 | 保留；补 README 与破坏性变更说明 | R-P2-4 |
| §3.2 适配层与快照 | 保留 | 核实成立 |
| §3.3 `RecognitionCaptureLedger` | **删除该节**，替换为 turn 聚合 | R-P2-1 |
| §3.4 `RecognitionSession` 升级 | 保留；增加 `OpenPreview/ClosePreview`、CTS cancel-then-dispose 规则、`AlreadyPublished` | R-P1-2/4/6 |
| §3.5.1 `ActivateSessionAudio` 收益① | **修正**：接受点与 attach 点分离；阅读器启动不等于预览准入 | R-P1-1 |
| §3.5.2 Finish/Cancel | 保留；补 `CleanupProviderSessionAsync` 改造与 `AlreadyPublished` | R-P1-4/5 |
| §3.5.3 流故障早报 | 保留；claim 失败必须同步退出；失败上报单一源 | R-P0-2/R-P1-4 |
| §3.5.4 窄端口改名 | 保留；若采纳 turn 聚合则同步 capture 端口 | R-P2-2 |
| §4.1 锁层级 | 按 §5.1 简化，不新增 ledger 层；补"session → publication admission"（若采纳严格版） | R-P1-2/R-P2-1 |
| §4.2 时序图 | 修正：join 的条件性、接受点、`AlreadyPublished` 分支 | R-P0/R-P1 |
| §4.3 竞态自检表 | 增加 P0-1/P0-2/R-P1-1/R-P1-4 四条；第 5 条改为"有界 join + 契约条件" | 同上 |
| §5.1–5.2 事件契约与 U1–U4 | 保留；U1 提升为 Kernel 纯函数；U2 条件化；补 accepted 顺序说明 | R-P1-2/3 |
| §6.1 生产变更清单 | 补 `CleanupProviderSessionAsync`、README、删除 `RecognitionSessionStartResult`、`IActiveNearEndConversationView` 尾巴 | R-P1-5/R-P2-4 |
| §7.1 四步路线 | 按 §7（本文）重排 | §7 |
| §7.2 R1–R6 门禁 | 增加 R2 的停机死锁测试、R4 的接受前预览测试、R5 的双上报测试 | §8 |

---

## 7. 修订后的实施顺序（推荐）

> 原则：每步独立可合、可回滚、可门禁；高风险并发改动建立在已简化的状态模型上。

1. **Step 1 — 契约收敛（无行为变化）**
   `IStreamASRService` 收敛、`StreamRecognitionProviderAdapter`、`Cancel` 一等契约、`CleanupProviderSessionAsync` 改 Cancel、删除重复 `CleanupAsync` 与 `RecognitionSessionStartResult`、Demo/Benchmark/录音装饰器/README 同步。
   门禁：全解决方案 0 警告；Assistant 生产代码 `IASRService` 引用为 0；既有测试全绿（除 4 处语义断言按计划翻转）。

2. **Step 2 — 状态模型收敛（纯重构，无行为变化）**
   三张 turn 字典合并为 `RecognitionTurn`；`RecognitionTurnOwner` 收窄端口；删除 `IRecognitionCaptureOwner` 或保留窄版。**不新增锁。**
   门禁：`RecognitionModuleContractTests`、`ArchitectureOwnershipContractTests`、并发/分配预算（160/256/320）逐位不变。

3. **Step 3 — 终结语义 + 流消费（并发核心）**
   `Finish`/`Cancel` 分离、`WaitForFeedIdleAsync`、`AlreadyPublished`、run-token 链接、阅读器 claim/join 规则、中途故障早报（暂无 `UserSpeaking`）。
   门禁：P0/P1 的全部新增测试（§8），包括停机死锁、自等待、双上报、join 超时。

4. **Step 4 — 预览事件**
   `TurnPreviewPolicy`、`OpenPreview/ClosePreview`、`UserSpeaking` 通道（含 EO 更新与 Golden Trace）。
   门禁：U1–U4 矩阵、Accepted 顺序、FireRed final-only 端到端。

5. **Step 5 — 文档与尾巴**
   架构文档 §7/§8/§9.2/§10.2–10.3（EO-20/EO-21）、`speaker-verifier-evaluate-core-refactoring.md` 勾选、`BargeInHandler` 冗余接口移除。

> 若排期不允许 Step 2，Step 3 可在现模型上执行，但必须把"新增锁"从 Step 3 中排除；ledger 拆锁在任何顺序下都不建议实施。

---

## 8. 附加验收测试清单（方案清单之外）

| # | 场景 | 断言 | 对应发现 |
| --- | --- | --- | --- |
| 1 | 说话中 Stop，Provider 流永不完成 | Stop 有界完成；无泄漏任务 | R-P0-1 |
| 2 | Stop 时阅读器正在 Provider cancel 中 | Stop 有界完成 | R-P0-1 |
| 3 | Provider `Finish` 等待结果流读完，同时流抛错（FireRed2 双通道） | Finish 返回、阅读器退出、无死锁 | R-P0-2 |
| 4 | `RecognitionStarted` ingress 接受但 Kernel `RecognitionSessionReady` 被拒 | 零 `UserSpeaking` | R-P1-1 |
| 5 | join 超时的自定义 Provider + 迟到快照 | `UserSpoke` 后无 `UserSpeaking`（严格版）或按契约 fault（诚实版） | R-P1-2 |
| 6 | 中途流故障 + 随后 `SpeechEnded` 到达 | 1 次 `RecognitionFailed`；0 次 `Idle→Idle`；`StateChanged(→Idle)` 恰 1 次 | R-P1-4 |
| 7 | 中途流故障发生在 `Recognizing`（非验证回合） | 输入门恢复、turn context 释放、后续可继续对话 | R-P1-4/6 |
| 8 | 中途流故障发生在验证回合 | 发布唯一 `BargeInValidation(Rejected)` 或等价收敛，不重复 | R-P1-4 |
| 9 | Accepted 打断回合 | 首条 `UserSpeaking` 不早于 `BargeInValidation(Accepted)`（若采纳 EO-21/闩锁） | R-P1-3 |
| 10 | SingleTalk `PendingSpeaker → Authorized` | 抑制期零事件；Authorized 后同文本可发布 | U1 |
| 11 | 被拒 `RecognitionStarted` | `CancelCount==1 && FinishCount==0`（含 `CleanupProviderSessionAsync` 四条路径） | R-P1-5 |
| 12 | `MarkTerminal` 后阅读器下一轮 `ReadAllAsync` | 静默退出（OCE/ODE 均不升级为故障） | R-P1-6 |

---

## 9. 附录 A：关键源码证据索引（`HEAD = aeab1d9`）

| 主题 | 位置 |
| --- | --- |
| 三个 turn 键字典与模块锁 | `src/Assistant/VoiceBox.Assistant/Modules/Recognition/Controllers/RecognitionModule.cs:26-35` |
| 被拒/失败路径触发 Finish | `RecognitionModule.cs:79,85,104,110,116,726-748,875-893`；`FinishCoreAsync` 的 provider Finish 在 `:794` |
| 忙等自旋 | `RecognitionModule.cs:956-966` |
| attach 协议 | `RecognitionModule.cs:392-464` |
| 会话锁与终结态 | `RecognitionSession.cs:146-159,161-184,205-222,246-256` |
| attach 早于 Kernel 接受 | `Runtime/Control/Handlers/RecognitionHandler.cs:96-145`（attach `:100`，commit `:122`，拒绝 `:127-131`） |
| 停机顺序 | `Runtime/Lifecycle/Controllers/AssistantRuntimeLifecycle.cs:347-369`（`:356,:365,:367,:369`） |
| Supervisor 等待 | `Runtime/Lifecycle/Controllers/AssistantRuntimeLifecycleCoordinator.cs:104-117`；`AssistantTaskSupervisor.cs:32,79` |
| snapshot 先于 effect | `Runtime/Control/Controllers/AssistantControlLoopTurnWriter.cs:81,83` |
| 双通道失败 | `Runtime/Effects/Handlers/RecognitionEffectHandler.cs:50-110`；`Runtime/Control/Controllers/AssistantControlSignalGateway.cs:211`；`Runtime/Gates/OperationCorrelationGate.cs:24-55` |
| `Cancelled` 无 Idle 守卫 | `Kernel/TurnKernel.cs:512-567`（`PublishStateChangedEffect` 在 `:552`） |
| U1 对应的 Kernel 策略 | `Kernel/TurnKernel.cs:142-165,338-398,400-470` |
| 授权事实字段 | `Kernel/Models/TurnSnapshot.cs:18`；`Kernel/Models/TurnAuthorizationStatus.cs` |
| Provider 语义 | `Confucius4Session.cs:89,115-128`；`SeedAsrSession.cs:91-125,190-201`；`Qwen3AsrSession.cs:129-158,196-219`；`FireRedSession.cs:93-129` |
| 旧测试将翻转 | `RecognitionModuleContractTests`：`AbandonedRecognizingSession_IsRecoveredFromModuleOwnershipRegistry`（`:327`）、`AudioPump_ProviderFeedFailureTerminatesOnlyItsSessionAndKeepsConsuming`（`:671`）、`Finish_AfterFeedFailureReleasesProviderAndNeverCommitsPartialRecognition`（`:726`）、`Finish_CancellationBeforeProviderFinishStillReleasesSession`（`:755`）；`VoiceAssistantLifecycleTests.cs:424-441` |
| 死代码 | `Modules/Recognition/Models/RecognitionSessionStartResult.cs`（全库无引用） |
| README | `README.md:126,137`；`README.en.md:125,136` |

---

## 10. 附录 B：未逐行核实 / 需人工确认项

1. **Doubao `SeedAsrConnectionWorker` 的提前终包与断连时序**：本文核实了 `SeedAsrSession` 的 `TrySetFinalResult`/`FailAsync`/结果 channel 语义，未逐行读 worker 的收发循环；方案矩阵该行需 Provider owner 复核。
2. **Qwen3 `RunFinalTranscription` 在空音频/极短音频下的行为**：影响"Cancel vs Finish 的浪费程度"定量结论，不影响语义结论。
3. **性能预算**：本文只做结构性评估（无新增音频热路径锁、阅读器在独立任务），未实测分配与 p99；R5 的并发/分配预算测试必须在实现后重跑。
4. **AEC Benchmark / e2e 行为差异**：`BootstrapThenRealAsrService`、`BenchmarkAsrService` 升级为 `IStreamASRService` 后，bootstrap 会话的 `GetStreamResultAsync` 语义（空流）需在 Benchmark 侧确认，未做端到端对比。
5. **`IActiveNearEndConversationView` 冗余实现移除**：已核实 `BargeInHandler` 的实现在生产路径无消费者（`NearEndDataPlane` 使用 `ActiveNearEndConversationView`），但 `CurrentTurnId` 仍有内部使用，需在 Step 5 按实际引用收尾。

---

## 11. 一句话总结

方案的诊断对、方向对，但它的"证明"目前不成立：**停机路径会挂死、阅读器会自等待、EO-20 只在理想 Provider 上成立、U1 复制了 Kernel 策略、失败上报存在双通道**；而最大的一次重构（ledger 拆锁）收益是行数、成本是锁模型。把 P0/P1 修掉、把 U1 提升为 Kernel 纯策略、用 `RecognitionTurn` 聚合替代 ledger 拆锁，这个方案才会从"看起来严谨"变成真正严谨。
