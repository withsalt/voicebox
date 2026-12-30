# VoiceBox.Assistant 架构文档

> **文档定位**：本文件定义 `VoiceBox.Assistant` 的 **v2 架构规范**（已按 [voicebox-assistant-refactor-plan.md](voicebox-assistant-refactor-plan.md) 完成全阶段落地并与当前实现及自动化门禁保持同步）。文档只描述结构、边界与契约，不夹带重构过程记录或历史缺陷说明。
>
> **适用范围**：`src/Assistant/VoiceBox.Assistant`、`src/Assistant/VoiceBox.Assistant.SpeakerEnrollment`、
> `src/Assistant/VoiceBox.Assistant.Conversation.Abstractions`、
> `src/Assistant/VoiceBox.Assistant.Conversation`、`src/Assistant/VoiceBox.Assistant.Conversation.Mcp`
>
> **相关测试**：`src/Assistant/Test/VoiceBox.Assistant.Tests/`、
> `src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark/`

---

## 1. 概览

`VoiceBox.Assistant` 是一个端到端语音助手运行时，提供：

- 双工音频输入与播放，或独立录音 + 播放；
- VAD、ASR、会话输出流、TTS 的流式编排（含预留的宿主主动播报与流式识别预览）；
- 唤醒词与连续对话；
- 多用户槽与会话隔离（未开启声纹认证时自动绑定默认用户槽；开启声纹认证时静态加载已注册用户槽并按用户完全隔离会话上下文、持久化快照、个性化 TTS 与隐私后台消息）；
- 1:N 开放集在线说话人验证与跨用户声纹碰撞防护；
- Render-Aware Barge-in（含无声纹早期压低增益，以及多用户声纹模式下的双轨混合打断：当前用户走 `speaker_conditioned_dtd` 快车道，其他已注册用户走通用 DTD + 1:N 流式声纹无缝接管）；
- 有序事件通知、生命周期与故障收敛。

**Assistant 负责语音交互与多用户槽调度；会话实现负责如何理解输入、感知当前说话人身份、生成回答和管理各自独立的对话状态。** Assistant 通过 `IConversationSession`（单默认槽模式）或 `IConversationSessionFactory`（多用户槽强制使用，默认槽亦可选）消费“本轮用户身份 + 本轮文字 → 输出事件流”，不构建 prompt、不保存历史、不实现工具循环。

架构形态是：

> **模块化单体 + 纯 `TurnStateMachine` 状态核 + 单消费者 `TurnEngine` 控制面 + 统一 `AssistantLifecycle` + 纯叶 Capability Modules + 独立实时数据面**

核心架构设计遵循三条第一性原则：

1. **状态单一所有者（Single Owner per Mutable State）**：每一份可变状态（回合状态、生命周期、音频预滚、ASR 会话、播放队列、近端双讲）只有唯一写入者，杜绝跨层镜像状态与隐式同步。
2. **消息单一表示（Single Representation per Message Class）**：低频控制语义通过单一紧凑的 `ControlMessage` 经 `ControlMailbox` 直达单线程控制面，不做多层同构消息/动作翻译；高频媒体流直接走类型化数据管线。
3. **不变量可执行（Executable Invariants）**：所有事件顺序约束（EO-xx）、停播幂等、0-alloc 入队延迟预算、无环锁序与程序集边界均绑定自动化 Golden Trace / 压力测试 / 边界测试。

同时，可插拔性是一级架构约束：核心只依赖完成一轮语音回合所需的能力端口，Wakeup、Speaker、DNR、AEC、Barge-in 在构建期按能力静态组合，缺少能力时构建期失败而不是静默降级。会话与工具能力通过独立程序集组合，不进入 Assistant 程序集。

### 1.1 明确不做

以下机制不在架构范围内：

- 灰度发布、新旧实现双跑、影子流量；
- 算法开关、运行时 fallback 或自动回退；
- Assistant 运行期间热插拔模块、动态改变能力图或自动发现插件；
- 缺少能力时静默降级，例如把 render-aware barge-in 自动退化为普通打断；
- 可查询任意服务的通用 `IAssistantPlugin`、`Get<T>()`、`IServiceProvider` 服务定位器或命名字符串插件容器；
- 在 `VoiceBox.Assistant` 内嵌通用 DI/Host 扩展层（`Microsoft.Extensions.Hosting` 集成由宿主自行完成，不污染核心运行时依赖）；
- 把逐帧音频、逐 token LLM chunk、TTS PCM 或每 hop DTD 数据送入控制队列或通用消息总线；
- 为兼容旧内部实现保留两套执行路径或伪装跨回合验证状态；
- 微服务拆分、跨进程消息总线；
- Assistant 连接、发现或调用 MCP Server（仅属于 `VoiceBox.Assistant.Conversation.Mcp`）；
- Assistant 内部保存对话历史、提交/回滚历史或拼接模型 prompt。

在 `VoiceAssistantBuilder` 中选择一组不可变能力属于启动前静态装配。Assistant 一经 `Build`，能力集合在整个实例生命周期内保持不变；需要改变组合时创建新实例。

---

## 2. 总体形态

```mermaid
flowchart TB
    Host["Console / Desktop / Worker Host"]
    Composition["VoiceAssistantBuilder + CompositionValidator + OptionsValidator"]
    Factory["AssistantRuntimeFactory"]
    Facade["VoiceAssistant 公开门面"]

    subgraph Runtime["Runtime：单线程控制面 + 统一生命周期 + 多用户槽 + 有序发布"]
        Lifecycle["AssistantLifecycle + AssistantTaskSupervisor"]
        Mailbox["ControlMailbox<br/>（无锁 Critical MPSC + 配额 Normal/Lifecycle + 完成回执）"]
        Engine["TurnEngine<br/>（Listening / BargeIn / Response Flows + Active/Retiring 双槽）"]
        Core["TurnStateMachine（纯状态转移核）<br/>+ TurnStateStore（不可变引用快照）"]
        UserSlots["UserSlotManager<br/>（默认槽 / 静态多用户槽、LRU 休眠、按用户 TTS 与隐私待播盒）"]
        VadGate["VadSpeakerGate（单讲/VAD 1:N 声纹门控）"]
        Publisher["AssistantEventPublisher（单线程 FIFO 发布器）"]
    end

    subgraph Modules["Capability Modules：模块私有状态（纯叶模块）"]
        TurnBoundary["TurnBoundary（SpeechBoundaryIngress）"]
        Recognition["RecognitionPipeline + 零拷贝 AudioSegment Channel RecognitionSession"]
        Response["ResponseCoordinator + ConversationResponseAdapter + BackgroundBridge"]
        Playback["SpeechPlaybackCoordinator（BoundedPlaybackQueue + TtsPlaybackPump）"]
        Wakeup["WakeupSessionGate + 解耦 WakeupDetectorAdapter（可选）"]
        Speaker["SpeakerVerifier（纯叶 1:N 开放集声纹引擎，可选）"]
        BargeIn["NearEndCoordinator（5+1 单锁）+ 动态说话人条件 DTD + EchoTextGuard（可选）"]
    end

    subgraph ConversationLayer["Conversation：按用户隔离的会话状态与回答"]
        Contract["IConversationSession / IConversationSessionFactory（Abstractions，仅 BCL）"]
        Default["UserConversationSessionFactory + LlmConversationSession / LlmToolConversationSession"]
        Snapshot["IConversationSnapshotStore（FileConversationSnapshotStore，按 userId 隔离）"]
        Tools["Abstractions.Tools + 默认工具运行时（支持 owned:false 跨槽共享无状态工具）"]
        McpAdapter["Conversation.Mcp"]
        McpServers["MCP Servers"]
        Llm["VoiceBox LLM providers"]
    end

    subgraph Data["实时数据面：共享 AudioBuffer + 坐标流转"]
        Audio["AudioFrontend（Duplex / Split 统一适配器）"]
        Buffer["AudioBuffer（AudioTrack.Processed 单点写入 / 多游标只读）"]
        Router["AudioFrameRouter + CapturePipeline + RenderReferencePipeline"]
        DSP["DNR / AEC / VAD / DTD / Evidence"]
    end

    Host --> Composition --> Factory --> Facade
    Facade --> Lifecycle
    Facade --> Publisher
    Facade --> Playback
    Lifecycle --> Audio
    Lifecycle --> Mailbox
    Lifecycle --> Publisher
    Mailbox -->|紧凑 ControlMessage| Engine
    Engine -->|纯状态校验与转移| Core
    Engine -->|直接协作调用| Modules
    Engine --> VadGate --> Speaker
    Engine --> UserSlots --> Contract
    Engine -->|状态型公开事件| Publisher --> Host
    Modules -->|低频 ControlMessage + 完成回执| Mailbox
    Modules -->|流式事件 ResponseTextDelta / UserSpeaking| Publisher
    Response --> UserSlots
    Contract -.-> Default
    Default --> Snapshot
    Default --> Llm
    Default --> Tools
    Tools -.->|IConversationToolProvider| McpAdapter
    McpAdapter --> McpServers
    Response --> Playback
    Audio --> Router --> Buffer
    Router --> DSP
    Buffer -->|AudioSegment / AudioTrackReader| Modules
    DSP -->|无锁 0-alloc Critical ControlMessage| Mailbox
```

---

## 3. 分层与职责边界

规范术语共五个清晰边界：

| 边界 | 唯一职责 | 可以依赖 | 严禁承担 |
|---|---|---|---|
| `Public API`（`VoiceAssistant`、`Api/*`、`VoiceAssistantBuilder`） | 唯一公开门面、冻结的公开配置/事件/状态/播放返回模型与类型化构建根；负责 disposed 保护（`ObjectDisposedException.ObjectName` 指向 `VoiceAssistant`） | `Composition`、公开值类型、`Runtime` 最小门面引用 | 拥有业务模块状态、直接驱动控制面/数据面流程、引入 `IServiceProvider` |
| `TurnStateMachine`（纯状态转移核） | 定义不可变 `TurnState`（引用类）、`TurnOnceFlags` 回合幂等位、状态转移不变量与纯校验/转移函数 | `Api` 公开状态/事件枚举、不可变值类型 | 生命周期、线程、Task、CTS、I/O、日志、Provider、可变模块状态 |
| `Runtime`（控制面 + 生命周期 + 数据管线 + 发布器） | 由 `ControlMailbox`、`ControlLoop`、`TurnEngine`（含 `Listening/BargeIn/Response` Flows 与 `Active/Retiring` 回合槽）、`VadSpeakerGate`、`AssistantLifecycle`、`AssistantTaskSupervisor`、`AudioPipelines`、`AssistantEventPublisher` 承担串行控制、资源监管、数据面路由与有序发布 | `TurnStateMachine`、能力模块、`AudioBuffer.Processed` 共享音频环 | 堆回单一上帝类、引入 4 层同构消息翻译、service locator、动态插件发现 |
| `Capability Modules` | 实现音频前端、边界入口、流式识别、回复生成、TTS 与播放、唤醒、说话人验证和打断检测；各自唯一拥有模块私有状态、缓冲与算法 | `Api`、`VoiceBox.Core` / `Conversation.Abstractions`、只读 `ITurnStateView`、`AudioBuffer.Processed` 共享音频环、回调委托 | 直接写 `TurnStateStore`、直接调用用户事件订阅者、反向引用 `Runtime` 具体控制器或跨模块横向操作私有状态 |
| `Composition` | 解析类型化输入，执行 `VoiceAssistantValidator` 构建期校验与 `VoiceAssistantOptionsCloner` 快照冻结，并由 `AssistantRuntimeFactory` 一次性完成不可变装配（构造失败逆序清理） | `Runtime`、`Modules`、Provider 适配器 | 参与运行时决策或音频热路径、暴露 `Get<T>()` 或运行时重装配 |

---

## 4. 状态核与控制面契约

### 4.1 不可变 `TurnState` 与纯状态核 `TurnStateMachine`

全局对话状态由唯一的不可变引用类 `TurnState` 表达，保存在 `TurnStateStore` 中，通过 `Volatile.Read` / `Volatile.Write` 原子发布给所有只读观察者（消除任何 struct 撕裂读），并通过 `ReferenceEquals` 支撑 `WaitForChangeAsync` 无轮询等待：

```csharp
[Flags]
internal enum TurnOnceFlags
{
    None = 0,
    RecognitionReady = 1 << 0,
    RecognitionCompleted = 1 << 1,
    ResponseGenerated = 1 << 2,
    PlaybackStarted = 1 << 3,
    ResponsePlayed = 1 << 4,
    TurnCompleted = 1 << 5,
}

internal sealed record TurnState(
    AssistantState ConversationState,
    AssistantWakeMode WakeMode,
    long TurnId,
    long NextTurnOrdinal,
    TurnAuthorizationStatus Authorization, // 仅用于单讲 SingleTalk 并行声纹复核
    bool IsPlaybackBargeIn,                // 标识本轮是否源自播放期打断（控制 ASR 后文本过滤）
    TurnOnceFlags CompletedFlags,          // 保证 EO-18 每回合每阶段至多发布一次
    string? ActiveUserId,                  // 当前活跃回合的已认证/默认用户 ID
    TurnUserAuthSource AuthSource,         // 本轮用户身份认证来源（DefaultSlot / WakeupVoiceprint / SingleTalkVoiceprint / BargeInFastDtd / BargeInVoiceprint / BackgroundOwner）
    string? SessionFocusUserId);           // 当前连续对话焦点用户 ID（回到待唤醒时在声纹模式下清空）
```

`TurnStateMachine` 是纯静态状态转移核：

- 相同 `(TurnState, input)` 必产出相同转移结果；不读墙钟、不持可变字段、不执行 I/O 或日志；
- 对所有回合内事件强制校验 `turnId == current.TurnId`、合法前置 `ConversationState` 以及 `TurnOnceFlags` 未置位，确定性拒绝旧回合、错态与同回合重复终态；
- 对非回合事件（唤醒模式变化、全局致命故障投影）提供独立纯校验分支。

### 4.2 单消费者 `TurnEngine` 与双槽回合所有权（`Active + Retiring`）

`TurnEngine` 运行在唯一专用控制线程（`voicebox-assistant-control-loop`）上，是 `TurnStateStore` 的唯一写入者，按职责组织为清晰的内聚子流（`ListeningTurnFlow`、`BargeInTurnFlow`、`ResponseTurnFlow`），直接消费 `ControlMessage` 并调用 `TurnStateMachine` 完成状态提交后，顺序触发对应的模块操作与 `AssistantEventPublisher` 事件入队——不再经由 `TurnSignal` → `TurnAction[]` → `TurnActionExecutor` 的多级翻译层。

回合与播报所有权模型覆盖三类真实场景：

1. **常规 / 打断用户语音回合（`TurnId > 0`）**：
   - `Active` 槽持有当前活动回合的运行时资源（ASR 会话引用、语音时长、回复 `CancellationTokenSource`、识别音频快照、单讲暂存识别结果）；
   - `Retiring` 槽（至多容纳正在取消收尾的旧回合）承接被打断后尚未退出 `finally` 的旧响应/旧识别清理，确保新回合不被覆盖、旧 CTS 不泄漏。
2. **后台主动回复回合（`BackgroundResponseStarted`）**：
   - 在 `Idle` 态开启一个无 ASR 阶段的真实回合（`Idle → Thinking → Speaking → Idle`），分配独立 `TurnId > 0`，遵守全部状态与打断规则。
3. **宿主公开主动播报（`VoiceAssistant.EnqueueSpeechAsync`）**：
   - 使用 `ownerTurnId == null` 进入 `SpeechPlaybackCoordinator` 共享有序队列，不归属任何对话 `ActiveTurn`；
   - 对话打断调用 `StopOwnedPlayback(ownerTurnId)` 严格按 `TurnId` 匹配，绝不误伤宿主主动播报；`VoiceAssistant.StopCurrentSpeech()` 按公开契约停止当前任意播放请求。

### 4.3 播放期打断身份策略、双轨混合多用户接管与单步原子转移

播放期打断的身份模式由是否通过 `AddSpeakerVerification(...)` 启用在线声纹认证决定：

- **身份确认关闭（默认用户槽模式）**：不装配 `SpeakerVerifier`，所有回合路由到单一默认用户槽（`Options.Users.DefaultUser`，默认 `UserId = "default"`），播放期打断使用通用 Render-Aware DTD（关闭说话人条件模型）。近端模块在 DTD 初步接受语音帧后可临时压低原回合播放增益（`PlaybackDuckGain`，默认 0.15），连续 `PlaybackDuckReleaseMs`（默认 200ms）无新近端证据则恢复；DTD 确认 `Interrupt` 后进入停播门，理由为 `audio-confirmed`。
- **身份确认开启（多用户槽 + 开放集 1:N + 双轨混合打断）**：
  - 唤醒、播放期打断与连续对话单讲均执行 **1:N 开放集声纹验证**（要求 `IStreamingSpeakerService` + AS-Norm 背景库 + `speaker-registry-v1` 目录库）。未知说话人一律 **Fail-Closed Reject**（不设 Guest 槽，不触发 ASR/LLM，发出脱敏 `SpeakerRejected` 事件）；Top-1/Top-2 间距不足 `CompetitorMargin` 或长句前后半段（H1/H2）识别为不同注册用户时，拒绝并报告 `AmbiguousSpeakerConflict`。
  - 同时启用打断时自动开启 `VoiceBox.Dtd.RenderAware` 的目标说话人条件 DTD，采用固定的**双轨混合打断策略（Dual-Track Hybrid）**：
    1. **快车道（当前活跃用户）**：每次进入 `Speaking` 前，`BargeInDataPlaneController.SetActiveSpeakerConditioning(activeUserId)` 动态将当前播报用户的归一化条件向量写入 `speaker_conditioned_dtd`；当前用户本人开口时，若命中 `SpeakerConditionedDtdTier.FastConfirm`，毫秒级直接停播并标记为当前用户。
    2. **1:N 接管通道（其他已注册用户）**：当其他已注册用户打断当前播报时，虽然条件 DTD 相对当前用户可能落入 `RejectImpostor`，但只要注册用户数 > 1 且通用 DTD 检出强近端/Interrupt，即回退到共享单车道 1:N `StreamingSpeakerLane` 完成身份识别；匹配到任意已注册用户即停播旧回合、切换 `ActiveUserChanged(old → new, BargeIn)` 并路由至新用户的独立会话槽。
    3. 播放期间发生按用户切换 TTS 音色/语速时，`SpeechPlaybackCoordinator` 自动触发回调清空 `SpeakerCompetitorBank` 回声竞争原型，防止旧音色原型污染新播报。
- **旧 turn / epoch、其他候选窗口或只有历史 prior 的结果不得授权当前停播**。

当近端模块或 VAD 触发播放期打断确认并投递 `BargeInConfirmed` 到控制线程时，`TurnEngine` 执行**单步原子转移**（彻底取消跨回合的僵尸验证状态），严格遵循以下 7 步顺序：

1. **校验**：验证 `ConversationState == Speaking && TurnId == ownerTurnId`（声纹模式另核验候选已获 Match 且 `MatchedUserId` 存在于静态注册表）；校验不通过则立即 `Abort(lease)` 返回，绝不先提交近端采集再回滚。
2. **发布 `Heard`（EO-15）**：此时 `TurnState` 仍为 `Speaking`，入队 `BargeInStateChanged(Heard, source, diagnostics)`（不伴随 `StateChanged`）。
3. **唯一物理停播（EO-24）**：先执行 `SpeechPlaybackCoordinator.StopOwnedPlayback(ownerTurnId)`（原子校验 owner 并清理设备队列，区分 `Stopped` 与 `AlreadyStopped`），再调用 `ResponseCoordinator.Cancel(ownerTurnId)` 将旧回合移入 `Retiring` 槽。
4. **发布 `Accepted`（EO-12 / EO-13 / EO-24）**：入队携带已认证 `User` 的 `BargeInStateChanged(Accepted, reason, newUser)` 至单线程 FIFO `AssistantEventPublisher`。
5. **提交新 `TurnState` 并发布 `ActiveUserChanged` → `StateChanged(Speaking → Listening)`（EO-13 / EO-23 / EO-24）**：原子发布 `TurnState(Listening, newTurnId, IsPlaybackBargeIn: true, ActiveUserId: newUserId, SessionFocusUserId: newUserId)` 到 `TurnStateStore`；若焦点用户变化先入队 `ActiveUserChanged(old → new, BargeIn)`，随即入队 `StateChanged(Speaking → Listening)`。
6. **同步创建 `RecognitionSession` 与预滚段绑定（EO-21）**：在 `NearEnd.TryCommit` 前同步按 `AudioBuffer.Processed.GetBounds()` 校验/裁剪 `lease.InitialSegment` 并打开 `RecognitionSession`（若轨代际已切则降级为空段），随后启动云端会话，会话就绪后在 `RecognitionSession._previewLock` 内 `OpenPreview()`，确保任何 `UserSpeaking` 严格晚于已入 FIFO 队列的 `Accepted`。
7. **提交近端采集并清空候选**：在 `TurnStateStore` 与 `RecognitionSession` 均就绪后，提交 `NearEndCoordinator.TryCommit(lease, newTurnId, ...)`（同步感知 Step 6 降级并在需要时 rebase 至新流末端，保证直喂段严格落在初始段之后），并原子清空 `SpeechCandidate` 避免 `Thinking → Speaking` 遗留候选泄漏。

停播发生在端点与 ASR 整句文本之前；端点后 ASR 识别完成时：
- 若 `IsPlaybackBargeIn == true`，直接执行文本有效性检查（`AsrTextNormalizer.IsMeaningfulPlaybackBargeInText` 与 `PlaybackTextEchoGuard.Match`）：有效则发布 `UserSpoke` 进入 `Thinking → GenerateResponse`；为空、语气词或播放回声文本则直接完成回合回到 `Idle`，不再发射第二次 `BargeInStateChanged`。
- 若 ASR 启动失败（`RecognitionFailed`），确定性转回 `Idle`、停止近端采集与冷却、重开输入门，且在非连续对话 + 唤醒模式下调用 `WakeupSessionGate.ReturnToWakeWord()` 发布 `WakeModeChanged(→WaitingForWakeWord)`。

---

## 5. Capability Module 扩展协议

模块不是控制面的子类，也不直接写 `TurnStateStore`：

```text
Module observation / async completion
        -> compact ControlMessage (ControlMailbox)
        -> ControlLoop (dedicated OS thread)
        -> TurnEngine + TurnStateMachine (single TurnStateStore writer)
        -> direct typed module call / AssistantEventPublisher
        -> optional ControlVerdict completion receipt to awaiting producer
```

1. 每个能力模块唯一拥有自身的 session、worker、queue、buffer 与算法状态；这些私有状态不进入 `TurnState`。
2. 实时输入型模块把音频侧判定归一化为 0-allocation `ControlMessage`，经 `ControlMailbox.TryEnqueueCritical` 非阻塞入队；异步执行型模块通过 `ControlMailbox.EnqueueAsync` 投递带 `TurnId` 的完成/失败消息并按需 `await ControlVerdict`（例如获取 `StateChanged(→Speaking)` 的精确 `PublicationSequence`）。
3. 音频/高吞吐媒体数据流经专用类型化管线直通模块，绝不绕行 `ControlMailbox`。
4. 非状态型流式公开事件（`ResponseTextDelta`、`UserSpeaking`）由所属模块直接交给 `AssistantEventPublisher`，严禁模块直接调用用户事件订阅者，也严禁流式事件反向修改 `TurnState`。
5. 模块之间需要反向通知时采用窄只读视图（如 `ITurnStateView`）或构造期注入的回调委托，不制造无多态价值的单实现内部微接口，也不引入循环依赖。
6. 工具与 MCP 属于会话实现的内部扩展，不属于 Assistant 能力模块；会话输出 DTO 与 MCP DTO 永不进入 Assistant 控制面。

---

## 6. 控制面与数据面路由

| 数据 / 事件 | 所属路径 | 是否经过 `ControlMailbox` / `TurnEngine` |
|---|---|:---:|
| PCM、render reference、DNR/AEC/DTD frame、resampler 输出 | `AudioFrontend` / `AudioPipelines` 的直接 typed pipeline | 否 |
| VAD / KWS / Speaker / Barge-in 内部连续证据与候选缓冲 | 各模块私有状态 | 否 |
| Speech boundary、唤醒检出/超时、单讲声纹结果、打断确认 | 0-allocation `ControlMessage` → `ControlMailbox`（Critical 有界通道） | 是 |
| ASR session 音频 Feed、LLM delta、TTS PCM、playback queue | 零拷贝 `AudioSegment` 单 `Channel<QueuedSegment>` / 直接 typed stream | 否 |
| Recognition / Response / Playback 完成、失败、取消、后台回复启动 | 带 `TurnId` 的 `ControlMessage` → `ControlMailbox`（Normal 配额通道） | 是 |
| 状态、wake mode、UserSpoke、BargeInStateChanged、ResponsePlayed 等状态型公开事件 | `TurnEngine` / `AssistantLifecycle` → `AssistantEventPublisher` | 是 |
| `ResponseTextDelta`、`UserSpeaking` 非状态型流式增量 | Module → `AssistantEventPublisher` | 否；不得反向修改 `TurnState` |
| telemetry / benchmark probe / AEC delay metrics | 专用轻量探针与采样器 | 否 |

---

## 7. 逻辑模块与目标目录

| 逻辑边界 | 目标目录 / 核心类型 | 说明 |
|---|---|---|
| `Public API` | `VoiceAssistant.cs`（含 `ActiveUser` / `RegisteredUsers` / `ActiveUserChanged` / `SpeakerRejected`）、`Api/Configuration/`（含 `VoiceAssistantUserOptions` / `VoiceAssistantWakeupOptions`）、`Api/Events/`（含 `ActiveUserChangedEventArgs`、`SpeakerRejectedEventArgs`）、`Api/Users/`（`AssistantUserProfile`、`AssistantUserIdentity`、`ActiveUserChangeReason`、`SpeakerRejectionReason`、`SpeakerRejectionStage`）、`Api/Playback/`、`Api/State/` | 唯一公开门面、全部公开配置/用户档案/事件/状态/主动播报模型 |
| `Composition` | `Composition/Builder/VoiceAssistantBuilder.cs`（含 `UseConversation(IConversationSessionFactory)`）、`Composition/Configuration/`（`VoiceAssistantValidator`、`VoiceAssistantOptionsCloner`、`AssistantTuning`）、`Composition/Wiring/AssistantRuntimeFactory.cs`、`Composition/Exceptions/AssistantCompositionException.cs` | 顺序无关的类型化 Builder、构建期校验（含 `VBX-COMP-020`）、公开配置深拷贝冻结、内部调优聚合与一次性装配 |
| `Kernel` | `Kernel/`：`TurnStateMachine`、`TurnState`（含 `ActiveUserId` / `AuthSource` / `SessionFocusUserId`）、`TurnOnceFlags`、`TurnAuthorizationStatus`、`TurnUserAuthSource`、`BargeInDecisionDiagnostics`、`AssistantFailure` | 零外部依赖的纯静态状态转移核与不可变状态值模型 |
| `Runtime / Control` | `Runtime/Control/`：`ControlMailbox`、`ControlLoop`、`ControlMessage`、`TurnStateStore`、`ITurnStateView`、`TurnEngine`（含 `ListeningTurnFlow` / `BargeInTurnFlow` / `ResponseTurnFlow` 与 `TurnSlots` `Active/Retiring`）、`VadSpeakerGate`、`VadSpeakerGateHost`、`InputGate` | 双通道控制邮箱、单消费者控制引擎与单讲/VAD 1:N 声纹门控 |
| `Runtime / Users` | `Runtime/Users/UserSlotManager` | 多用户槽唯一所有者：管理默认用户槽与静态注册用户槽的惰性激活、LRU 休眠淘汰（`MaxCachedSlots` / `SlotIdleTimeout`）、借用/自有会话生命周期、按用户 TTS 参数解析与隐私后台待播盒（`PendingBackgroundInbox`） |
| `Runtime / Lifecycle` | `Runtime/Lifecycle/`：`AssistantLifecycle`、`AssistantTaskSupervisor` | 统一生命周期状态机、运行取消作用域、事件订阅、唯一故障闩锁、固定拓扑启停回滚与后台任务监管 |
| `Runtime / Pipelines` | `Runtime/Pipelines/`：`CaptureConversationPipeline`、`RenderReferencePipeline`、`SpeakerCapturePipeline` | 采集、声纹与双讲实时帧处理管线 |
| `Runtime / Publications` | `Runtime/Publications/`：`AssistantEventPublisher` | 单专用线程 FIFO 有序发布边界（含 `DrainAsync`、`WaitUntilDeliveredAsync` 与订阅者异常隔离） |
| `Realtime` | `Realtime/Routing/AudioFrameRouter.cs`、`Realtime/Buffering/AudioBuffer.cs`、`Realtime/Buffering/AudioBufferCapacityCalculator.cs` | 单点写入的共享音频帧路由器与处理后采集轨道缓冲容器（封装 `VoiceBox.Core` 的 `AudioTrack` / `AudioTrackReader` / `AudioSegment`），由 Wakeup、CapturePipeline、BargeInDetector、NearEndTimeline、RecognitionSession 共享只读坐标消费 |
| `Modules / AudioFrontend` | `Modules/AudioFrontend/`：`DuplexAssistantAudioFrontend`、`SplitAssistantAudioFrontend`、`AudioRecordInputAdapter`、`AudioPlayOutputAdapter`、`AssistantAudioFormat`、`SpeakerCaptureDescriptor`（internal）、`SpeakerCaptureFrame`（internal）、`SpeakerCaptureFrameFactory`（internal） | 纯叶音频前端：统一双工/分离音频输入输出与身份采点描述符 |
| `Modules / TurnBoundary` | `Modules/TurnBoundary/`：`SpeechBoundaryIngress` | 直接订阅 `IVoiceActivityDetectionService`（`VadSpeechEventArgs` 携带 `AudioSegment` 坐标）的零拷贝语音边界入口 |
| `Modules / Recognition` | `Modules/Recognition/`：`RecognitionPipeline`、`RecognitionSession`（无锁 `Channel<QueuedSegment>` + `AudioTrackReader.TryReadExact` 按段读轨 + 单写者热缓存快照 + `_previewLock` + 统一终态机）、`AsrTextNormalizer` | 直接消费 `IStreamingAsrService` 的流式识别引擎 |
| `Modules / Response` | `Modules/Response/`：`ResponseCoordinator`、`ConversationResponseAdapter`（单类型单文件）、`ConversationBackgroundBridge` | 前台/后台会话流消费与播放编排 |
| `Modules / Playback` | `Modules/Playback/`：`SpeechPlaybackCoordinator`、`BoundedPlaybackQueue`、`TtsPlaybackPump`、`PrerollGate`、`BoundedPlaybackWriter`、`PlaybackDrainWaiter`、`PlaybackStartupGuard`、`SentenceSplitter`、`TtsTextSanitizer` | 纯叶播放引擎：直接消费 `IStreamingTtsService`，自持单 `AudioResampleService`，支持 owner-scoped 停播与压低增益 |
| `Modules / Wakeup` | `Modules/Wakeup/`：`WakeupSessionGate`、`WakeupDetectorAdapter`（独立门控标志无跨锁嵌套）、`WakeupPreRollTimeline`、`WakeupSpeakerAuthorization`、`WakeupModeState` | 唤醒门控、预滚切片与唤醒声纹授权 |
| `Modules / Speaker` | `Modules/Speaker/`：`SpeakerVerifier`（1:N 开放集单车道提取 + 向量化 N 用户打分）、`Models/SpeakerTuning`、`Models/SpeakerProfile` / `EnrolledSpeakerRecord`、`Streaming/StreamingSpeakerLane`（专用单线程 80/120ms 真因果单流/播放期 `batch=2` 双流 ONNX 车道 + `(StreamEpoch, ResetGen)` 栅栏）、`Streaming/StreamingFrameRing`、`Streaming/SpeakerIntervalPooler`、`Buffering/NearEndQualityRing`、`Policies/SpeakerDecisionPolicy`（统一阈值校验 + 静态纯决策核：Top-1/Top-2 `CompetitorMargin` 门、300–400ms 高置信早停、≥800ms 0%-重叠 H1/H2 跨人一致性校验、离线注册确认与跨用户声纹碰撞检测）、`Policies/SpeakerScorer` / `SpeakerAsNormCohort`（纯 AS-Norm Z-score 打分、背景库 fail-closed 绑定与双讲向量正交去回声）、`State/SpeakerCompetitorBank`、`State/RecentSpeakerMatchState`（防粘滞最近匹配用户先验）、`Profiles/SpeakerRegistryStore`（`speaker-registry-v1` 目录式原子 JSON 索引）与 `Profiles/SpeakerProfileStore`（`speaker-profile-v4` format 9 单用户原型文件） | 纯叶原生真因果流式在线 1:N 声纹验证引擎（强制 `IStreamingSpeakerService` + AS-Norm，无滑动窗口与余弦回退），零依赖 `Runtime` 与其他业务模块 |
| `Modules / BargeIn` | `Modules/BargeIn/`：`NearEndCoordinator`（唯一状态锁 + 5 协作体：`NearEndTimeline`、`NearEndCaptureState`、`NearEndConfirmationJournal`、`PlaybackDuckingPolicy`、`NearEndSpeakerCandidate` + `Acoustic/SpeakerNearEndTrigger`）、`Models/BargeInTuning`、`Models/BargeInRuntimeOptions`（冻结运行时配置）、`PlaybackDuckingExecutor`、`SpeechCandidateOwner`、`BargeInDetector`、`BargeInDecisionJournal`、`PlaybackTextEchoGuard`；`RenderAware/`（`RenderAwarePlaybackBargeInDetector`、`Models/RenderAlignmentTuning`、`CompositeRenderDelayEstimator`、`Timeline/` 5 个 DTD 对齐与重采样组件、`RuntimeEchoProfile`、`RenderAwareDtdEvidencePolicy`、`AcousticPathChangeGuard`、`RenderAwareDetectorMetrics`、`DspHopMath`） | 完整自包含的双讲检测、近端采集与回声守卫模块 |
| `Diagnostics` | `Diagnostics/`：`VoiceAssistantBenchmarkProbe`、`AecMetricsSampler` | 轻量评测探针与 AEC 延迟指标采样（`RecognitionAudioRecordingService` 归属 Demo） |
| `SpeakerEnrollment` | `src/Assistant/VoiceBox.Assistant.SpeakerEnrollment/` | 独立声纹注册程序集，通过 `InternalsVisibleTo` 复用 `VoiceBox.Assistant` 内部声纹采点、策略与 profile 存储，同时保持 `VoiceBox.Assistant` 对外公开 API 仅收敛于 `Api/*` 与 Builder |
| `Conversation/*` | `VoiceBox.Assistant.Conversation.Abstractions`、`Conversation`、`Conversation.Mcp` | 会话抽象、默认 LLM/工具会话与 MCP 适配器 |

### 7.1 程序集与依赖边界

`VoiceBox.Assistant` 保持单一程序集，依赖边界由编译引用与 `ArchitectureBoundaryTests` 锁定：

- `VoiceBox.Assistant` **不引用** `VoiceBox.Assistant.Conversation`、`VoiceBox.Assistant.Conversation.Mcp`、`VoiceBox.Apm.WebRtc`、`VoiceBox.Assistant.SpeakerEnrollment`、`Microsoft.Extensions.Hosting.Abstractions` 或 `Microsoft.Extensions.Options`；
- `VoiceBox.Assistant` 对外仅暴露 `VoiceAssistant`、`VoiceAssistantBuilder`、`AssistantCompositionException` 及 `Api/*`（唯一顶层配置命名空间 `Api/Configuration`，零 `internal` 成员，不设并行顶层 `Configuration/` 目录）；模块私有调优参数以不可变 `internal sealed record`（`*Tuning`）归属对应模块 `Models/`；
- `VoiceBox.Assistant.SpeakerEnrollment` 独立分包并通过 `InternalsVisibleTo` 复用 `Modules/AudioFrontend` 与 `Modules/Speaker` 内部实现，避免为注册工具污染 `VoiceBox.Assistant` 的公开 API 基线；
- `IAudioServiceManager` 与 `IServiceProvider` **禁止出现在 `VoiceBox.Assistant` 的任何位置**；
- `Kernel`（`TurnStateMachine` 纯核）不依赖线程、Task、CTS、I/O、Provider、日志、配置或任何 `Runtime`/`Modules`/`Composition`/`Realtime`/`Diagnostics` 类型；
- `Modules/AudioFrontend`、`Modules/Speaker`、`Modules/Playback` 均为严格校验的纯叶模块（零 `Runtime` 依赖、零跨模块反向依赖），`Realtime` 零依赖 `Modules/BargeIn/RenderAware` 与 `Composition`，全部 `Modules/*` 与 `Runtime/*` 零依赖 `Composition`；
- `VoiceBox.Assistant` 只引用 `VoiceBox.Assistant.Conversation.Abstractions`（仅 BCL）；`Conversation` 依赖 `Abstractions` + `Core`；`Conversation.Mcp` 只依赖 `Abstractions` + MCP SDK。

```text
Composition ──▶ Runtime ──▶ TurnStateMachine (pure)
     │            │
     │            ├──▶ Modules (leaf capabilities) ──▶ Shared (AudioTrack / AudioBuffer / ITurnStateView)
     │            └──▶ Diagnostics
     └──▶ Modules / Providers

SpeakerEnrollment ──▶ VoiceBox.Assistant (Api/* + internal Speaker/AudioFrontend via IVT)
VoiceBox.Assistant ──▶ Conversation.Abstractions (BCL only)
Conversation ──▶ Conversation.Abstractions + Core
Conversation.Mcp ──▶ Conversation.Abstractions + ModelContextProtocol.*
```

### 7.2 源文件组织约定

- 遵循 `AGENTS.md`：建议“一个类一个文件”且文件名与类名一致；封闭记录或仅归属于单一外部类的私有辅助结构可嵌套于宿主类内；
- 按模块组织目录，模块内仅在确实存在对应职责时建子目录（不为空对称或单个 5 行微文件建目录）；
- 不为单一实现创建无多态价值且不承担反依赖隔离作用的内部接口。

---

## 8. 依赖规则

1. `TurnStateMachine` 不引用音频设备、ASR、LLM、TTS、logging、文件系统、具体 DTD、`Runtime`、`Modules`、`Composition` 或 `Diagnostics`。
2. `TurnStateMachine` 不启动任务、创建线程、持有 CTS、读取墙钟或接收可执行委托。
3. `Runtime` 不引用具体外部 provider 实现，也不反向依赖 `VoiceAssistantBuilder`。
4. RenderAware / WebRTC 具体类型只存在于 `Modules/BargeIn/RenderAware` 与外部集成边界。
5. `IAudioServiceManager` 与 `IServiceProvider` 严禁出现在 `VoiceBox.Assistant` 任何位置。
6. 对外事件只由 `AssistantEventPublisher` 在单一专用发布线程发出，模块严禁直接调用用户订阅者。
7. 配置在 `VoiceAssistantBuilder.Build()` 时冻结快照，运行期不受外部后续修改影响。
8. `Response` 只依赖 `IConversationSession`、播放与事件发布，不感知底层 LLM、工具或数据库；`VoiceBox.Assistant` 不引用 `ModelContextProtocol.*`。
9. 能力模块之间不通过互相持有具体控制器形成环状依赖；`Modules/Speaker` 保持纯叶模块（零依赖 `Runtime/TurnBoundary`）；`Modules/Playback` 通过构造注入委托向外通知首帧与调度文本。
10. `VoiceAssistantBuilder` 与 `AssistantRuntimeFactory` 仅用于构建期校验与一次性装配，不提供 `Get<T>()` 或运行时重装配。

---

## 9. 并发与所有权

1. 生命周期状态（`Created / Starting / Running / Stopping / Stopped / Faulted / Disposed`）由 `AssistantLifecycle` 单一写入；对话状态（`Idle / Listening / Recognizing / Thinking / Speaking`）由 `TurnEngine` 通过 `TurnStateStore` 单一写入。
2. 音频热路径不执行 `await`、monitor 阻塞、文件/网络 I/O、日志或用户回调，不使用通用 MediatR / EventBus。
3. 每个 Turn 的异步资源由 `Active / Retiring` 双槽与所属模块清晰托管；创建资源的组件负责释放，禁止多处重复 `Dispose`。
4. 所有后台任务均登记到 `AssistantTaskSupervisor`，禁止未监管的 fire-and-forget。
5. 外部注入的服务与会话默认为 `Borrowed`（不 `Dispose`）；Assistant 内部创建的适配器、会话、缓冲、检测器与 worker 为 `AssistantOwned`（最多 `Dispose` 一次）。
6. 模块按拓扑序启动、按逆序停止与回滚；同一双工实例按引用身份去重，启停恰好一次。

### 9.1 `ControlMailbox`（双通道有界控制邮箱）

控制入口采用**双逻辑通道 + 单同步门锁 `_gate` + 单专用非音频消费线程（`voicebox-assistant-control-loop`）**：

- **Critical 通道（音频回调专用）**：稳态 0-allocation 的有界 `Queue<CriticalItem>`（独立容量 **`CriticalCapacity = 64`**，由极短叶级 `_gate` 保护）。若已触发 Stop barrier 或已终止直接返回 `false`；若队满记录 `VBX-CTRL-001` terminal fault 并唤醒消费者，严禁静默丢弃。
- **Normal + Lifecycle 通道（非实时异步完成与生命周期屏障）**：有界 `Queue<NormalItem>`，通过独立配额信号量 `SemaphoreSlim` 严格限定为 **`CompletionCapacity = 24` 完成槽** 并为生命周期屏障预留独立槽位。`NormalItem` 携带 `TaskCompletionSource<ControlVerdict>` 完成回执（`Accepted / StateChanged / PublicationSequence`），支撑 EO-08 等确定性等待；若异步生产者拿到配额后发现已过 barrier，立即归还配额并返回 `ControlVerdict.Rejected`（不升级为致命故障）。
- **单通道严格 FIFO，零跨通道重排开销**：音频侧与线程池异步完成本身属于显式无序对（UO-01），单通道内原生保证严格 FIFO，且每次消费最多批处理 16 条 Critical 项后穿插 Normal 项，防止异步完成饥饿。
- **Stop / Dispose Barrier**：在 Normal 通道写入 `Barrier` 哨兵并置位 `_barrierLatched`；消费者消费到哨兵时先排空 Critical 通道中所有 pre-barrier 条目再完成 barrier 回执，随后停机。
- **Terminal Fault 收敛（EO-16）**：闩锁 `_terminalFault` 并唤醒消费者；消费者在每次当前决策完整提交后的循环顶部检查并收敛故障，确保 `Faulted ≺ StateChanged(→Stopped)`。
- **Benchmark 观测**：`ControlMailbox` 原生维护原子 `_pendingInterruptionAdmissions` 计数，实现 `IInterruptionAdmissionProgressView`。

实时性能预算（160 / 256 / 320 samples 回调）：

1. 音频生产者入队路径稳态 0 allocation、仅持极短内存叶锁；
2. `enqueue accepted → control dispatch` 的 p99 ≤ 1 个对应 capture callback period，最大值 ≤ 2 个 period；
3. `capacity-1`、`capacity`、`capacity+1`、Stop barrier 与 fatal 并发到达均有确定性回归测试。

### 9.2 锁顺序（4 级无环锁序）

实时数据面严禁获取生命周期锁；任何路径获取多把锁时必须严格从外到内，严禁反向嵌套；严禁持锁调用 `await`、用户委托或日志 I/O：

> **无锁共享音频环（不参与锁序）**：`AudioTrack` 采用 **Wait-Free SWMR Seqlock**（单写者递增 `_writeSeq` + 内存屏障 + 读侧序列重试），无锁竞争、不阻塞写者且不嵌套于任何业务锁顺序中。

1. **Level 1 — 生命周期锁**：`AssistantLifecycle._lock`（仅 `StartAsync` / `StopAsync` / `Dispose` / 故障收敛获取）。
2. **Level 2 — 近端顺序操作门**（三门互斥，互不嵌套）：
   - `NearEndCoordinator._feedGate`（串行化近端 ASR 补喂、直喂与 pending 激活）
   - `SpeakerNearEndTrigger._evalGate`（串行化声纹评估，严禁嵌套于 `_feedGate`）
   - `PlaybackDuckingExecutor._playbackGate`（在释放全部近端状态锁与 `_feedGate` 后获取，随后可进入 Level 3 `SpeechPlaybackCoordinator._gate`）
3. **Level 3 — 模块私有短锁**（纯内存快速读写，互不交叉）：
   - `NearEndCoordinator._stateLock`：近端复合状态（Timeline / CaptureState / ConfirmationJournal / Ducking / Trigger）的唯一私有状态锁；所有外部端口调用、定时器释放与 CTS 取消均经栈上值类型 intent 移出锁外执行，并在锁外使用 `(StreamEpoch, Generation)` 复核。
   - `RecognitionPipeline._lock` → `RecognitionSession._previewLock`：会话传输采用有界单 `Channel<QueuedSegment>(256)` + `AudioTrackReader` 无锁按坐标读轨 + 原子在途写入 quiescence，音频线程零锁零分配写入；`_previewLock` 仅同步 `OpenPreview` / `TryPublishPreview` / 终态关闭，确保 EO-20 与 EO-21。
   - `SpeechPlaybackCoordinator._gate`：保护逻辑播报队列、owner 停播屏障与增益设置。
   - `WakeupSessionGate._lock`：与 `WakeupDetectorAdapter._stateLock` 完全解耦（互不嵌套）；detector provider 在独立串行门内且在所有状态锁外调用。
   - `StreamingSpeakerLane`（内部固定锁序 `_lifecycleLock → _ingressLock → _ringLock → _signalLock`）与 `NearEndQualityRing`：音频/质量帧入环为轻量短锁，ONNX 因果推理、区间池化与 AS-Norm 打分全部在锁外由专用单工作线程（`voicebox-speaker-stream-lane`）或调用侧完成，不阻塞双讲音频回调线程。
   - `RenderAwarePlaybackBargeInDetector._sync`：保持单锁序列化整帧 DTD 推流与快照读取，保障逐帧确定性。
   - `TurnStateStore._changeLock`：仅用于原子发布快照并唤醒变更等待者。
   - `UserSlotManager`（`_lifecycleLock` → 槽级 `ActivationGate` → `BridgeLock` / `_inboxLock`）：均位于非音频热路径的异步响应与生命周期层，单向获取、严禁反向进入 Level 1~2 锁，通过作用域租约 `UserSlotLease` 与单飞驱逐确保活跃回合安全。
4. **Level 4 — 发布边界叶锁**：`AssistantEventPublisher._queueLock` / `_progressLock`（允许在 `RecognitionSession._previewLock` 内非阻塞入队以保障 EO-20，零反向回调）。

### 9.3 单步原子提交与状态先发布原则

控制线程处理每一条 `ControlMessage` 时遵循直观、线性的单步提交顺序：

1. **前置校验**：通过 `TurnStateMachine` 校验当前 `TurnState`（含 `TurnId` 与 `TurnOnceFlags`）；非法或过时消息直接返回 `ControlVerdict.Rejected`。
2. **先置副作用与前序事件**：需要保持在状态变更之前的动作（如播放期打断的 `Heard` 事件、owner-scoped `StopPlayback` → `CancelResponse`、`Accepted` 入队，或 `UserSpoke` 入队）按因果顺序先执行。
3. **发布不可变 `TurnState`**：经 `TurnStateStore.Publish(next)` 原子更新公开快照，并入队 `StateChanged` 事件。
4. **启动后置操作**：基于已公开的新 `TurnState` 启动后置协作（如提交 `NearEndCapture`、启动 `PrepareRecognition` / `OpenPreview` / `ResponseRunner`），确保数据面回调观察到的始终是已提交的新状态。
5. **完成回执**：将 `ControlVerdict(Accepted, StateChanged, PublicationSequence)` 回传给等待的生产者。

---

## 10. 有序发布边界

状态型公开事件与非状态型流式事件（`ResponseTextDelta`、`UserSpeaking`）统一汇入 **`AssistantEventPublisher`** 的单一 FIFO 队列，由唯一专用发布线程（`voicebox-assistant-events`）按 `PublicationSequence` 严格顺序派发给订阅者。

### 10.1 释放规则

- **R1 单一边界与惰性线程**：唯一专用发布线程按 FIFO 顺序调用用户委托，逐订阅者 `try/catch` + 日志隔离，同一 `sender`（`VoiceAssistant`）。发布线程在 `StartAsync` 时启动；未启动即 `Dispose` 不创建 OS 线程。
- **R2 严格 FIFO 与精确等待**：在单 `_queueLock` 内原子取号入队，零乱序空洞；提供 `WaitUntilDeliveredAsync(seq)` 与 `DrainAsync()`。
- **R3 发布线程故障收敛**：发布线程发生不可恢复故障时置位故障闩锁并上报 `ControlMailbox.TryTerminate` 触发全局收敛。
- **R4 Stop barrier 与 drain**：Stop barrier 后不再接受新业务事件；已入队事件经 `DrainAsync()` 排空后，`StateChanged(→Stopped)` 以最大序号最后发布。
- **R5 取消语义**：turn 取消或 fault 时未入队的流式事件直接丢弃，已入队事件照常释放。
- **R6 订阅者隔离**：订阅者阻塞仅延迟后续发布，不阻塞音频线程、控制线程或响应任务线程。
- **R7 首可见增量栅栏**：`StateChanged(→Speaking)` 是唯一由流内容触发的状态转移。`ResponseCoordinator` 提交 `ResponseSpeakable` 并 `await _events.WaitUntilDeliveredAsync(verdict.PublicationSequence)` 后，才释放本轮首个 visible `ResponseTextDelta` 与 TTS 喂送；每轮最多栅栏一次，后续增量零额外等待。
- **R8 栅栏唯一性**：除 EO-08 外，流式事件不得触发状态转移。

### 10.2 事件顺序约束（EO-01 ~ EO-25）

下表为对外可观察的保证顺序（`≺` 表示对订阅者可见的严格先后），均由自动化 Golden Trace 固化：

| ID | 状态 | 约束（前者 ≺ 后者） | 保持机制 |
|---|:---:|---|---|
| EO-01 | 保留 | 启动路径 `StateChanged(→Idle)` ≺ `WakeModeChanged(→WaitingForWakeWord)` | `AssistantLifecycle.StartAsync` 同序发布 |
| EO-02 | 保留 | 同一唤醒判定内 `WakeModeChanged` ≺ `WakeupDetected` | `TurnEngine` 同次分派按序入队 |
| EO-03 | 保留 | 初始唤醒链 `WakeupDetected` ≺ 后续 `StateChanged(→Listening)` | Critical 通道 FIFO |
| EO-04 | 保留 | `StateChanged(→Listening)` ≺ `StateChanged(→Recognizing)`（仅非打断常规回合发布 Recognizing） | `TurnState.IsPlaybackBargeIn` 显式区分 + 控制通道 FIFO |
| EO-05 | 保留 | `StateChanged(→Recognizing)` ≺ `UserSpoke` | 控制通道 FIFO |
| EO-06 | 保留 | `UserSpoke` ≺ `StateChanged(→Thinking)` | `TurnEngine` 同次转移按序入队 |
| EO-07 | 保留 | `StateChanged(→Thinking)` ≺ 本 turn 首个 `ResponseTextDelta`（含 thinking） | `Thinking` 先入队后才调度 `ResponseRunner` |
| EO-08 | 保留 | `StateChanged(→Speaking)` ≺ 本 turn 首个 visible `ResponseTextDelta` | 首可见增量栅栏（R7 + `ControlVerdict.PublicationSequence`） |
| EO-09 | 保留 | `ResponseTextDelta` 流内 FIFO；thinking / visible 交错顺序与会话流一致 | 单 producer FIFO 入队 |
| EO-10 | 保留 | `ResponseGenerated` ≺ `ResponsePlayed` | Normal 通道 FIFO |
| EO-11 | 保留 | `ResponsePlayed` ≺ `StateChanged(→Idle)` | `TurnEngine` 同次转移按序入队 |
| EO-12 | 保留 | `BargeInStateChanged(Heard)` ≺ `BargeInStateChanged(Accepted)`（`Accepted` 在端点与 ASR 文本前发布，reason 为 `audio-confirmed` 或 `speaker-match`；整句 ASR 为空/填充词/回声文本时不发布第二事件，直接无回复回到 `Idle`） | `BargeInTurnFlow` 单步原子转移 + ASR 后基于 `IsPlaybackBargeIn` 过滤 |
| EO-13 | 保留 | `BargeInStateChanged(Accepted)` ≺ `StateChanged(old→Listening)`（条件：`old≠Listening`） | `BargeInTurnFlow` 同次单步按序入队 |
| **EO-14** | **已退役** | ~~`BargeInStateChanged(Rejected)` ≺ 恢复状态 ≺ `WakeModeChanged`~~ | 播放期打断已在授权时刻即时接受，运行期不再发射 Rejected 阶段（`BargeInStage` 仅包含 `Heard` / `Accepted`）。ASR 启动失败确定性执行 `Listening → Idle`、停止近端采集与冷却、重开输入门并在非连续对话唤醒模式下发布 `WakeModeChanged(→WaitingForWakeWord)` |
| EO-15 | 保留 | `Heard` 发布时刻不伴随 `StateChanged`（状态仍为 `Speaking`） | `BargeInTurnFlow` 先入队 `Heard`，后更新状态至 `Listening` |
| EO-16 | 保留 | `Faulted` ≺ `StateChanged(→Stopped)` | `ControlMailbox` terminal fault 收敛先于 Stop barrier 排空；`Stopped` 序号最大 |
| EO-17 | 保留 | 启动 `StateChanged(→Idle)` ≺ 任何 turn 事件；停止时 `StateChanged(→Stopped)` 是最后一个业务事件 | `AssistantLifecycle` Start / Stop barrier + R4 |
| EO-18 | 保留 | 每 turn exactly-once：`UserSpoke` / `ResponseGenerated` / `ResponsePlayed` ≤ 1；`Heard` / `Accepted` ≤ 1；`StateChanged` 无 `From == To` | `TurnStateMachine` + `TurnOnceFlags` 幂等位 + 单 FIFO 队列 |
| EO-19 | 保留 | 全部事件 `sender` 为同一 `VoiceAssistant` 实例 | R1 |
| EO-20 | 保留 | 同一回合内所有 `UserSpeaking` 严格先于 `UserSpoke`（流内 FIFO；final-only 模式 0 次 `UserSpeaking`） | `RecognitionSession._previewLock` 内预览入队与 `BeginFinish()` 关预览严格互斥 |
| EO-21 | 保留 | 已接受打断回合的首条 `UserSpeaking` 严格晚于 `BargeInStateChanged(Accepted)` | `BargeInTurnFlow` 先入队 `Accepted`，会话就绪后才在 `RecognitionSession._previewLock` 内 `OpenPreview()` |
| EO-22 | 新增 | 全部回合作用域公开事件（`WakeupDetected`、`UserSpeaking`、`UserSpoke`、`BargeInStateChanged(Accepted)`、`ResponseTextDelta`、`ResponseGenerated`、`ResponsePlayed`）均携带不可变用户标识 `AssistantUserIdentity User` | `TurnState.ActiveUserId` + `UserSlotManager.ResolveSpeakerInfo` |
| EO-23 | 新增 | 同一激活/切换路径中，`ActiveUserChanged` 严格先于对应的 `UserSpoke`（及唤醒场景下的 `WakeupDetected`） | `TurnEngine` 在提交焦点切换时先入队 `ActiveUserChanged`，再入队后续回合事件 |
| EO-24 | 新增 | 播放期多用户打断顺序：`BargeInStateChanged(Heard)` ≺ 停播/取消旧响应 ≺ `BargeInStateChanged(Accepted, newUser)` ≺ `ActiveUserChanged(old→new, BargeIn)` ≺ `StateChanged(Speaking→Listening)` ≺ `UserSpoke(newUser)` | `BargeInTurnFlow` 7 步单步原子提交 |
| EO-25 | 新增 | 隐私后台消息门控：当 `DeferPrivateBackgroundMessages = true` 且 `BackgroundMessageSensitivity.Private` 消息所属用户非当前焦点（或处于待唤醒）时，消息暂存至该用户专属待播盒而不向其他用户播放；控制面 `TryStartBackgroundResponse` 原子校验焦点归属且绝不改写 `SessionFocusUserId`，待本人下次认证聚焦并回到 `Idle` 后按序排空播报 | `UserSlotManager.HandleBackgroundMessageAsync` + `BackgroundResponsePlayback` + `TurnStateMachine.TryStartBackgroundResponse` + `CompleteTurnState` 触发 `NotifyUserFocused` |

### 10.3 显式无序对

以下事件对属于跨线程并发交错，没有先后保证，测试时须归一化处理：

- **UO-01**：播放期音频线程事件（`Heard`、barge-in 相关 `StateChanged`）与响应线程事件（`ResponseTextDelta`、`ResponseGenerated`、`ResponsePlayed`）之间的交错；
- **UO-02**：stop / clear 等播放操作与文本事件的相对时刻；
- **UO-03**：取消或故障路径上“已发布事件集合”的截断点；
- **UO-04**：订阅者阻塞对生产者的反压差异（见 R6）。

---

## 11. 设计模式

| 模式 | 使用位置 |
|---|---|
| Facade | `VoiceAssistant` 对外唯一入口 |
| Typed Builder | `VoiceAssistantBuilder` 静态能力组合根 |
| Functional Core / Imperative Shell | `TurnStateMachine` + `TurnEngine`；`ProgressiveDecisionPolicy` + `SpeakerVerifier` |
| Actor / Single-Consumer Mailbox | `ControlMailbox` + `ControlLoop` 串行控制面 |
| Strategy | `INearEndTriggerStrategy`（Acoustic / Speaker 双模式触发）、`IAssistantAudioFrontend`（Duplex / Split） |
| Pipeline | AudioFrontend 采集/双讲路由、共享 `AudioBuffer`、`TtsPlaybackPump`、零拷贝坐标单 Channel `RecognitionSession` |
| Observer (FIFO) | `AssistantEventPublisher` 单线程有序事件发布 |
| Supervisor | `AssistantLifecycle` + `AssistantTaskSupervisor` |
| Anti-Corruption Layer | `ConversationResponseAdapter`（隔离 `IConversationSession` 协议）；`Conversation.Mcp`（隔离 MCP SDK DTO） |

**反模式红线**：不为模式而模式化——禁止每类一个微接口、禁止无多态的二次包装壳、禁止 20+ 参数手工装配构造器、禁止跨模块复制同构消息/返回值结构体、禁止高频帧进入控制队列。

---

## 12. 能力组合

### 12.1 最小能力集

完成一次自动语音问答需要下列 6 个显式能力角色：

| 能力角色 | 必需 | 适配来源 | 说明 |
|---|:---:|---|---|
| `AudioCapture` | 是 | `IAudioDuplexService` 或 `IAudioRecordService` | 提供有序采集帧及明确音频格式 |
| `AudioPlayback` | 是 | `IAudioDuplexService` 或 `IAudioPlayService` | 承接 TTS 音频、drain、clear 与播放状态 |
| `TurnBoundary` | 是 | `IVoiceActivityDetectionService` | 决定何时开始 / 结束语音 |
| `SpeechRecognition` | 是 | `IStreamingAsrService` | 独占消费 `StreamResultsAsync` 实时产出 `UserSpeaking`，端点经 `FinishSessionAsync` 出最终整句，弃用经 `CancelSessionAsync` 取消 |
| `Conversation` | 是 | `IConversationSession`（仅未开启声纹时）或 `IConversationSessionFactory`（开启声纹时强制） | 按用户槽生成回答并管理各自独立的对话状态 |
| `SpeechSynthesis` | 是 | `IStreamingTtsService` | 将可播报文本转换为播放音频 |

### 12.2 组合 Profile

| Profile | 组成 |
|---|---|
| `BasicDuplexQa` | Duplex + TurnBoundary + ASR + Conversation + TTS |
| `FullDuplexStack` | 上一行 + Wakeup + Speaker + Render-Aware Barge-in（评测锚定组合） |
| `BasicSplitAudioQa` | Record + Play + TurnBoundary + ASR + Conversation + TTS（不声明 render-aware 能力，不能装配 barge-in） |

### 12.3 类型化 Builder

```csharp
var assistant = VoiceAssistant.CreateBuilder()
    .UseLoggerFactory(loggerFactory) // 可选；未配置时不输出日志
    .UseOptions(options => { /* 配置公开 VoiceAssistantOptions（含 Users 与 Speaker） */ })
    .UseAudio(duplex)                // 或 .UseAudio(record, playback)
    .UseVad(vad)
    .UseAsr(asr)
    .UseTts(tts)
    .UseConversation(conversationFactory) // 开启声纹时强制传 Factory；未开启声纹时也可传 .UseConversation(session)
    .AddWakeup(wakeup)
    .AddSpeakerVerification(speaker)
    .AddBargeIn(acousticPathDelayEstimatorFactory)
    .AddAcousticMetrics(acousticMetricsSource) // 可选；供打断对齐读取延迟提示
    .Build();
```

组合规则：

- `UseAudio`、`UseVad`、`UseAsr`、`UseTts`、`UseConversation`（`IConversationSession` 与 `IConversationSessionFactory` 重载互斥）、`UseLoggerFactory`、`UseOptions` 均为显式单次注册，重复设置同一角色抛出 `AssistantCompositionException`；**`UseOptions` 与 `Add*` 方法可按任意顺序调用**，不再设置人为调用顺序陷阱；
- **多用户会话构建约束（`VBX-COMP-020`）**：开启 `AddSpeakerVerification` 时必须调用 `.UseConversation(IConversationSessionFactory)`，若使用单实例 `.UseConversation(session)` 在 `Build()` 阶段立即抛出 `AssistantCompositionException("VBX-COMP-020")`，防止多用户共享同一会话上下文导致串话；未开启声纹时保留 `.UseConversation(session)`（自动绑定默认用户槽，调用方借用生命周期）同时也支持 `.UseConversation(factory)`；
- `Api/Configuration/` 仅保留外部必需的公开配置项（`VoiceAssistantOptions`、`VoiceAssistantUserOptions`、`VoiceAssistantWakeupOptions`、`VoiceAssistantBargeInOptions`、`VoiceAssistantSpeakerOptions`、`VoiceAssistantSpeakerThresholds`）；是否启用唤醒、打断与在线多用户声纹验证分别由是否调用 `AddWakeup`、`AddBargeIn`、`AddSpeakerVerification` 决定（启用在线声纹验证时必须提供 `IStreamingSpeakerService` 与身份采点时间线，与打断同时开启时自动启用动态说话人条件 DTD）；
- 内部算法调优参数通过不可变 `AssistantTuning` / `BargeInTuning` / `RenderAlignmentTuning` / `SpeakerTuning` 记录归属对应模块与装配层，仅用于测试与离线评测通过 `UseTuning(...)` 覆写；
- `VoiceAssistantBuilder` 是唯一 composition root，不接收 `IServiceProvider`、`IAudioServiceManager` 或反射扫描结果；
- `Build()` 在订阅事件、创建后台任务或启动 provider 前同步完成全部选项范围校验、音频格式校验与能力依赖校验，随后一次性构造不可变运行期对象（中途异常按逆序清理）；
- 未装配的可选模块在运行期完全不存在（零订阅、零 task/CTS、零空 worker）。

### 12.4 构建期组合校验

1. 所有必填角色恰好注册一次（缺失 `VBX-COMP-001`、重复 `VBX-COMP-002`）；
2. `VoiceAssistantValidator` 验证公开选项与内部调优范围，以及启用在线声纹时的窗口几何；
3. 音频输入/输出声明非零采样率与声道数（`VBX-COMP-005`），分离模式下录音与播放格式一致（`VBX-COMP-006`）；
4. 可选模块依赖满足：
   - `Wakeup` 需要可定位处理采集时间线（`VBX-COMP-009`）；
   - `AddSpeakerVerification` 需要 `IStreamingSpeakerService` 实现（如 `VoiceBox.Speaker.Streaming`，缺失或不实现流式契约报 `VBX-COMP-004`）、identity capture tap 时间线（`VBX-COMP-013`）、`IConversationSessionFactory`（误传单实例 `UseConversation` 报 `VBX-COMP-020`），以及至少包含一位已启用兼容用户的目录式声纹注册表（`<RegistryDirectory>/registry.json` + `profiles/{userId}.speaker.v4.json`）；同时启用打断时自动挂载说话人条件 DTD 并校验其与声纹编码器及所有已注册用户条件向量的契约一致性（`VBX-COMP-014`）；
   - `BargeIn` 需要双工同步采集播放 + render reference + processed capture timeline（`VBX-COMP-008`）；
5. `UseAudio(record, playback)` 若传入同一双工实例，按引用身份自动走 `DuplexAssistantAudioFrontend`，绝不重复启动。

### 12.5 能力约束矩阵

| 模块 | Requires | Provides | 缺失时行为 |
|---|---|---|---|
| DNR / HPF | 上一 capture stage + 匹配音频格式 | 有序 `CaptureProcessorStage` | 构建失败，不绕过 |
| AEC | capture stage + `AudioPlayback` + `RenderReference` + 已知时钟关系 | 有序 `CaptureProcessorStage`、可选 diagnostics | 构建失败，不降级 |
| Wakeup | `AudioCapture` + `ProcessedCaptureTimeline`；`Confirmation.Enable` 时另需 `SpeakerEvidence` | `WakeupGate` | 身份确认开启时缺 Speaker 构建失败 |
| 在线 Speaker verification | `AddSpeakerVerification` + `IStreamingSpeakerService` + `SpeakerCaptureTimeline`（AEC/APM 后、独立 DNR 前）+ `speaker-registry-v1` / `speaker-profile-v4` + `IConversationSessionFactory` | 1:N `SpeakerEvidence`（及打断场景下的动态说话人条件 DTD 绑定） | 启用时为必需；关闭时不装配（走默认用户槽） |
| SingleTalk（逐句复核） | `AddSpeakerVerification` + `SpeakerEvidence` + `ProcessedCaptureTimeline` + `cleanNearEnd` bank | Listening 回合以 `PendingSpeaker` 打开，认证后绑定用户槽并解锁流式预览 | 缺依赖构建失败，不降级 |
| Render-aware Barge-in | `SimultaneousCapturePlayback` + `TurnBoundary` + `RenderReference` + `ProcessedCaptureTimeline` + DTD | `BargeIn` + diagnostics | 构建失败，不自动退化 |
| Conversation tools | 会话内部：`ConversationToolRuntime` + 本地/外部工具来源 | 工具增强会话输出 | 会话 Build 阶段失败；Assistant 不感知 |

### 12.6 Audio Frontend 边界

- `DuplexAssistantAudioFrontend` 适配 `IAudioDuplexService`，将 `ProcessedCaptureFrameReady`、`DuplexFrameCaptured` 封装提供给内部管线，并提供 `SpeakerCaptureDescriptor`（供在线验证与 `SpeakerEnrollment` 共享指纹）与统一启停；
- `SplitAssistantAudioFrontend` 适配 `IAudioRecordService` + `IAudioPlayService`，建立单调 sequence / source range，不声明 `RenderReference` 或身份采点时间线；先启播放后启录音（失败回滚），先停录音后停播放；
- 两者共享统一的输入/输出包装，消除重复内部类；AEC 延迟指标直接通过 `AecMetricsSampler` 消费 `VoiceBox.Core.Services.AcousticProcessing.AcousticProcessingMetrics`，仅在启用打断对齐的 `RenderReferencePipeline` 路径采样。

### 12.7 生命周期与所有权

- 固定拓扑启动顺序：`IConversationLifecycle`（若实现）→ `Speaker` → `Wakeup` → `BargeIn` → `AudioFrontend`，确保首帧身份采点与唤醒音频不丢失；停止与启动失败回滚严格按逆序执行；
- `StopAsync` 收敛全部后台任务与播放/采集工作，不 `Dispose` 外部借用 provider；`Dispose` 仅释放 `AssistantOwned` 资源且最多释放一次；未启动实例的 `Dispose` 不启动任何后台线程。

---

## 13. 会话契约、完成语义与后台输出

### 13.1 主接口

调用方通过 `IConversationSession` 接入一个业务会话：

```csharp
public interface IConversationSession : IAsyncDisposable
{
    string ConversationId { get; }
    IAsyncEnumerable<ConversationEvent> StreamAsync(
        ConversationRequest request,
        CancellationToken cancellationToken = default);
}
```

- `ConversationRequest` 包含调用方生成的 `RequestId`、本轮受信任说话人身份 `ConversationUser User`（含已校验的 `UserId`、`DisplayName`、`Role`、`IsAuthenticated` 与不可变 `Attributes`，默认 `ConversationUser.Default`）、可选触发元数据 `ConversationTurnMetadata`、本轮文字和可选的 `ConversationAudio` 快照。音频为本轮送入 ASR 的 Float32 PCM，携带采样率和声道数；纯文字输入时为 null。请求不包含 prompt、历史、模型参数或音频时间线。快照独立持有采样数据，可在请求完成后继续使用；Assistant 只保留活动轮次的音频，跨轮记忆和音频存储由会话实现负责。
- `IConversationSessionFactory` 负责按 `ConversationUser` 惰性创建并初始化每用户独立的 `IConversationSession`（例如 `UserConversationSessionFactory` 自动绑定 `BindUser(user.UserId)`、注入防 Prompt Injection 清洗的 `UserIdentityContextProvider` 到 `SystemStable` 保护 KV/Prefix Cache，并通过 `IConversationSnapshotStore` / `FileConversationSnapshotStore` 按 `userId` 原子持久化与恢复各自历史）。
- 强绑定防串户校验：启用 `BindUser(userId)` 的会话在 `StreamAsync` 入口对 `request.User.UserId` 执行 Fail-Fast 强校验，拒绝任何跨用户请求进入错误会话槽。
- 跨槽共享无状态工具：`ConversationToolsBuilder.AddTool(..., owned: false)` 与 `AddToolProvider(..., owned: false)` 允许多个用户会话安全借用同一无状态本地工具或 MCP Server Provider 而不重复启停或释放；`ConversationToolCall.User` 与 `ConversationToolApprovalContext.User` 始终传递可信的 `ConversationUser` 供权限与审批策略校验。
- `ConversationBackgroundMessage` 携带归属 `UserId` 与隐私级别 `BackgroundMessageSensitivity`（`Private` / `Public`，默认 `Private`），由 `UserSlotManager` 执行 EO-25 隐私门控。
- 一次正常请求输出零个或多个 `ConversationTextDelta` / `ConversationThinkingDelta`，随后恰好一个 `ConversationCompleted`，之后结束。
- `ConversationCompleted.Text` 等于本轮全部可见文字增量的顺序拼接，不含思考、工具参数或原始结果；空回复和仅思考也输出 `Completed("")`。
- 故障通过异步枚举异常传播，取消使用 `OperationCanceledException`；没有另一套 Failed/Cancelled DTO。
- 返回流按单次消费设计。实现必须在提前结束枚举或释放时清理未提交状态。
- `EndsTextSegment` 只表示一段可独立展示的文字结束；它不携带语音控制语义、回调或 TTS DTO。

`IConversationLifecycle` 与 `IConversationBackgroundOutput` 是可选能力。需要建立连接的会话实现前者；能产生请求结束之后结果的会话实现后者。普通业务会话不需要声明空通道。

### 13.2 Assistant 适配

`ConversationResponseAdapter` 是 Assistant 内唯一的会话消费者适配层：

1. 为每个 Assistant 回合生成新的 `RequestId`，并登记前台输出边界。
2. 唯一负责校验恰好一个 `Completed`，且最终文字与累积可见文字一致；缺失、重复或不一致都按会话协议故障处理，下游 `ResponseCoordinator` 不重复校验。
3. 首个可见增量仍经过 `StateChanged → Speaking` 首可见增量栅栏（R7）。
4. `EndsTextSegment` 映射为强制语音边界：Assistant 创建内部 `TaskCompletionSource`，TTS 管线先接受该完整片段再继续拉取上游；纯文字会话无需模拟 TTS。
5. 收到 `Completed` 通知控制面“生成完成”，不再提交历史（会话此前已完成提交）。
6. TTS 排空后才触发 `ResponsePlayed`；生成完成与播放完成仍是两个事件。

后台输出由独立的 `ConversationBackgroundBridge` 消费：

- 任务由 `AssistantTaskSupervisor` 跟踪，随运行令牌停止，并加入 `StopAsync` 的等待集合；
- 消息到达后先等待前台请求的输出边界，保证确认文本和相关公开事件顺序；
- 之后在 `Idle` 态开启后台回复回合（`BackgroundResponseStarted`），参与当前用户回合等待与打断规则；
- bridge 不写历史、不回调模型、不公开原始工具结果。

### 13.3 默认会话与工具

工具公共契约（`IConversationTool`、`IConversationToolProvider`、审批与工具 DTO）位于 `VoiceBox.Assistant.Conversation.Abstractions.Tools`，仅依赖 BCL。调用方可以只引用 Abstractions 实现自己的会话、本地工具、工具来源和审批策略。本地工具、工具来源和审批策略使用同一对 `ConversationToolCall` / `ConversationToolResult`。

`VoiceBox.Assistant.Conversation` 提供可选默认实现：

- `ConversationBuilder(IStreamingLlmService)` 组合默认文本会话；`UseTools(...)` 组合工具会话。`UseLoggerFactory(...)` 是可选的诊断出口，未配置时不输出日志。
- `ConversationToolsBuilder.AddTool(IConversationTool)` 注册进程内工具；`AddToolProvider` 注册外部来源。默认工具运行时把本地工具接入与外部来源相同的执行路径。
- `LlmConversationOptions` 保存 system prompt、历史轮数、响应 token 上限、thinking 开关以及 `Context`（token 预算与滚动摘要压缩配置）。提示词属于调用方，Assistant 不注入语音助手提示。
- `IConversationContextProvider` 每轮在构建模型请求前调用一次，返回带注入位置的 `ConversationContextFragment`：默认 `TurnEphemeral` 附加在本轮用户消息内以保护前缀缓存，`SystemStable` 附加在 system 消息末尾；两者均不写入正式历史，工具续推复用本轮背景。
- `IConversationTurnObserver` 与 `IConversationCompactor` 提供可选的冷路径异步扩展：回合提交、后台结果回填及轮次移出窗口通过有界后台队列按因果顺序派发，后台单飞滚动压缩在达到水位线时将较早轮次合并为前情摘要，并可通过 `IConversationSnapshotProvider` / `ConversationBuilder.RestoreSnapshot` 导出与恢复会话上下文快照。
- 单会话串行门覆盖“构建 prompt → 生成 → 提交/清理”。生成完成时先检查取消，再原子提交内存历史，然后才产出 `Completed`；任何未提交退出路径都清理本轮暂存消息。
- 工具会话要求 `IToolCallingLlmService`，在 Build 阶段校验。工具运行时负责聚合、稳定命名、审批、参数校验、并发/重试预算与结果关联；本地工具和外部来源行走同一条执行路径。
- 工具会话与文本会话一样逐段转发模型的可见文字，不等整轮生成结束。模型在发起工具调用之前说出的文字照常输出并计入本轮回答，同时随该调用回传给模型；工具之后的文字另起一行。
- 调用的超时与取消由会话强制执行：到期或取消后会话不再等待该调用，迟到的结果被丢弃。同一批调用中，连续的无副作用调用并行执行，有副作用的调用保持模型给出的位置。只有只读工具会重试，且仅在超时或结果标记为瞬时故障时。
- 会话自己说出的固定文字（后台执行提示、无法由模型总结时的结果兜底）来自 `ConversationToolOptions.Announcements`，默认中文，可整体替换。工具的 `ExecutionPrompt` 通过 `ConversationTextDelta(prompt, EndsTextSegment: true)` 表达；消费者消费并继续拉取后，工具才开始执行。前台状态提交成功后释放后台接受门，且该动作发生在 `Completed` 之前。
- 工具会话拥有一个有界单消费者后台通道（容量 64，Wait 背压）；`StartAsync` 创建本次运行的通道和取消域，`StopAsync` 取消阻塞读写、完成通道并等待后台任务退出。结果在入队前已经写入会话历史。

### 13.4 MCP 工具来源

`VoiceBox.Assistant.Conversation.Mcp` 只依赖 Abstractions 与 MCP SDK，提供一个 MCP Server 对应的工具来源：

```csharp
IConversationToolProvider files = McpToolProvider.CreateStdio("filesystem", options =>
{
    options.Command = "npx";
    options.Arguments.Add("-y");
    options.Arguments.Add("@modelcontextprotocol/server-filesystem");
    options.AllowedTools.Add("read_file");
});
```

- `CreateStdio` / `CreateStreamableHttp` 只校验并冻结配置，不启动进程或连接网络；`StartAsync` 才建立 client、启动 stdio 子进程并执行 `tools/list`。
- Provider 只负责 transport、服务发现、`tools/call`、MCP Tasks polling 和协议错误归一化。参数 Schema 校验、审批、重试预算与结果关联属于消费该来源的会话。
- 默认会话通过通用 `AddToolProvider(files)` 接入。自定义会话可以直接使用 `IConversationToolProvider` 的公开 API，只引用 Abstractions 与 Conversation.Mcp 即可完成启动、发现、调用、停止和释放。
- 支持 MCP stdio、Streamable HTTP 与可选 MCP Tasks。收到不支持的内容类型时返回 `UnsupportedCapability`，不静默等待或当成成功。
- 创建方法可选接收 `ILoggerFactory`，用于 MCP client、transport 与连接关闭故障的诊断；未提供时不输出日志。
- MCP wire model 与 SDK 生命周期只存在于 Conversation.Mcp。

### 13.5 所有权与安全

- `.UseConversation(session)` 是借用（仅未开启声纹认证时可用，自动挂到默认用户槽）：Assistant 独占运行期使用权，但不转移对象所有权，也不调用会话的 `DisposeAsync`。调用方在 Assistant 停止/释放后再释放会话。
- `.UseConversation(factory)` 创建的会话归属 `UserSlotManager` 所有：按用户槽惰性激活、在触发 `MaxCachedSlots` / `SlotIdleTimeout` LRU 休眠或 Assistant `StopAsync`/`Dispose` 时由运行时负责停止、刷新快照并 `DisposeAsync`。
- 跨用户声纹碰撞防护：`SpeakerEnrollmentCoordinator` 注册新用户时默认扫描同注册表下其他兼容用户的 `CleanNearEnd` 声纹库，超过拦截阈值立即拒绝注册（`SpeakerCollisionWithExistingUser`），位于预警带时产出 `SpeakerCollisionWarning`。
- 身份提示防注入：`UserIdentityContextProvider` 对 `DisplayName`、`Role` 及 `Attributes` 执行控制字符清洗、长度截断与转义，并明确声明当前身份字段仅来自受信任认证层，防止声纹用户名或语音文本冒充/覆盖用户身份。
- 同一会话实例不能同时挂到多个运行中的 Assistant；运行期间调用方也不能另行驱动其生命周期。
- Assistant 停止时先取消前台请求、停止播放与后台消费，再调用会话 `StopAsync` 并等待其运行任务退出。
- 撤销对话消息不表示撤销工具副作用。`UnknownOutcome` 等现有结果语义保持不变；工具审计与暂存 transcript 的清理分开。
- 工具来源地址、stdio 命令和授权信息只来自受信任配置；模型输出和用户语音不得动态指定 server / command。
- 敏感、状态变更、破坏性或高权限工具必须可被宿主审批策略拒绝；模型与 MCP annotation 不能代替该策略。

---

## 14. 安全约束

### 14.1 威胁面

会话与工具调用（包括 MCP 来源）的威胁模型至少覆盖：

- prompt injection 诱导调用高权限工具；
- tool description / annotation / result 中的间接 prompt injection；
- 参数或结果导致的数据外传、SSRF、路径穿越和命令注入；
- LLM 动态指定 server URL、stdio command 或 shell arguments；
- confused deputy、跨 server token 误用和过度 OAuth scope；
- tool name collision、schema 欺骗、超大结果和恶意资源内容；
- 用户确认与实际 CallId / 参数不一致的 TOCTOU；
- transport timeout 后外部副作用已发生但本地状态未知；
- token、tool arguments / results、用户文本和 PII 泄漏到日志或 trace；
- MCP server / SDK 供应链与本地 stdio 子进程权限。

### 14.2 默认策略

安全默认值由宿主和会话工具运行时的本地策略决定，不信任模型或 MCP Server 自报的风险 annotation。

- stdio 必须使用固定 executable 与 arguments，不经过 shell 拼接，只继承 allowlist 环境变量，子进程关闭由 Conversation.Mcp provider 拥有；
- HTTP server 必须经过 URI / DNS allowlist、TLS 和目标受众绑定的授权；
- 敏感、状态变更、破坏性或高权限工具必须提供明确拒绝路径和可审计的人类确认；
- 用户文本、prompt、speaker embedding 和 secret 默认不进入日志或 trace；默认会话的日志只记录工具身份、调用 ID、结果分类、耗时和异常，不记录对话文字、工具参数或工具返回内容（工具自己抛出的异常消息除外）；
- Demo 与宿主的 API key 从环境变量、用户机密或外部 secret provider 读取，不写入源码；
- 声学/打断/声纹诊断快照只暴露脱敏的状态与统计指标，不暴露 service instance、密钥或完整 prompt。

---

## 15. 参考

- [VoiceBox.Assistant 重构方案（v2 定稿）](voicebox-assistant-refactor-plan.md)
- [MCP 2026-07-28 Architecture](https://modelcontextprotocol.io/specification/2026-07-28/architecture)
- [MCP 2026-07-28 Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- [MCP 2026-07-28 Transports](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)
- [Official MCP C# SDK](https://github.com/modelcontextprotocol/csharp-sdk)
- [VoiceBox Assistant AEC Challenge Benchmark](../src/Assistant/Test/VoiceBox.Assistant.AecChallenge.Benchmark/README.md)
