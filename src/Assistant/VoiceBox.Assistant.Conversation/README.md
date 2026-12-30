# VoiceBox.Assistant.Conversation

默认会话实现：有限内存历史、LLM 流式输出、上下文扩展、结构化工具循环与后台结果通道。

## 基础文字会话

```csharp
await using IConversationSession conversation = new ConversationBuilder(llm)
    .UseConversationId("chat-1")
    .UseOptions(options =>
    {
        options.SystemPrompt = "请用简洁的中文回答。";
        options.MaxHistoryTurns = 20;
        options.MaxResponseTokens = 512;
        options.EnableThinking = false;
    })
    .Build();

await foreach (ConversationEvent conversationEvent in conversation.StreamAsync(
    new ConversationRequest(Guid.NewGuid(), "你好")))
{
    // ConversationThinkingDelta / ConversationTextDelta / ConversationCompleted
}
```

- `UseOptions` 将默认配置传入回调，回调返回后复制并验证配置。会话使用这份配置快照。
- 历史由会话拥有。完整生成后先提交历史，再输出 `ConversationCompleted`；取消、异常或提前释放会清理本轮暂存消息。
- 同一会话的请求串行执行；不同会话互不影响。
- 借用调用方的 `IStreamLLMService`；会话创建并拥有 provider 的 `ILLMConversation`，释放会话不会释放 LLM 服务。
- 构造完成即可使用，不需要启动步骤。
- `ConversationRequest.Audio` 可携带本轮语音快照；默认实现使用 `Text`，不会自动把音频发送给 LLM 或存入历史。

## 上下文扩展、预算控制与滚动摘要

```csharp
await using IConversationSession conversation = new ConversationBuilder(llm)
    .UseOptions(options =>
    {
        options.SystemPrompt = "请用简洁的中文回答。";
        options.MaxHistoryTurns = 20;
        options.Context.MaxContextTokens = 8_000;
        options.Context.CompactionTriggerRatio = 0.70;
        options.Context.MinRecentVerbatimTurns = 4;
        options.Context.MaxSummaryTokens = 600;
    })
    .AddContextProvider(memoryContextProvider)
    .AddTurnObserver(memoryTurnObserver)
    .UseLlmContextCompaction()
    .Build();
```

- `IConversationContextProvider.GetContextAsync` 每轮在构建模型请求前调用一次，返回 `ConversationContextFragment`：
  - 默认 `ConversationContextPlacement.TurnEphemeral` 仅附加在本轮用户消息内，不改动 System 与历史前缀，保护本地 KV Cache 与云端 Prefix Cache，且不写入永久历史；
  - `ConversationContextPlacement.SystemStable` 附加在 System 消息末尾，适合整场会话保持稳定的背景（例如用户画像）。
  - 工具续推复用本轮背景；默认检索失败使本轮失败且不提交。
- `LlmConversationOptions.Context` 提供 token 预算与后台滚动摘要控制：
  - 设置 `MaxContextTokens` 后，发给模型前会基于内置启发式估算器（可经 `UseTokenEstimator` 替换，在提供真实 `PromptTokens` 的结构化工具会话中会连同工具定义开销一起自适应校准）构造无副作用的预算视图：优先等待或触发压缩，仍超限时先约束单轮超长临时背景，再依次视图级跳过最老工具轨迹与最老已提交轮次，不破坏取消回滚语义，且绝不丢弃 SystemPrompt 与当前用户输入；多轮工具循环内同样受 `MaxContextTokens` 约束。
  - 通过 `UseContextCompaction` / `UseLlmContextCompaction` 启用异步滚动摘要：回合提交后达到水位线时在后台单飞合并较早轮次为前情摘要，保留最近 `MinRecentVerbatimTurns` 轮原话，避免阻塞开口首字延迟。启用压缩时要求 `MaxHistoryTurns > MinRecentVerbatimTurns`。
- `AddTurnObserver(IConversationTurnObserver)` 在回合提交、后台结果回填以及轮次被压缩/裁剪移出活动窗口时，通过有界后台队列按顺序异步通知，不阻塞对话热路径。
- 会话实现 `IConversationSnapshotProvider.ExportSnapshot()`，配合 `ConversationBuilder.RestoreSnapshot(...)` 可在进程重启后恢复滚动摘要与活动历史。

## 工具会话

工具公共契约位于 `VoiceBox.Assistant.Conversation.Abstractions.Tools`。默认会话接收
`IConversationTool` 和 `IConversationToolProvider`：

```csharp
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Mcp;

// MCP 来源由调用方创建；创建阶段只冻结配置，不连接网络。
IConversationToolProvider files = McpToolProvider.CreateStdio("filesystem", options =>
{
    options.Command = configuredCommand;
    options.AllowedTools.Add("read_file");
});

IConversationSession conversation = new ConversationBuilder(toolCallingLlm)
    .UseOptions(options => options.SystemPrompt = "请用简洁的中文回答。")
    .UseLoggerFactory(loggerFactory) // 可选；未配置时不输出日志
    .UseTools(tools =>
    {
        tools.AddTool(new CurrentWeatherTool()); // IConversationTool
        tools.AddToolProvider(files);
        tools.UseApprovalPolicy(approvalPolicy);
    })
    .Build();

var lifecycle = (IConversationLifecycle)conversation;
await lifecycle.StartAsync();
try
{
    // StreamAsync...
}
finally
{
    await lifecycle.StopAsync();
    await conversation.DisposeAsync();
}
```

- 会话在 Build 阶段要求 `IToolCallingStreamLLMService`；不支持的 Provider 明确失败。
- `Build` 只校验并冻结配置，不建立网络连接；MCP 连接、进程启动和 `tools/list` 发生在 `StartAsync`。
- 成功 Build 后，本地工具、外部工具来源和工具运行时会话拥有；`DisposeAsync` 依次停止后台工作、释放来源与工具。
  同一个工具或来源实例不能注册到多个拥有型会话。
- 工具运行时负责审批、JSON Schema 参数校验、调用顺序、超时、重试和 `UnknownOutcome` 不重放。
- 后台工具结果通过 `IConversationBackgroundOutput` 发布；消息在入队前已经写入会话历史。通道有界（容量 64）并使用
  Wait 背压，`StopAsync` 会取消阻塞写入；下一次 `StartAsync` 创建新通道，不重放上一运行的残留消息。

### 工具选择与严格参数

在 `UseTools` 中通过 `tools.UseOptions` 配置。以下示例适合只处理库存查询的会话。

```csharp
using VoiceBox.Core.Services.LLMService.Models;

tools.UseOptions(options =>
{
    options.ToolChoice = LlmToolChoice.Specific("local__get_stock");
    options.StrictToolArguments = true;
});
```

默认 `Auto` 允许直接回答。需要实时数据时可设置 `Required` 要求至少一次工具调用，或用 `Specific` 指定模型可见名称。
`None` 禁止调用。若同一会话也要闲聊，可实现 `IConversationToolChoicePolicy.Select(userText, tools)`，
并赋给 `options.ToolChoicePolicy`。策略按用户请求执行一次，返回 null 时使用会话的 `ToolChoice`。
本地工具的暴露名通常为 `local__工具名`，外部工具可按 `tools` 中的实际名称选择。
强制选择仅应用于首次推理，回传结果后恢复 `Auto`，避免强制重复调用。

`StrictToolArguments` 默认关闭，开启后向模型提供方传递严格 Schema 要求，执行前的 `ValidateToolArguments` 仍默认开启。
本地推理的协议选择、参数范围及测试方式见 [LLamaSharp 工具调用](../../Components/VoiceBox.LLM.LLamaSharp/README.md)。

### 流式输出

工具会话增量转发可见文字。要求必须调用工具时，首次推理中调用前的文字暂存到首个合法调用出现，避免朗读跳过调用的回答。

- 模型在发起工具调用之前说出的文字（例如“我查一下。”）照常输出，并计入 `ConversationCompleted.Text` 和会话历史。
  工具执行之后的文字另起一行（以 `\n` 分隔），不与之前的文字粘连。
- 这段文字会随同一条 assistant 消息（文字 + 工具调用）回传给模型，模型据此接着往下说。自定义的
  `IToolCallingStreamLLMService` 如果会在同一轮既输出文字又发起调用，需要接受这种消息。内置的 OpenAI 实现已支持；
  LLamaSharp 每轮只输出文字或调用之一，不会收到这种消息。
- 工具自己的 `ExecutionPrompt` 以 `ConversationTextDelta(prompt, EndsTextSegment: true)` 输出；消费者继续拉取上游后才执行工具。
  模型文字不带这个标记。

### 调用的执行控制

- **超时与取消由会话强制执行。** 每次调用的时限是工具自己的 `ConversationToolDescriptor.Timeout`。到期或请求被取消后，
  会话立即停止等待并继续本轮；不响应取消令牌的工具会被留在后台，它迟到的结果被丢弃并记入日志。
  只读工具超时记为 `TimedOut`，有副作用的工具超时记为 `UnknownOutcome`。
- **同一批调用按模型给出的顺序生效。** 审批逐个串行。连续的无副作用调用（`ReadOnly` / `Sensitive`）并行执行，
  并发数不超过 `MaxParallelToolCalls`；有副作用的调用等它前面的调用全部结束后才开始，并在它后面的调用开始前结束。
- **重试只针对只读工具。** 触发条件是超时，或结果标记了 `ConversationToolResult.IsTransient`；工具直接抛出的
  `HttpRequestException`、`TimeoutException`、`SocketException` 和 `IOException`（不含 `FileNotFoundException` 等子类）
  也视为瞬时故障。`MaxToolRetryBudgetMs` 只约束重试：首次调用不受它限制，预算用尽后不再重试。

### 固定播报文字

会话自己生成的文字只有两类：后台执行提示（工具没有配置 `ExecutionPrompt` 时使用），以及后台结果无法由模型总结时的兜底说明。
它们集中在 `ConversationToolOptions.Announcements`，默认中文，`{0}` 替换为工具的 `DisplayName`：

```csharp
tools.UseOptions(o =>
{
    o.Announcements.BackgroundStarted = "Working on {0}. I'll get back to you.";
    o.Announcements.NameSeparator = " and ";
    o.Announcements.BackgroundSucceeded = "{0} is done. ";
    // BackgroundDenied / BackgroundCancelled / BackgroundUnknownOutcome / BackgroundFailed
});
```

### 日志

`UseLoggerFactory` 接入后，会话记录：工具调用的非成功结果与重试、工具抛出的异常（含堆栈）、后台任务故障、
被留在后台的调用何时返回、未完成回合的历史回滚，以及停止和释放阶段的故障。日志包含工具身份、调用 ID、结果分类和耗时；
会话自身不写入对话文字、工具参数或工具返回内容（工具抛出的异常消息除外）。

### 发给模型的 JSON

工具 Schema、调用参数和工具结果中的非 ASCII 文字（例如中文）按原文发送，不转成 `\uXXXX` 转义；`<`、`>`、`&` 等字符仍然转义。
`MaxInTurnToolResultBytes`（默认 32 KB）和 `MaxPersistedToolResultBytes`（默认 8 KB）均按实际 UTF-8 字节数计算，超限时保留头部安全预览并标注原始字节数。

工具默认值见 `ConversationToolOptions`。不依赖默认会话的实现路径见
[Abstractions](../VoiceBox.Assistant.Conversation.Abstractions/README.md) 与
[MCP 工具来源](../VoiceBox.Assistant.Conversation.Mcp/README.md)；后者只依赖 Abstractions，不要求安装本默认实现。

## 示例

- [ConversationTextDemo](../Demos/ConversationTextDemo)：不创建音频设备的独立文字对话，包含上下文记忆示例。
- [VoiceAssistantDemo](../Demos/VoiceAssistantDemo)：语音助手接入默认工具会话。
- `src/Assistant/Test/VoiceBox.Assistant.Conversation.Tests`：取消、提交竞争、上下文、工具策略、后台通道与 MCP 配置测试。
