using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Internal.Context;
using VoiceBox.Assistant.Conversation.Internal.History;
using VoiceBox.Core.Services.LLMService;
using VoiceBox.Core.Services.LLMService.Models;
using Xunit;

namespace VoiceBox.Assistant.Conversation.Tests;

public sealed class ConversationContextAndBudgetTests
{
    [Fact]
    public async Task StreamAsync_TurnEphemeralContext_PreservesSystemAndHistoryPrefixWithoutPersistingEphemeralText()
    {
        // Arrange
        using var llm = new RecordingStreamLlmService(["第一轮回答", "第二轮回答"]);
        int callCount = 0;
        var provider = new DelegateContextProvider(_ =>
        {
            callCount++;
            return ValueTask.FromResult(new ConversationContextFragment($"动态召回-{callCount}"));
        });

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o => o.SystemPrompt = "你是语音助手。")
            .AddContextProvider(provider)
            .Build();

        // Act
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "你好")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "继续聊")));

        // Assert
        Assert.Equal(2, llm.RecordedPrompts.Count);
        IReadOnlyList<ChatMessage> firstPrompt = llm.RecordedPrompts[0];
        IReadOnlyList<ChatMessage> secondPrompt = llm.RecordedPrompts[1];

        Assert.Equal("你是语音助手。", GetText(firstPrompt[0]));
        Assert.Equal("你是语音助手。", GetText(secondPrompt[0]));

        Assert.Equal(4, secondPrompt.Count);
        Assert.Equal("你好", GetText(secondPrompt[1]));
        Assert.Equal("第一轮回答", GetText(secondPrompt[2]));

        string firstUser = GetText(firstPrompt[^1]);
        Assert.Contains("动态召回-1", firstUser, StringComparison.Ordinal);
        Assert.Contains("你好", firstUser, StringComparison.Ordinal);

        string secondUser = GetText(secondPrompt[^1]);
        Assert.DoesNotContain("动态召回-1", secondUser, StringComparison.Ordinal);
        Assert.Contains("动态召回-2", secondUser, StringComparison.Ordinal);
        Assert.Contains("继续聊", secondUser, StringComparison.Ordinal);
    }

    [Fact]
    public async Task StreamAsync_SystemStableAndTurnEphemeralProviders_RoutesEachToExpectedSlot()
    {
        // Arrange
        using var llm = new RecordingStreamLlmService(["收到"]);
        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o => o.SystemPrompt = "基础提示")
            .AddContextProvider(StaticProvider(ConversationContextFragment.Empty))
            .AddContextProvider(StaticProvider(new ConversationContextFragment("稳定画像A", ConversationContextPlacement.SystemStable)))
            .AddContextProvider(StaticProvider(new ConversationContextFragment("临时线索1", ConversationContextPlacement.TurnEphemeral)))
            .AddContextProvider(StaticProvider(new ConversationContextFragment("稳定画像B", ConversationContextPlacement.SystemStable)))
            .AddContextProvider(StaticProvider(new ConversationContextFragment("临时线索2", ConversationContextPlacement.TurnEphemeral)))
            .Build();

        // Act
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "问个问题")));

        // Assert
        IReadOnlyList<ChatMessage> prompt = Assert.Single(llm.RecordedPrompts);
        Assert.Equal(2, prompt.Count);
        Assert.Equal("基础提示\n\n[稳定背景]\n稳定画像A\n\n稳定画像B", GetText(prompt[0]));
        Assert.Equal("[附加上下文]\n临时线索1\n\n临时线索2\n\n[用户输入]\n问个问题", GetText(prompt[1]));
    }

    [Fact]
    public async Task StreamAsync_ToolFollowUpRound_ReusesTurnEphemeralContextAndCallsProviderOnce()
    {
        // Arrange
        using var llm = new SingleToolRoundLlmService("local__lookup", "{}", "查询完成");
        int providerCalls = 0;
        var provider = new DelegateContextProvider(_ =>
        {
            providerCalls++;
            return ValueTask.FromResult(new ConversationContextFragment("本轮召回上下文", ConversationContextPlacement.TurnEphemeral));
        });

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o => o.SystemPrompt = "系统提示")
            .AddContextProvider(provider)
            .UseTools(t => t.AddTool(new FixedPayloadTool("lookup", """{"ok":true}""")))
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        // Act
        List<ConversationEvent> events = await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "帮我查一下")));

        // Assert
        Assert.Equal("查询完成", Assert.IsType<ConversationCompleted>(events[^1]).Text);
        Assert.Equal(1, providerCalls);
        Assert.Equal(2, llm.Requests.Count);
        Assert.Equal("系统提示", GetText(llm.Requests[0].Messages[0]));
        Assert.Equal("系统提示", GetText(llm.Requests[1].Messages[0]));
        Assert.Contains("本轮召回上下文", GetText(llm.Requests[0].Messages[1]), StringComparison.Ordinal);
        Assert.Contains("本轮召回上下文", GetText(llm.Requests[1].Messages[1]), StringComparison.Ordinal);
    }

    [Fact]
    public async Task StreamAsync_WhenExceedingMaxContextTokens_StripsOldToolTranscriptsBeforeEvictingTurns()
    {
        // Arrange: 工具结果较大，每轮保留 tool transcript 会超出预算，但视图级剥离旧工具消息后仍可保留多轮文本对话。
        string payload = JsonSerializer.Serialize(new { data = new string('x', 400) });
        using var llm = new MultiTurnToolLlmService("local__fetch", "{}", ["答1", "答2", "答3"]);
        var estimator = new CharCountTokenEstimator();

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.SystemPrompt = "SYS";
                o.MaxHistoryTurns = 10;
                o.Context.MaxContextTokens = 320;
                o.Context.MaxSummaryTokens = 64;
            })
            .UseTokenEstimator(estimator)
            .UseTools(t =>
            {
                t.AddTool(new FixedPayloadTool("fetch", payload));
                t.UseOptions(to =>
                {
                    to.ToolTranscriptRetentionTurns = 5;
                    to.MaxInTurnToolResultBytes = 4096;
                    to.MaxPersistedToolResultBytes = 4096;
                });
            })
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        // Act
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "问1")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "问2")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "问3")));

        // Assert: 第 3 轮首次请求时，旧轮工具消息被优先跳过，前两轮纯文本对话依然保留。
        IReadOnlyList<ChatMessage> turn3FirstPrompt = llm.FirstRoundPrompts[2];
        Assert.DoesNotContain(turn3FirstPrompt, m => m.Role == ChatRole.Tool);
        Assert.Contains(turn3FirstPrompt, m => m.Role == ChatRole.User && GetText(m) == "问1");
        Assert.Contains(turn3FirstPrompt, m => m.Role == ChatRole.Assistant && GetText(m) == "答1");
        Assert.Contains(turn3FirstPrompt, m => m.Role == ChatRole.User && GetText(m) == "问2");
        Assert.Contains(turn3FirstPrompt, m => m.Role == ChatRole.Assistant && GetText(m) == "答2");
        Assert.True(EstimateTotal(estimator, turn3FirstPrompt) <= 320);
    }

    [Fact]
    public async Task StreamAsync_OversizedEphemeralContextWhenHistoryFits_TruncatesOnlyEphemeralAndPreservesAllHistory()
    {
        // Arrange: 历史本身远小于 160 tokens，单轮临时背景 500 字符；不应为临时背景挤掉任何历史轮次。
        using var llm = new RecordingStreamLlmService(["答1", "答2", "答3"]);
        var estimator = new CharCountTokenEstimator();
        int turn = 0;
        var provider = new DelegateContextProvider(_ =>
        {
            turn++;
            string text = turn == 2 ? new string('召', 500) : string.Empty;
            return ValueTask.FromResult(new ConversationContextFragment(text, ConversationContextPlacement.TurnEphemeral));
        });

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.SystemPrompt = "SYS";
                o.MaxHistoryTurns = 10;
                o.Context.MaxContextTokens = 160;
                o.Context.MaxSummaryTokens = 64;
            })
            .UseTokenEstimator(estimator)
            .AddContextProvider(provider)
            .Build();

        // Act
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "第一轮重要事实")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "第二轮问题")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "第三轮追问")));

        // Assert: 第 2 轮保留第 1 轮历史并只截断临时背景；第 3 轮仍完整保留第 1、2 轮。
        IReadOnlyList<ChatMessage> secondPrompt = llm.RecordedPrompts[1];
        Assert.Equal(4, secondPrompt.Count);
        Assert.Equal("第一轮重要事实", GetText(secondPrompt[1]));
        Assert.Contains("...[truncated]", GetText(secondPrompt[3]), StringComparison.Ordinal);
        Assert.Contains("第二轮问题", GetText(secondPrompt[3]), StringComparison.Ordinal);
        Assert.True(EstimateTotal(estimator, secondPrompt) <= 160);

        IReadOnlyList<ChatMessage> thirdPrompt = llm.RecordedPrompts[2];
        Assert.Equal(6, thirdPrompt.Count);
        Assert.Equal("第一轮重要事实", GetText(thirdPrompt[1]));
        Assert.Equal("第二轮问题", GetText(thirdPrompt[3]));
    }

    [Fact]
    public async Task StreamAsync_OverBudgetTurnCanceledBeforeCommit_PreservesCommittedHistoryAndEmitsNoEviction()
    {
        // Arrange: C-1 回归测试。先提交 2 轮历史，第 3 轮超预算并在生成阶段取消，验证已有历史毫发无损且零虚假淘汰通知。
        using var cts = new CancellationTokenSource();
        using var llm = new CancelOnTurnLlmService(cancelAtCall: 3, cts);
        var observer = new RecordingEvictionObserver();

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.SystemPrompt = "SYS";
                o.MaxHistoryTurns = 10;
                o.Context.MaxContextTokens = 100;
                o.Context.MaxSummaryTokens = 64;
            })
            .UseTokenEstimator(new CharCountTokenEstimator())
            .AddTurnObserver(observer)
            .Build();

        // Act
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), new string('一', 30))));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), new string('二', 30))));

        // 第 3 轮发长输入超过预算 100，在模型返回前取消。
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), new string('三', 60)), cts.Token));
        });

        // 第 4 轮正常发短输入，应依然能看到完整保留的第 1、2 轮历史！
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "短")));
        await session.DisposeAsync();

        // Assert
        Assert.Empty(observer.Evicted);
        IReadOnlyList<ChatMessage> fourthPrompt = llm.RecordedPrompts[3];
        Assert.Contains(fourthPrompt, m => m.Role == ChatRole.User && GetText(m) == new string('一', 30));
        Assert.Contains(fourthPrompt, m => m.Role == ChatRole.User && GetText(m) == new string('二', 30));
    }

    [Fact]
    public async Task ToolTurn_OversizedToolResult_TruncatesInTurnAndPersistsSmallerPreviewWithoutDoubleNesting()
    {
        // Arrange: 构造含中文与 emoji 代理对的大 JSON（与发给模型一致，按 ModelJson 非 ASCII 原文计算原始字节数）。
        string richText = string.Concat(Enumerable.Repeat("中文数据😀引号\"测试", 160));
        string rawJson = JsonSerializer.Serialize(new { items = richText }, Internal.ModelJson.SerializerOptions);
        int rawBytes = Encoding.UTF8.GetByteCount(rawJson);
        Assert.True(rawBytes > 2048);

        using var llm = new TwoTurnToolVerifyLlmService("local__dump", "{}");
        await using IConversationSession session = new ConversationBuilder(llm)
            .UseTools(t =>
            {
                t.AddTool(new FixedPayloadTool("dump", rawJson));
                t.UseOptions(to =>
                {
                    to.ToolTranscriptRetentionTurns = 3;
                    to.MaxInTurnToolResultBytes = 1024;
                    to.MaxPersistedToolResultBytes = 512;
                });
            })
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        // Act
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "第一轮查大数据")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "第二轮追问")));

        // Assert
        ChatMessage inTurnToolMsg = llm.Requests[1].Messages.Last(m => m.Role == ChatRole.Tool);
        string inTurnJson = Assert.IsType<ToolResultContent>(Assert.Single(inTurnToolMsg.Content)).ResultJson;
        Assert.True(Encoding.UTF8.GetByteCount(inTurnJson) <= 1024);
        using (JsonDocument inTurnDoc = JsonDocument.Parse(inTurnJson))
        {
            Assert.True(inTurnDoc.RootElement.GetProperty("__truncated").GetBoolean());
            Assert.Equal(rawBytes, inTurnDoc.RootElement.GetProperty("__originalBytes").GetInt32());
            string preview = inTurnDoc.RootElement.GetProperty("preview").GetString()!;
            Assert.NotEmpty(preview);
            Assert.Contains("中文数据", preview, StringComparison.Ordinal);
        }

        ChatMessage persistedToolMsg = llm.Requests[2].Messages.Single(m => m.Role == ChatRole.Tool);
        string persistedJson = Assert.IsType<ToolResultContent>(Assert.Single(persistedToolMsg.Content)).ResultJson;
        Assert.True(Encoding.UTF8.GetByteCount(persistedJson) <= 512);
        using (JsonDocument persistedDoc = JsonDocument.Parse(persistedJson))
        {
            Assert.True(persistedDoc.RootElement.GetProperty("__truncated").GetBoolean());
            Assert.Equal(rawBytes, persistedDoc.RootElement.GetProperty("__originalBytes").GetInt32());
            if (persistedDoc.RootElement.TryGetProperty("preview", out JsonElement previewElement))
                Assert.DoesNotContain("__truncated", previewElement.GetString()!, StringComparison.Ordinal);
        }
    }

    [Fact]
    public async Task ToolTurn_MultiRoundLargeToolResultsWithMaxContextTokens_FoldsOlderAndBoundsFollowUpTranscript()
    {
        // Arrange: M-2 与防双重嵌套二次折叠回归测试。
        // payload1/payload2 各约 1200 字节，MaxInTurnToolResultBytes=800，MaxContextTokens=1400：
        // Round 0 仅在 MaxInTurnToolResultBytes 截断到 (512, 800] 并能装入 1400；Round 1 超窗后将 step1 二次折叠到 <=512 且不产生双重嵌套。
        string payload1 = JsonSerializer.Serialize(new { batch = 1, content = new string('A', 1200) }, Internal.ModelJson.SerializerOptions);
        string payload2 = JsonSerializer.Serialize(new { batch = 2, content = new string('B', 1200) }, Internal.ModelJson.SerializerOptions);
        int payload1Bytes = Encoding.UTF8.GetByteCount(payload1);
        using var llm = new TwoRoundToolLoopLlmService("local__step1", "local__step2");
        var estimator = new CharCountTokenEstimator();

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.SystemPrompt = "SYS";
                o.Context.MaxContextTokens = 1400;
                o.Context.MaxSummaryTokens = 64;
            })
            .UseTokenEstimator(estimator)
            .UseTools(t =>
            {
                t.AddTool(new FixedPayloadTool("step1", payload1));
                t.AddTool(new FixedPayloadTool("step2", payload2));
                t.UseOptions(to => to.MaxInTurnToolResultBytes = 800);
            })
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        // Act
        List<ConversationEvent> events = await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "连续查两步")));

        // Assert
        Assert.Equal("两步完成", Assert.IsType<ConversationCompleted>(events[^1]).Text);
        Assert.Equal(3, llm.Requests.Count);

        // 1. Round 1 请求中 step1 已经由 MaxInTurnToolResultBytes=800 完成首次截断且仍 > 512 字节。
        ChatMessage round1Step1Msg = llm.Requests[1].Messages.Single(m => m.Role == ChatRole.Tool);
        string round1Step1Json = Assert.IsType<ToolResultContent>(Assert.Single(round1Step1Msg.Content)).ResultJson;
        int round1Step1Bytes = Encoding.UTF8.GetByteCount(round1Step1Json);
        Assert.True(round1Step1Bytes > 512 && round1Step1Bytes <= 800);
        using (JsonDocument doc1 = JsonDocument.Parse(round1Step1Json))
        {
            Assert.True(doc1.RootElement.GetProperty("__truncated").GetBoolean());
            Assert.Equal(payload1Bytes, doc1.RootElement.GetProperty("__originalBytes").GetInt32());
        }

        // 2. Round 2 请求中 step1 被二次折叠至 <= 512 字节，保留原始 __originalBytes 且 preview 无双重嵌套。
        List<ChatMessage> toolResultsInRound3 = llm.Requests[2].Messages.Where(m => m.Role == ChatRole.Tool).ToList();
        Assert.Equal(2, toolResultsInRound3.Count);
        string foldedStep1Json = Assert.IsType<ToolResultContent>(Assert.Single(toolResultsInRound3[0].Content)).ResultJson;
        int foldedStep1Bytes = Encoding.UTF8.GetByteCount(foldedStep1Json);
        Assert.True(foldedStep1Bytes <= 512 && foldedStep1Bytes < round1Step1Bytes);
        using JsonDocument doc2 = JsonDocument.Parse(foldedStep1Json);
        Assert.True(doc2.RootElement.GetProperty("__truncated").GetBoolean());
        Assert.Equal(payload1Bytes, doc2.RootElement.GetProperty("__originalBytes").GetInt32());
        string foldedPreview = doc2.RootElement.GetProperty("preview").GetString()!;
        Assert.DoesNotContain("__truncated", foldedPreview, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ToolTurn_LargeToolSchema_IncludesToolDefinitionsInCalibrationAndDoesNotInflateScale()
    {
        // Arrange: H-4 回归测试。大 Schema 工具占 ~600 raw tokens，provider 上报真实 PromptTokens 与（消息 + 工具定义）匹配时，校准因子保持接近 1.0。
        string largeDescription = new('d', 1800);
        var largeTool = new DescribedTool("heavy", largeDescription, """{"type":"object","properties":{"q":{"type":"string"}}}""");
        var tracker = new TokenBudgetTracker();
        var probeDef = new LlmToolDefinition("local__heavy", largeDescription, largeTool.Descriptor.InputSchemaJson);
        int expectedToolRaw = tracker.EstimateRawToolDefinitions([probeDef]);
        int expectedMsgRaw = tracker.EstimateRawMessages([ChatMessage.System("SYS"), ChatMessage.User("你好")]);
        int realisticPromptTokens = expectedToolRaw + expectedMsgRaw;

        using var llm = new UsageReportingToolLlmService(realisticPromptTokens);
        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.SystemPrompt = "SYS";
                o.Context.MaxContextTokens = realisticPromptTokens + 400;
                o.Context.MaxSummaryTokens = 64;
            })
            .UseTools(t => t.AddTool(largeTool))
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        // Act: 连续聊两轮，若校准未计入 Tool Schema 会把 scale 打爆到 2.0 导致第二轮把第一轮全裁光。
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "你好")));
        await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "再问一句")));

        // Assert: 第二轮请求仍完整保留第一轮对话（未被虚高 scale 误杀）。
        Assert.Equal(2, llm.Requests.Count);
        Assert.Contains(llm.Requests[1].Messages, m => m.Role == ChatRole.User && GetText(m) == "你好");
    }

    [Fact]
    public void FitEphemeralContextToBudget_StartsWithSurrogatePair_RetainsLeadingEmojiWhenBudgetAllows()
    {
        // Arrange: H-8 回归测试。临时背景以 UTF-16 代理对 "😀" 开头，预算恰好够容纳 "😀\n...[truncated]" 但放不下 "😀a\n...[truncated]"。
        var estimator = new CharCountTokenEstimator();
        var tracker = new TokenBudgetTracker(estimator);
        int exactBudget = estimator.EstimateMessageTokens(ChatMessage.System("S"))
            + estimator.EstimateMessageTokens(ChatMessage.User("[附加上下文]\n😀\n...[truncated]\n\n[用户输入]\nu"));
        var store = new ConversationHistoryStore("S", maxHistoryTurns: 4, maxContextTokens: exactBudget, budget: tracker, maxSummaryTokens: 64);

        // Act
        store.AddUserMessage(1, Guid.NewGuid(), "u", systemStableContext: null, turnEphemeralContext: "😀" + new string('a', 30), out ChatMessage[] prompt);

        // Assert
        string userPrompt = GetText(prompt[^1]);
        Assert.Contains("😀\n...[truncated]", userPrompt, StringComparison.Ordinal);
        Assert.Equal(exactBudget, EstimateTotal(estimator, prompt));
    }

    [Fact]
    public async Task ToolTurn_MaxInTurnToolResultBytesBelow256UnderTightBudget_DoesNotThrowClampException()
    {
        // Arrange: High #2 回归测试。MaxInTurnToolResultBytes=128（合法值 >= 1 且 < 256）配合紧 MaxContextTokens 不得在 Math.Clamp 抛异常。
        string payload = JsonSerializer.Serialize(new { text = new string('x', 500) });
        using var llm = new SingleToolRoundLlmService("local__small_cap", "{}", "完成");

        await using IConversationSession session = new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.SystemPrompt = "SYS";
                o.Context.MaxContextTokens = 200;
                o.Context.MaxSummaryTokens = 64;
            })
            .UseTokenEstimator(new CharCountTokenEstimator())
            .UseTools(t =>
            {
                t.AddTool(new FixedPayloadTool("small_cap", payload));
                t.UseOptions(to => to.MaxInTurnToolResultBytes = 128);
            })
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        // Act
        List<ConversationEvent> events = await DrainAsync(session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "查")));

        // Assert
        Assert.Equal("完成", Assert.IsType<ConversationCompleted>(events[^1]).Text);
        ChatMessage toolMsg = llm.Requests[1].Messages.Single(m => m.Role == ChatRole.Tool);
        using JsonDocument doc = JsonDocument.Parse(Assert.IsType<ToolResultContent>(Assert.Single(toolMsg.Content)).ResultJson);
        Assert.True(doc.RootElement.GetProperty("__truncated").GetBoolean());
    }

    [Fact]
    public void BoundSummary_OversizedSummaryExceedingMaxContextTokens_CapsWithinContextBudget()
    {
        // Arrange: M-1 回归测试。MaxSummaryTokens=850, MaxContextTokens=1000（1.25x=1063 会反超 MaxContextTokens），摘要必须被封顶在窗口内。
        var estimator = new CharCountTokenEstimator();
        var tracker = new TokenBudgetTracker(estimator);
        var store = new ConversationHistoryStore("SYS", maxHistoryTurns: 10, maxContextTokens: 300, budget: tracker, maxSummaryTokens: 260);
        store.AddUserMessage(1, Guid.NewGuid(), "u1", null, null, out _);
        store.CommitGeneratedResponse(1, "a1", out _, out _);
        store.AddUserMessage(2, Guid.NewGuid(), "u2", null, null, out _);
        store.CommitGeneratedResponse(2, "a2", out _, out _);

        var options = new ConversationContextOptions { MaxContextTokens = 300, MaxSummaryTokens = 260, MinRecentVerbatimTurns = 1, CompactionTriggerTurns = 2 };
        CompactionPlan? plan = store.TryCreateCompactionPlan(options, forceForBudget: false);
        Assert.NotNull(plan);

        // Act: 注入一个 1200 字符的失控超长摘要。
        bool applied = store.TryApplyCompaction(plan!, new string('摘', 1200), options.MaxSummaryTokens, out _, out _);

        // Assert: 摘要被压缩到严格小于 MaxContextTokens，不会撑爆窗口。
        Assert.True(applied);
        string summary = store.GetContextSnapshot().RollingSummary!;
        Assert.True(estimator.EstimateTextTokens(summary) < 300);
        Assert.True(estimator.EstimateMessageTokens(store.GetModelTranscriptSnapshot()[0]) < 300);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(64)]
    [InlineData(160)]
    [InlineData(320)]
    [InlineData(768)]
    public void ToolResultTruncator_VariousByteBudgets_AlwaysProducesValidJsonWithValidUtf16(int maxBytes)
    {
        // Arrange
        string raw = JsonSerializer.Serialize(new { text = string.Concat(Enumerable.Repeat("测试😀\"\\片段", 80)) });

        // Act
        string truncated = ToolResultTruncator.TruncateJsonIfNeeded(raw, maxBytes, forPersistence: true);

        // Assert
        using JsonDocument doc = JsonDocument.Parse(truncated);
        Assert.True(doc.RootElement.GetProperty("__truncated").GetBoolean());
        Assert.Equal(Encoding.UTF8.GetByteCount(raw), doc.RootElement.GetProperty("__originalBytes").GetInt32());
        if (maxBytes >= 240)
            Assert.True(Encoding.UTF8.GetByteCount(truncated) <= maxBytes);
        if (doc.RootElement.TryGetProperty("preview", out JsonElement preview))
        {
            string value = preview.GetString()!;
            byte[] roundTrip = Encoding.UTF8.GetBytes(value);
            Assert.Equal(value, Encoding.UTF8.GetString(roundTrip));
        }
    }

    [Fact]
    public void SliceUtf8SafePrefix_SurrogatePairAndMultibyteBoundary_NeverSplitsCharacters()
    {
        // Arrange: '中' (3 bytes) + '😀' (4 bytes, UTF-16 surrogate pair) + 'a' (1 byte)
        const string text = "中😀a";

        // Act & Assert
        Assert.Equal(string.Empty, ToolResultTruncator.SliceUtf8SafePrefix(text, 2));
        Assert.Equal("中", ToolResultTruncator.SliceUtf8SafePrefix(text, 3));
        Assert.Equal("中", ToolResultTruncator.SliceUtf8SafePrefix(text, 6));
        Assert.Equal("中😀", ToolResultTruncator.SliceUtf8SafePrefix(text, 7));
        Assert.Equal("中😀a", ToolResultTruncator.SliceUtf8SafePrefix(text, 8));
    }

    [Fact]
    public void HeuristicTokenEstimator_ExactWeightModel_MatchesExpectedRanges()
    {
        // Arrange
        HeuristicTokenEstimator estimator = HeuristicTokenEstimator.Shared;

        // Act
        int empty = estimator.EstimateTextTokens(string.Empty);
        int ascii = estimator.EstimateTextTokens("abcdefghij"); // 10 * 0.30 = 3
        int cjk = estimator.EstimateTextTokens("你好世界测试"); // 6 * 0.80 = 4.8 -> 5
        int emoji = estimator.EstimateTextTokens("😀😀"); // 2 * 2 = 4
        int toolMsg = estimator.EstimateMessageTokens(new ChatMessage(ChatRole.Assistant, [new ToolCallContent("c1", "weather", """{"city":"北京"}""")]));
        int imgMsg = estimator.EstimateMessageTokens(ChatMessage.User(new ImageContent([1, 2, 3])));

        // Assert
        Assert.Equal(0, empty);
        Assert.Equal(3, ascii);
        Assert.Equal(5, cjk);
        Assert.Equal(4, emoji);
        Assert.True(toolMsg > 18);
        Assert.Equal(262, imgMsg); // 6 message overhead + 256 image fallback
    }

    [Fact]
    public void TokenBudgetTracker_ProviderPromptUsage_CalibratesHeuristicButNotCustomEstimator()
    {
        // Arrange
        var heuristicTracker = new TokenBudgetTracker();
        ChatMessage[] sample = [ChatMessage.System("系统"), ChatMessage.User(new string('a', 200))];
        int raw = heuristicTracker.EstimateRawMessages(sample);
        int before = heuristicTracker.EstimateMessages(sample);

        // Act
        heuristicTracker.RecordActualPromptUsage(raw, raw * 2);
        int after = heuristicTracker.EstimateMessages(sample);

        // Assert
        Assert.True(heuristicTracker.CalibrationScale > 1.2);
        Assert.True(after > before);

        var customTracker = new TokenBudgetTracker(new CharCountTokenEstimator());
        int customBefore = customTracker.EstimateMessages(sample);
        customTracker.RecordActualPromptUsage(customBefore, customBefore * 2);
        Assert.Equal(1.0, customTracker.CalibrationScale);
        Assert.Equal(customBefore, customTracker.EstimateMessages(sample));
    }

    [Theory]
    [InlineData(0, 0.7, null, 4, 600)]
    [InlineData(-10, 0.7, null, 4, 600)]
    [InlineData(1000, 0.0, null, 4, 600)]
    [InlineData(1000, 1.1, null, 4, 600)]
    [InlineData(1000, double.NaN, null, 4, 600)]
    [InlineData(1000, 0.7, 0, 4, 600)]
    [InlineData(1000, 0.7, 4, 4, 600)]
    [InlineData(1000, 0.7, 25, 4, 600)] // CompactionTriggerTurns (25) > default MaxHistoryTurns (20)
    [InlineData(1000, 0.7, null, 0, 600)]
    [InlineData(1000, 0.7, null, 4, 63)]
    [InlineData(500, 0.7, null, 4, 500)]
    public void ConversationContextOptions_InvalidValues_ThrowsArgumentOutOfRangeException(
        int? maxContextTokens,
        double triggerRatio,
        int? triggerTurns,
        int minRecentTurns,
        int maxSummaryTokens)
    {
        // Arrange
        using var llm = new RecordingStreamLlmService([]);
        var builder = new ConversationBuilder(llm);

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() => builder.UseOptions(o =>
        {
            o.Context.MaxContextTokens = maxContextTokens;
            o.Context.CompactionTriggerRatio = triggerRatio;
            o.Context.CompactionTriggerTurns = triggerTurns;
            o.Context.MinRecentVerbatimTurns = minRecentTurns;
            o.Context.MaxSummaryTokens = maxSummaryTokens;
        }));
    }

    [Fact]
    public void ConversationBuilder_CompactionWithMaxHistoryTurnsNotGreaterThanMinRecent_ThrowsInvalidOperationException()
    {
        // Arrange: H-6 回归测试。
        using var llm = new RecordingStreamLlmService([]);

        // Act & Assert
        Assert.Throws<InvalidOperationException>(() => new ConversationBuilder(llm)
            .UseOptions(o =>
            {
                o.MaxHistoryTurns = 4;
                o.Context.MinRecentVerbatimTurns = 4;
            })
            .UseLlmContextCompaction()
            .Build());
    }

    [Fact]
    public void ConversationBuilder_DuplicateOptionalRegistrations_ThrowsInvalidOperationException()
    {
        // Arrange
        using var llm = new RecordingStreamLlmService([]);
        var snapshot = new ConversationSessionSnapshot("c1", null, 0, []);

        // Act & Assert
        Assert.Throws<InvalidOperationException>(() => new ConversationBuilder(llm)
            .UseTokenEstimator(new CharCountTokenEstimator())
            .UseTokenEstimator(new CharCountTokenEstimator()));

        Assert.Throws<InvalidOperationException>(() => new ConversationBuilder(llm)
            .UseLlmContextCompaction()
            .UseLlmContextCompaction());

        Assert.Throws<InvalidOperationException>(() => new ConversationBuilder(llm)
            .RestoreSnapshot(snapshot)
            .RestoreSnapshot(snapshot));
    }

    private static async Task<List<ConversationEvent>> DrainAsync(IAsyncEnumerable<ConversationEvent> stream)
    {
        var list = new List<ConversationEvent>();
        await foreach (ConversationEvent item in stream)
            list.Add(item);
        return list;
    }

    private static IConversationContextProvider StaticProvider(ConversationContextFragment fragment)
        => new DelegateContextProvider(_ => ValueTask.FromResult(fragment));

    private static string GetText(ChatMessage message) => string.Concat(message.Content.OfType<TextContent>().Select(static c => c.Text));

    private static int EstimateTotal(ITokenEstimator estimator, IReadOnlyList<ChatMessage> messages) => messages.Sum(estimator.EstimateMessageTokens);

    private sealed class DelegateContextProvider(Func<ConversationContext, ValueTask<ConversationContextFragment>> handler)
        : IConversationContextProvider
    {
        public ValueTask<ConversationContextFragment> GetContextAsync(ConversationContext context, CancellationToken cancellationToken = default)
            => handler(context);
    }

    private sealed class RecordingEvictionObserver : IConversationTurnObserver
    {
        public ConcurrentQueue<CommittedTurnSnapshot> Evicted { get; } = new();

        public ValueTask OnTurnsEvictedAsync(IReadOnlyList<CommittedTurnSnapshot> evictedTurns, CancellationToken cancellationToken = default)
        {
            foreach (CommittedTurnSnapshot turn in evictedTurns)
                Evicted.Enqueue(turn);
            return ValueTask.CompletedTask;
        }
    }

    private sealed class CharCountTokenEstimator : ITokenEstimator
    {
        public int EstimateTextTokens(string text) => string.IsNullOrEmpty(text) ? 0 : text.Length;

        public int EstimateMessageTokens(ChatMessage message)
        {
            int sum = 4;
            foreach (ChatContent content in message.Content)
            {
                sum += content switch
                {
                    TextContent t => t.Text.Length,
                    ToolCallContent c => c.ToolName.Length + c.ArgumentsJson.Length,
                    ToolResultContent r => r.ResultJson.Length,
                    _ => 10,
                };
            }
            return sum;
        }
    }

    private sealed class FixedPayloadTool(string name, string structuredJson) : IConversationTool
    {
        public ConversationToolDescriptor Descriptor { get; } = new(name, name, name, """{"type":"object"}""");

        public ValueTask<ConversationToolResult> ExecuteAsync(ConversationToolCall call, CancellationToken cancellationToken)
            => ValueTask.FromResult(ConversationToolResult.Success("ok", structuredJson));

        public void Dispose() { }
    }

    private sealed class DescribedTool(string name, string description, string schema) : IConversationTool
    {
        public ConversationToolDescriptor Descriptor { get; } = new(name, name, description, schema);

        public ValueTask<ConversationToolResult> ExecuteAsync(ConversationToolCall call, CancellationToken cancellationToken)
            => ValueTask.FromResult(ConversationToolResult.Success("ok"));

        public void Dispose() { }
    }

    private sealed class RecordingStreamLlmService(IReadOnlyList<string> replies) : IStreamLLMService
    {
        private int _index;

        public List<IReadOnlyList<ChatMessage>> RecordedPrompts { get; } = [];

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new LlmCompletionResult { Text = NextReply() });

        public async IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            RecordedPrompts.Add(messages.ToArray());
            await Task.Yield();
            yield return new LlmTextChunk { Text = NextReply(), Kind = LlmChunkKind.Text, IsFinal = true };
        }

        private string NextReply() => _index < replies.Count ? replies[_index++] : "默认回复";

        public void Dispose() { }
    }

    private sealed class CancelOnTurnLlmService(int cancelAtCall, CancellationTokenSource cts) : IStreamLLMService
    {
        private int _calls;

        public List<IReadOnlyList<ChatMessage>> RecordedPrompts { get; } = [];

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => throw new NotSupportedException();

        public async IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            int call = Interlocked.Increment(ref _calls);
            RecordedPrompts.Add(messages.ToArray());
            await Task.Yield();
            if (call == cancelAtCall)
            {
                await cts.CancelAsync();
                ct.ThrowIfCancellationRequested();
            }
            yield return new LlmTextChunk { Text = $"A{call}", Kind = LlmChunkKind.Text, IsFinal = true };
        }

        public void Dispose() { }
    }

    private sealed class SingleToolRoundLlmService(string toolName, string argsJson, string finalAnswer) : IToolCallingStreamLLMService
    {
        public List<LlmToolTurnRequest> Requests { get; } = [];

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            Requests.Add(request);
            await Task.Yield();
            if (Requests.Count == 1)
                yield return new LlmToolCallEvent("call-1", toolName, argsJson);
            else
                yield return new LlmTurnTextDelta(finalAnswer);
            yield return new LlmTurnCompletedEvent(PromptTokens: 64, CompletionTokens: 16, TotalTokens: 80);
        }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => throw new NotSupportedException();

        public IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            CancellationToken ct = default)
            => throw new NotSupportedException();

        public void Dispose() { }
    }

    private sealed class MultiTurnToolLlmService(string toolName, string argsJson, IReadOnlyList<string> answers) : IToolCallingStreamLLMService
    {
        private int _turnIndex;
        private bool _expectingToolResult;

        public List<IReadOnlyList<ChatMessage>> FirstRoundPrompts { get; } = [];

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.Yield();
            if (!_expectingToolResult)
            {
                FirstRoundPrompts.Add(request.Messages.ToArray());
                _expectingToolResult = true;
                yield return new LlmToolCallEvent($"call-{_turnIndex + 1}", toolName, argsJson);
            }
            else
            {
                _expectingToolResult = false;
                yield return new LlmTurnTextDelta(answers[_turnIndex++]);
            }
            yield return new LlmTurnCompletedEvent();
        }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => throw new NotSupportedException();

        public IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            CancellationToken ct = default)
            => throw new NotSupportedException();

        public void Dispose() { }
    }

    private sealed class TwoTurnToolVerifyLlmService(string toolName, string argsJson) : IToolCallingStreamLLMService
    {
        public List<LlmToolTurnRequest> Requests { get; } = [];

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            Requests.Add(request);
            await Task.Yield();
            if (Requests.Count == 1)
                yield return new LlmToolCallEvent("call-dump", toolName, argsJson);
            else if (Requests.Count == 2)
                yield return new LlmTurnTextDelta("已收到大数据");
            else
                yield return new LlmTurnTextDelta("第二轮完成");
            yield return new LlmTurnCompletedEvent(PromptTokens: 200, CompletionTokens: 20, TotalTokens: 220);
        }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => throw new NotSupportedException();

        public IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            CancellationToken ct = default)
            => throw new NotSupportedException();

        public void Dispose() { }
    }

    private sealed class TwoRoundToolLoopLlmService(string tool1, string tool2) : IToolCallingStreamLLMService
    {
        public List<LlmToolTurnRequest> Requests { get; } = [];

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            Requests.Add(request);
            await Task.Yield();
            if (Requests.Count == 1)
                yield return new LlmToolCallEvent("c1", tool1, "{}");
            else if (Requests.Count == 2)
                yield return new LlmToolCallEvent("c2", tool2, "{}");
            else
                yield return new LlmTurnTextDelta("两步完成");
            yield return new LlmTurnCompletedEvent();
        }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => throw new NotSupportedException();

        public IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            CancellationToken ct = default)
            => throw new NotSupportedException();

        public void Dispose() { }
    }

    private sealed class UsageReportingToolLlmService(int promptTokens) : IToolCallingStreamLLMService
    {
        public List<LlmToolTurnRequest> Requests { get; } = [];

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            Requests.Add(request);
            await Task.Yield();
            yield return new LlmTurnTextDelta("好");
            yield return new LlmTurnCompletedEvent(PromptTokens: promptTokens, CompletionTokens: 4, TotalTokens: promptTokens + 4);
        }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => throw new NotSupportedException();

        public IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            CancellationToken ct = default)
            => throw new NotSupportedException();

        public void Dispose() { }
    }
}
