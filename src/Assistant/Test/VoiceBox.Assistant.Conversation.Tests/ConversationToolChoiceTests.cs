using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Core.Services.LLMService;
using VoiceBox.Core.Services.LLMService.Models;
using Xunit;

namespace VoiceBox.Assistant.Conversation.Tests;

public sealed class ConversationToolChoiceTests
{
    [Fact]
    public async Task SelectionIsPerUserRequestAndFollowUpIsAutomatic()
    {
        using var service = new ScriptedService();
        var tool = new StockTool();
        await using var session = new ConversationBuilder(service)
            .UseTools(tools =>
            {
                tools.AddTool(tool);
                tools.UseOptions(options =>
                {
                    options.StrictToolArguments = true;
                    options.ToolChoice = LlmToolChoice.None;
                    options.ToolChoicePolicy = new StockPolicy();
                });
            })
            .Build();

        await ((IConversationLifecycle)session).StartAsync();
        var answer = await session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "stock")).ToListAsync();
        Assert.Equal("7326", Assert.IsType<ConversationCompleted>(answer[^1]).Text);
        Assert.Equal(1, tool.Executions);
        Assert.Equal(2, service.Requests.Count);
        Assert.Equal(LlmToolChoice.Specific("local__stock"), service.Requests[0].ToolChoice);
        Assert.Equal(LlmToolChoice.Auto, service.Requests[1].ToolChoice);
        Assert.All(service.Requests, request => Assert.True(Assert.Single(request.Tools).Strict));
        var result = Assert.IsType<ToolResultContent>(Assert.Single(service.Requests[1].Messages[^1].Content));
        Assert.Contains("7326", result.ResultJson);

        await session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "hello")).ToListAsync();
        Assert.Equal(LlmToolChoice.None, service.Requests[2].ToolChoice);
        Assert.Equal(1, tool.Executions);
    }

    [Theory]
    [InlineData("no-call")]
    [InlineData("wrong-name")]
    [InlineData("disabled")]
    public async Task ProviderCannotBypassSelectionOrSpeakUnverifiedAnswers(string mode)
    {
        using var service = new ScriptedService(mode);
        var tool = new StockTool();
        await using var session = new ConversationBuilder(service)
            .UseTools(tools =>
            {
                tools.AddTool(tool);
                tools.UseOptions(options => options.ToolChoice = mode == "disabled" ? LlmToolChoice.None : LlmToolChoice.Required);
            })
            .Build();
        await ((IConversationLifecycle)session).StartAsync();

        await using var stream = session.StreamAsync(new ConversationRequest(Guid.NewGuid(), "stock")).GetAsyncEnumerator();
        await Assert.ThrowsAsync<InvalidOperationException>(() => stream.MoveNextAsync().AsTask());
        Assert.Equal(0, tool.Executions);
    }

    private sealed class StockPolicy : IConversationToolChoicePolicy
    {
        public LlmToolChoice? Select(string userText, IReadOnlyList<LlmToolDefinition> tools) =>
            userText == "stock" ? LlmToolChoice.Specific(Assert.Single(tools).Name) : null;
    }

    private sealed class StockTool : IConversationTool
    {
        public ConversationToolDescriptor Descriptor { get; } = new("stock", "stock", "stock", """{"type":"object","additionalProperties":false}""");
        public int Executions { get; private set; }

        public ValueTask<ConversationToolResult> ExecuteAsync(ConversationToolCall call, CancellationToken cancellationToken)
        {
            Executions++;
            return ValueTask.FromResult(ConversationToolResult.Success("7326"));
        }

        public void Dispose() { }
    }

    private sealed class ScriptedService(string mode = "ok") : IToolCallingStreamLLMService
    {
        public List<LlmToolTurnRequest> Requests { get; } = [];

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.CompletedTask;
            Requests.Add(request);
            if (mode == "no-call")
                yield return new LlmTurnTextDelta("unverified");
            else if (Requests.Count == 1)
                yield return new LlmToolCallEvent("call1", mode == "wrong-name" ? "unknown" : "local__stock", "{}");
            else
                yield return new LlmTurnTextDelta("7326");
            yield return new LlmTurnCompletedEvent();
        }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
        {
            throw new NotSupportedException();
        }

        public IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            CancellationToken ct = default)
        {
            throw new NotSupportedException();
        }

        public void Dispose() { }
    }
}
