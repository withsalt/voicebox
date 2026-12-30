using System.Runtime.CompilerServices;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Internal.Execution;
using VoiceBox.Assistant.Conversation.Internal.Tools;
using VoiceBox.Core.Services.LLMService;
using VoiceBox.Core.Services.LLMService.Models;
using Xunit;

namespace VoiceBox.Assistant.Conversation.Tests;

public sealed class ConversationToolRuntimeAndSchemaTests
{
    [Fact]
    public async Task ToolArgumentValidator_AfterRestartWithUpdatedSchema_UsesNewSchema()
    {
        string schemaV1 = "{\"type\":\"object\",\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"],\"additionalProperties\":false}";
        string schemaV2 = "{\"type\":\"object\",\"properties\":{\"keyword\":{\"type\":\"string\"}},\"required\":[\"keyword\"],\"additionalProperties\":false}";
        var provider = new DynamicSchemaToolProvider("srv", "search", schemaV1);
        await using var runtime = new ConversationToolRuntime(
            [],
            [new ToolProviderRegistration(provider, Owned: true)],
            approvalPolicy: null,
            validateArguments: true,
            NullLogger.Instance);

        ToolCatalogSnapshot catalog1 = await runtime.StartAsync(CancellationToken.None);
        ToolCatalogEntry entry1 = Assert.Single(catalog1.Tools);
        using (JsonDocument doc1 = JsonDocument.Parse("{\"query\":\"hello\"}"))
        {
            Assert.Null(runtime.ValidateArguments(new ToolCall("c1", entry1, doc1.RootElement, ConversationToolExecutionPreference.Foreground)));
        }

        await runtime.StopAsync();
        provider.SchemaJson = schemaV2;

        ToolCatalogSnapshot catalog2 = await runtime.StartAsync(CancellationToken.None);
        ToolCatalogEntry entry2 = Assert.Single(catalog2.Tools);
        using (JsonDocument validV2 = JsonDocument.Parse("{\"keyword\":\"hello\"}"))
        {
            Assert.Null(runtime.ValidateArguments(new ToolCall("c2", entry2, validV2.RootElement, ConversationToolExecutionPreference.Foreground)));
        }
        using (JsonDocument invalidV2 = JsonDocument.Parse("{\"query\":\"hello\"}"))
        {
            Assert.NotNull(runtime.ValidateArguments(new ToolCall("c3", entry2, invalidV2.RootElement, ConversationToolExecutionPreference.Foreground)));
        }
    }

    [Fact]
    public void ToolExecutionPreferenceSchema_AddTo_HandlesNullPropertiesAndExistingExecutionKey()
    {
        string withNullProps = ToolExecutionPreferenceSchema.AddTo("{\"type\":\"object\",\"properties\":null}", ConversationToolExecutionPolicy.ModelChoice);
        using (JsonDocument doc = JsonDocument.Parse(withNullProps))
        {
            Assert.Equal(JsonValueKind.Object, doc.RootElement.GetProperty("properties").ValueKind);
            Assert.True(doc.RootElement.GetProperty("properties").TryGetProperty("__execution", out _));
        }

        string withDuplicateKey = ToolExecutionPreferenceSchema.AddTo(
            "{\"type\":\"object\",\"properties\":{\"__execution\":{\"type\":\"integer\"},\"x\":{\"type\":\"string\"}}}",
            ConversationToolExecutionPolicy.ForegroundOnly);
        using (JsonDocument doc = JsonDocument.Parse(withDuplicateKey))
        {
            JsonElement props = doc.RootElement.GetProperty("properties");
            int executionCount = props.EnumerateObject().Count(static p => p.NameEquals("__execution"));
            Assert.Equal(1, executionCount);
            Assert.Equal("string", props.GetProperty("__execution").GetProperty("type").GetString());
            Assert.True(props.TryGetProperty("x", out _));
        }
    }

    [Fact]
    public void ConversationToolsBuilder_NullLocalToolDescriptor_ThrowsInvalidOperationException()
    {
        var builder = new ConversationBuilder(new FakeToolCallingLlmService())
            .UseTools(tools => tools.AddTool(new NullDescriptorTool()));

        Assert.Throws<InvalidOperationException>(() => builder.Build());
    }

    [Fact]
    public void ConversationBuilder_ReentrantUseTools_ThrowsInvalidOperationException()
    {
        var builder = new ConversationBuilder(new FakeToolCallingLlmService());

        Assert.Throws<InvalidOperationException>(() => builder.UseTools(_ => builder.UseTools(__ => { })));
    }

    [Fact]
    public async Task StructuredLlmTurnClient_PropagatesCancellationToCustomAsyncEnumerable()
    {
        using var cts = new CancellationTokenSource();
        var llm = new CustomEnumerableLlmService();
        var client = new StructuredLlmTurnClient(llm);
        var descriptor = new ConversationToolDescriptor("ping", "Ping", "Ping", "{\"type\":\"object\"}");
        var catalog = new ToolCatalogSnapshot([new ConversationToolDefinition(new ConversationToolId("local", "ping"), descriptor)]);

        await foreach (ModelTurnEvent _ in client.RunAsync([], catalog, new ModelGenerationOptions(), cts.Token))
        {
        }

        Assert.Equal(cts.Token, llm.ObservedEnumeratorToken);
    }

    private sealed class DynamicSchemaToolProvider(string alias, string toolName, string schemaJson) : IConversationToolProvider
    {
        public string SchemaJson { get; set; } = schemaJson;

        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;

        public ValueTask<IReadOnlyList<ConversationToolDefinition>> GetToolsAsync(CancellationToken cancellationToken = default)
        {
            var descriptor = new ConversationToolDescriptor(toolName, toolName, "desc", SchemaJson);
            IReadOnlyList<ConversationToolDefinition> list = [new ConversationToolDefinition(new ConversationToolId(alias, toolName), descriptor)];
            return ValueTask.FromResult(list);
        }

        public ValueTask<ConversationToolResult> InvokeAsync(ConversationToolCall call, CancellationToken cancellationToken = default)
            => ValueTask.FromResult(ConversationToolResult.Success("ok"));

        public Task StopAsync() => Task.CompletedTask;

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class NullDescriptorTool : IConversationTool
    {
        public ConversationToolDescriptor Descriptor => null!;

        public ValueTask<ConversationToolResult> ExecuteAsync(ConversationToolCall call, CancellationToken cancellationToken)
            => ValueTask.FromResult(ConversationToolResult.Success("ok"));

        public void Dispose() { }
    }

    private sealed class FakeToolCallingLlmService : IToolCallingStreamLLMService
    {
        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new LlmCompletionResult { Text = string.Empty });

        public async IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.CompletedTask;
            yield break;
        }

        public async IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.CompletedTask;
            yield return new LlmTurnCompletedEvent();
        }

        public void Dispose() { }
    }

    private sealed class CustomEnumerableLlmService : IToolCallingStreamLLMService
    {
        public CancellationToken ObservedEnumeratorToken { get; private set; }

        public Task<LlmCompletionResult> CompleteAsync(IReadOnlyList<ChatMessage> messages, LlmCompleteOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new LlmCompletionResult { Text = string.Empty });

        public async IAsyncEnumerable<LlmTextChunk> StreamAsync(
            IReadOnlyList<ChatMessage> messages,
            LlmCompleteOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.CompletedTask;
            yield break;
        }

        public IAsyncEnumerable<LlmTurnEvent> StreamTurnAsync(LlmToolTurnRequest request, CancellationToken ct = default)
            => new TokenCapturingEnumerable(token => ObservedEnumeratorToken = token);

        public void Dispose() { }

        private sealed class TokenCapturingEnumerable(Action<CancellationToken> onEnumerate) : IAsyncEnumerable<LlmTurnEvent>
        {
            public IAsyncEnumerator<LlmTurnEvent> GetAsyncEnumerator(CancellationToken cancellationToken = default)
            {
                onEnumerate(cancellationToken);
                return new EmptyEnumerator();
            }
        }

        private sealed class EmptyEnumerator : IAsyncEnumerator<LlmTurnEvent>
        {
            public LlmTurnEvent Current => default!;

            public ValueTask<bool> MoveNextAsync() => ValueTask.FromResult(false);

            public ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }
}
