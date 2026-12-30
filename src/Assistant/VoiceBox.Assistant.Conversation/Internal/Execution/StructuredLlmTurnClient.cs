using System.Runtime.CompilerServices;
using System.Text.Json;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Internal.Tools;
using VoiceBox.Core.Services.LLMService;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.Execution;

/// <summary>Runs one model round and maps the provider-neutral structured LLM contract into executor events.</summary>
internal sealed class StructuredLlmTurnClient(IToolCallingStreamLLMService service)
{
    private readonly IToolCallingStreamLLMService _service = service ?? throw new ArgumentNullException(nameof(service));

    public async IAsyncEnumerable<ModelTurnEvent> RunAsync(
        IReadOnlyList<ChatMessage> transcript,
        ToolCatalogSnapshot catalog,
        ModelGenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        LlmToolChoice? choice = null)
    {
        var request = new LlmToolTurnRequest(transcript, catalog.ModelDefinitions, options.ToProviderOptions(), choice);
        List<VisibleTextDelta>? pending = null;
        bool called = false;
        await foreach (LlmTurnEvent turnEvent in _service
            .StreamTurnAsync(request, cancellationToken)
            .WithCancellation(cancellationToken)
            .ConfigureAwait(false))
        {
            switch (turnEvent)
            {
                case LlmTurnTextDelta { Kind: LlmChunkKind.Thinking } thinking:
                    yield return new ThinkingDelta(thinking.Text);
                    break;
                case LlmTurnTextDelta text when request.ToolChoice.MustCall && !called:
                    // Don't speak an unverified answer if a provider ignores a required call.
                    (pending ??= []).Add(new VisibleTextDelta(text.Text));
                    break;
                case LlmTurnTextDelta text:
                    yield return new VisibleTextDelta(text.Text);
                    break;
                case LlmToolCallEvent call:
                    if (!request.ToolChoice.Allows(call.ToolName))
                        throw new InvalidOperationException("The provider violated the tool selection policy.");
                    ToolCall resolved = Resolve(call, catalog);
                    called = true;
                    if (pending is not null)
                    {
                        foreach (var delta in pending)
                            yield return delta;
                        pending = null;
                    }
                    yield return new ModelTurnToolCall(resolved);
                    break;
                case LlmTurnCompletedEvent completed:
                    yield return new ModelTurnCompleted(completed.PromptTokens, completed.CompletionTokens, completed.TotalTokens);
                    break;
                default:
                    throw new InvalidOperationException($"Unsupported provider turn event '{turnEvent.GetType().Name}'.");
            }
        }
        if (request.ToolChoice.MustCall && !called)
            throw new InvalidOperationException("The provider omitted a required tool call.");
    }

    private static ToolCall Resolve(LlmToolCallEvent call, ToolCatalogSnapshot catalog)
    {
        if (string.IsNullOrWhiteSpace(call.CallId))
            throw new InvalidOperationException("The provider returned a tool call without a call id.");
        if (!catalog.TryGetByExposedName(call.ToolName, out ToolCatalogEntry? tool))
            throw new InvalidOperationException($"The model requested unknown tool '{call.ToolName}'.");

        using JsonDocument document = JsonDocument.Parse(string.IsNullOrWhiteSpace(call.ArgumentsJson) ? "{}" : call.ArgumentsJson);
        (JsonElement arguments, ConversationToolExecutionPreference preference, bool isCloned) =
            ToolExecutionPreferenceSchema.Extract(document.RootElement, tool.Descriptor.ExecutionPolicy);
        return new ToolCall(call.CallId, tool, arguments, preference, cloneArguments: !isCloned);
    }
}
