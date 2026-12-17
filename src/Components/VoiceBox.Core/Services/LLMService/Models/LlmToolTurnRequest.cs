using System.Collections.ObjectModel;

namespace VoiceBox.Core.Services.LLMService.Models;

/// <summary>一次支持结构化工具调用的 provider 请求。</summary>
public sealed class LlmToolTurnRequest
{
    // Preserve the previous constructor signature for already compiled consumers.
    public LlmToolTurnRequest(IEnumerable<ChatMessage> messages, IEnumerable<LlmToolDefinition> tools, LlmCompleteOptions? options)
        : this(messages, tools, options, null)
    {
    }

    public LlmToolTurnRequest(
        IEnumerable<ChatMessage> messages,
        IEnumerable<LlmToolDefinition> tools,
        LlmCompleteOptions? options = null,
        LlmToolChoice? toolChoice = null)
    {
        ArgumentNullException.ThrowIfNull(messages);
        ArgumentNullException.ThrowIfNull(tools);
        Messages = Array.AsReadOnly(messages.ToArray());
        Tools = Array.AsReadOnly(tools.ToArray());
        Options = options;
        ToolChoice = toolChoice ?? LlmToolChoice.Auto;
        if (ToolChoice.MustCall && !Tools.Any(tool => tool is not null && ToolChoice.Allows(tool.Name)))
            throw new ArgumentException("A required tool must exist in the current tool catalog.", nameof(toolChoice));
    }

    public ReadOnlyCollection<ChatMessage> Messages { get; }

    public ReadOnlyCollection<LlmToolDefinition> Tools { get; }

    public LlmCompleteOptions? Options { get; }

    public LlmToolChoice ToolChoice { get; }
}
