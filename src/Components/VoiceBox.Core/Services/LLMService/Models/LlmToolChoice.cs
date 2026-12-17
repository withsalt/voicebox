namespace VoiceBox.Core.Services.LLMService.Models;

/// <summary>一次模型推理的工具选择约束。指定工具时使用模型可见的名称。</summary>
public sealed record LlmToolChoice
{
    private LlmToolChoice(bool allowTools, bool mustCall, string? toolName = null)
    {
        AllowTools = allowTools;
        MustCall = mustCall;
        ToolName = toolName;
    }

    public static LlmToolChoice Auto { get; } = new(true, false);
    public static LlmToolChoice None { get; } = new(false, false);
    public static LlmToolChoice Required { get; } = new(true, true);

    public static LlmToolChoice Specific(string toolName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(toolName);
        return new(true, true, toolName);
    }

    public bool AllowTools { get; }
    public bool MustCall { get; }
    public string? ToolName { get; }

    public bool Allows(string name) => AllowTools && (ToolName is null || ToolName == name);
}
