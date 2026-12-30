using VoiceBox.Core.Services.LlmService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.Context;

/// <summary>
/// 统一估算消息/文本与工具定义 token 数。使用内置启发式估算器时依据 provider 实测 PromptTokens 做有界 EMA 校准；
/// 当调用方注入自定义 <see cref="ITokenEstimator"/> 时完全信任其结果，不做二次缩放。
/// </summary>
internal sealed class TokenBudgetTracker
{
    private const int PerToolDefinitionOverheadTokens = 16;
    private const double EmaAlpha = 0.30;
    private const double MinCalibrationScale = 0.50;
    private const double MaxCalibrationScale = 2.00;
    private const int MinCalibrationSampleTokens = 32;

    private readonly ITokenEstimator _estimator;
    private readonly bool _calibrateWithProviderUsage;
    private double _calibrationScale = 1.0;

    public TokenBudgetTracker(ITokenEstimator? customEstimator = null)
    {
        _estimator = customEstimator ?? HeuristicTokenEstimator.Shared;
        _calibrateWithProviderUsage = customEstimator is null;
    }

    internal double CalibrationScale => Volatile.Read(ref _calibrationScale);

    public int EstimateRawText(string text) => Math.Max(0, _estimator.EstimateTextTokens(text));

    public int EstimateRawMessage(ChatMessage message) => Math.Max(1, _estimator.EstimateMessageTokens(message));

    public int EstimateRawMessages(IReadOnlyList<ChatMessage> messages)
    {
        int total = 0;
        for (int i = 0; i < messages.Count; i++)
            total += EstimateRawMessage(messages[i]);
        return total;
    }

    public int EstimateRawToolDefinitions(IReadOnlyList<LlmToolDefinition> definitions)
    {
        int total = 0;
        for (int i = 0; i < definitions.Count; i++)
        {
            LlmToolDefinition definition = definitions[i];
            total += PerToolDefinitionOverheadTokens
                + EstimateRawText(definition.Name)
                + EstimateRawText(definition.Description)
                + EstimateRawText(definition.InputSchemaJson);
        }
        return total;
    }

    public int Scale(int rawTokens)
    {
        if (rawTokens <= 0 || !_calibrateWithProviderUsage)
            return Math.Max(0, rawTokens);

        double scale = Volatile.Read(ref _calibrationScale);
        return Math.Max(1, (int)Math.Ceiling(rawTokens * scale));
    }

    public int EstimateText(string text) => Scale(EstimateRawText(text));

    public int EstimateMessage(ChatMessage message) => Scale(EstimateRawMessage(message));

    public int EstimateMessages(IReadOnlyList<ChatMessage> messages) => Scale(EstimateRawMessages(messages));

    public void RecordActualPromptUsage(int rawEstimatedPromptTokens, int actualPromptTokens)
    {
        if (!_calibrateWithProviderUsage)
            return;
        if (rawEstimatedPromptTokens < MinCalibrationSampleTokens || actualPromptTokens < MinCalibrationSampleTokens)
            return;

        double observed = Math.Clamp((double)actualPromptTokens / rawEstimatedPromptTokens, MinCalibrationScale, MaxCalibrationScale);
        double current = Volatile.Read(ref _calibrationScale);
        double updated = Math.Clamp(current * (1.0 - EmaAlpha) + observed * EmaAlpha, MinCalibrationScale, MaxCalibrationScale);
        Volatile.Write(ref _calibrationScale, updated);
    }
}
