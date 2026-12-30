namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 会话上下文的 token 预算与滚动压缩参数。
/// </summary>
public sealed class ConversationContextOptions
{
    /// <summary>
    /// 发给模型的上下文 token 预算上限（不含模型输出）。null 表示不启用 token 预算裁剪，仅按 <see cref="LlmConversationOptions.MaxHistoryTurns"/> 裁剪。
    /// </summary>
    public int? MaxContextTokens { get; set; }

    /// <summary>
    /// 触发后台滚动压缩的上下文 token 占比阈值（相对于 <see cref="MaxContextTokens"/>），范围 (0, 1]，默认 0.70。
    /// </summary>
    public double CompactionTriggerRatio { get; set; } = 0.70;

    /// <summary>
    /// 触发后台滚动压缩的已提交轮次阈值。null 表示仅依据 token 水位或接近 <see cref="LlmConversationOptions.MaxHistoryTurns"/> 触发。
    /// </summary>
    public int? CompactionTriggerTurns { get; set; }

    /// <summary>
    /// 滚动压缩时在活动窗口内保留的最近原始对话轮数，默认 4。
    /// </summary>
    public int MinRecentVerbatimTurns { get; set; } = 4;

    /// <summary>
    /// 滚动摘要的目标最大 token 数，用于提示压缩器并限制摘要自身不膨胀，默认 600。
    /// </summary>
    public int MaxSummaryTokens { get; set; } = 600;

    /// <summary>
    /// 单次后台压缩任务的超时时间，默认 30 秒。
    /// </summary>
    public TimeSpan CompactionTimeout { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>
    /// 当本轮预估上下文已超出 <see cref="MaxContextTokens"/> 时，发给模型前等待压缩完成的最长时长；超时后执行硬预算裁剪。默认 2 秒。
    /// </summary>
    public TimeSpan OverBudgetCompactionWaitTimeout { get; set; } = TimeSpan.FromSeconds(2);

    internal ConversationContextOptions Clone()
    {
        var clone = new ConversationContextOptions
        {
            MaxContextTokens = MaxContextTokens,
            CompactionTriggerRatio = CompactionTriggerRatio,
            CompactionTriggerTurns = CompactionTriggerTurns,
            MinRecentVerbatimTurns = MinRecentVerbatimTurns,
            MaxSummaryTokens = MaxSummaryTokens,
            CompactionTimeout = CompactionTimeout,
            OverBudgetCompactionWaitTimeout = OverBudgetCompactionWaitTimeout,
        };
        Validate(clone);
        return clone;
    }

    internal static void Validate(ConversationContextOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.MaxContextTokens is <= 0)
            throw new ArgumentOutOfRangeException(nameof(options.MaxContextTokens), "MaxContextTokens must be positive when specified.");
        if (!double.IsFinite(options.CompactionTriggerRatio) || options.CompactionTriggerRatio <= 0d || options.CompactionTriggerRatio > 1d)
            throw new ArgumentOutOfRangeException(nameof(options.CompactionTriggerRatio), "CompactionTriggerRatio must be in (0, 1].");
        if (options.CompactionTriggerTurns is <= 0)
            throw new ArgumentOutOfRangeException(nameof(options.CompactionTriggerTurns), "CompactionTriggerTurns must be positive when specified.");
        if (options.MinRecentVerbatimTurns < 1)
            throw new ArgumentOutOfRangeException(nameof(options.MinRecentVerbatimTurns), "MinRecentVerbatimTurns must be >= 1.");
        if (options.MaxSummaryTokens < 64)
            throw new ArgumentOutOfRangeException(nameof(options.MaxSummaryTokens), "MaxSummaryTokens must be >= 64.");
        if (options.CompactionTimeout <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(options.CompactionTimeout), "CompactionTimeout must be > 0.");
        if (options.OverBudgetCompactionWaitTimeout < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(options.OverBudgetCompactionWaitTimeout), "OverBudgetCompactionWaitTimeout must be >= 0.");
        if (options.MaxContextTokens is int maxTokens && options.MaxSummaryTokens >= maxTokens)
            throw new ArgumentOutOfRangeException(nameof(options.MaxSummaryTokens), "MaxSummaryTokens must be less than MaxContextTokens.");
        if (options.CompactionTriggerTurns is int triggerTurns && triggerTurns <= options.MinRecentVerbatimTurns)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options.CompactionTriggerTurns),
                "CompactionTriggerTurns must be greater than MinRecentVerbatimTurns.");
        }
    }
}
