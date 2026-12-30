using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Internal.Execution;
using VoiceBox.Assistant.Conversation.Internal.History;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.Context;

/// <summary>
/// 聚合单会话的上下文状态、token 预算校准、观察者异步派发与后台滚动摘要压缩，
/// 作为会话历史与上下文演进的唯一协调入口。
/// </summary>
internal sealed class ConversationContextManager : IAsyncDisposable
{
    private readonly ConversationHistoryStore _history;
    private readonly TokenBudgetTracker _budget;
    private readonly TurnObserverDispatcher _observerDispatcher;
    private readonly ConversationCompactionCoordinator _compaction;

    public ConversationContextManager(
        string conversationId,
        LlmConversationOptions options,
        ITokenEstimator? tokenEstimator,
        IReadOnlyList<IConversationTurnObserver> observers,
        IConversationCompactor? compactor,
        ConversationSessionSnapshot? initialSnapshot,
        ILogger logger,
        int toolTranscriptRetentionTurns = 0,
        int maxPersistedToolResultBytes = 8 * 1024,
        TimeSpan? observerDrainTimeout = null,
        TimeSpan? cancelGracePeriod = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(observers);
        ArgumentNullException.ThrowIfNull(logger);

        _budget = new TokenBudgetTracker(tokenEstimator);
        _observerDispatcher = new TurnObserverDispatcher(observers, logger, observerDrainTimeout, cancelGracePeriod);
        _history = new ConversationHistoryStore(
            options.SystemPrompt,
            options.MaxHistoryTurns,
            toolTranscriptRetentionTurns,
            maxPersistedToolResultBytes,
            options.Context.MaxContextTokens,
            _budget,
            conversationId,
            options.Context.MaxSummaryTokens,
            _observerDispatcher);

        if (initialSnapshot is not null)
            InitialTurnOrdinal = _history.RestoreSnapshot(initialSnapshot);

        _compaction = new ConversationCompactionCoordinator(conversationId, _history, compactor, options.Context, logger, cancelGracePeriod);
    }

    /// <summary>从快照恢复后的最大已用轮次号（无快照时为 0），供会话初始化单调轮次计数器。</summary>
    public long InitialTurnOrdinal { get; }

    public int? MaxContextTokens => _history.MaxContextTokens;

    public int ToolDefinitionsRawTokens => _history.ToolDefinitionsRawTokens;

    public int CommittedResponseTurnCount => _history.CommittedResponseTurnCount;

    public TokenBudgetTracker Budget => _budget;

    public void SetToolDefinitions(IReadOnlyList<LlmToolDefinition> definitions)
        => _history.SetToolDefinitionsRawTokens(definitions.Count == 0 ? 0 : _budget.EstimateRawToolDefinitions(definitions));

    public void ClearToolDefinitions() => _history.SetToolDefinitionsRawTokens(0);

    public (IReadOnlyList<ChatMessage> CommittedHistory, string? RollingSummary) GetContextSnapshot() => _history.GetContextSnapshot();

    public IReadOnlyList<ChatMessage> GetCommittedTranscriptCopy() => _history.GetCommittedTranscriptCopy();

    /// <summary>
    /// 准备新一轮请求：若已超硬预算先短暂等待/触发压缩，随后记录 pending 用户消息并按预算构造无副作用本轮 prompt 视图。
    /// </summary>
    public async Task<ChatMessage[]> PrepareTurnAsync(
        long turnId,
        Guid requestId,
        string userText,
        string? systemStableContext,
        string? turnEphemeralContext,
        CancellationToken cancellationToken)
    {
        await _compaction.EnsureWithinBudgetAsync(userText, systemStableContext, turnEphemeralContext, cancellationToken).ConfigureAwait(false);
        _history.AddUserMessage(turnId, requestId, userText, systemStableContext, turnEphemeralContext, out ChatMessage[] prompt);
        return prompt;
    }

    public bool CommitTurn(long turnId, string assistantText, TurnTokenUsage? usage)
    {
        if (usage is { PromptTokens: > 0, RawEstimatedPromptTokens: > 0 } u)
            _budget.RecordActualPromptUsage(u.RawEstimatedPromptTokens, u.PromptTokens);

        if (!_history.CommitGeneratedResponse(turnId, assistantText, out _, out _))
            return false;

        _compaction.ScheduleIfNeeded();
        return true;
    }

    public void RollbackTurn(long turnId) => _history.RemoveUnansweredUserMessage(turnId);

    public void RecordToolActivity(long turnId, string callId, ConversationToolId toolId, ConversationToolResultKind kind)
        => _history.RecordToolActivity(turnId, callId, toolId, kind);

    public void RecordToolExchange(long turnId, IReadOnlyList<ChatMessage> toolMessages) => _history.RecordToolExchange(turnId, toolMessages);

    public bool RecordBackgroundResult(long turnId, string assistantText, IReadOnlyList<ChatMessage> toolMessages)
    {
        if (!_history.RecordBackgroundResult(turnId, assistantText, toolMessages, out _, out _))
            return false;

        _compaction.ScheduleIfNeeded();
        return true;
    }

    public ConversationSessionSnapshot ExportSnapshot(long lastTurnId) => _history.ExportSnapshot(lastTurnId);

    public void ResumeBackgroundWork() => _compaction.Resume();

    public Task PauseBackgroundWorkAsync() => _compaction.PauseAsync();

    public async ValueTask DisposeAsync()
    {
        await _compaction.DisposeAsync().ConfigureAwait(false);
        await _observerDispatcher.DisposeAsync().ConfigureAwait(false);
    }
}
