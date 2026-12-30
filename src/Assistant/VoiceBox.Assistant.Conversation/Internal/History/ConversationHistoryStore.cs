using System.Text;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Internal.Context;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.History;

/// <summary>
/// Owns one session's model transcript, rolling summary, and the pending/committed state of each turn.
/// Only the session context pipeline drives it; no external port can read or mutate a half-built turn.
/// </summary>
internal sealed class ConversationHistoryStore
{
    private const string StableContextHeader = "\n\n[稳定背景]\n";
    private const string RollingSummaryHeader = "\n\n[前情摘要]\n";
    private const string EphemeralContextPrefix = "[附加上下文]\n";
    private const string EphemeralUserSeparator = "\n\n[用户输入]\n";
    private const string TruncatedSuffix = "\n...[truncated]";
    private const int MaxBackgroundUpdateLogEntries = 64;

    private readonly object _lock = new();
    private readonly string _conversationId;
    private readonly string _systemPrompt;
    private readonly TokenBudgetTracker _budget;
    private readonly TurnObserverDispatcher? _observerDispatcher;
    private readonly List<ChatMessage> _history = new();
    private readonly List<ConversationTurnRecord> _turnRecords = new();
    private readonly List<ToolAuditRecord> _toolAuditTrail = new();
    private readonly Dictionary<long, ChatMessage> _turnUserMessages = new();
    private readonly HashSet<long> _committedResponseTurnIds = new();
    private readonly List<(long Seq, long TurnId)> _backgroundUpdateLog = new();
    private readonly int _maxHistoryTurns;
    private readonly int _maxAuditRecords;
    private readonly int _toolTranscriptRetentionTurns;
    private readonly int _maxPersistedToolResultBytes;
    private readonly int? _maxContextTokens;
    private readonly int _maxSummaryTokens;

    private string? _rollingSummary;
    private long _compactedThroughTurnId;
    private long _summaryVersion;
    private long _backgroundUpdateSeq;
    private int _staticToolDefinitionsRawTokens;

    public ConversationHistoryStore(
        string systemPrompt,
        int maxHistoryTurns,
        int toolTranscriptRetentionTurns = 0,
        int maxPersistedToolResultBytes = 8 * 1024,
        int? maxContextTokens = null,
        TokenBudgetTracker? budget = null,
        string conversationId = "",
        int maxSummaryTokens = 600,
        TurnObserverDispatcher? observerDispatcher = null)
    {
        if (maxHistoryTurns < 1)
            throw new ArgumentOutOfRangeException(nameof(maxHistoryTurns), "Max history turns must be >= 1.");
        if (toolTranscriptRetentionTurns < 0)
            throw new ArgumentOutOfRangeException(nameof(toolTranscriptRetentionTurns), "Tool transcript retention turns must be >= 0.");
        if (maxPersistedToolResultBytes < 1)
            throw new ArgumentOutOfRangeException(nameof(maxPersistedToolResultBytes), "Max persisted tool result bytes must be >= 1.");
        if (maxContextTokens is <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxContextTokens), "Max context tokens must be positive when specified.");
        if (maxSummaryTokens < 64)
            throw new ArgumentOutOfRangeException(nameof(maxSummaryTokens), "Max summary tokens must be >= 64.");

        _conversationId = conversationId ?? string.Empty;
        _systemPrompt = systemPrompt ?? string.Empty;
        _budget = budget ?? new TokenBudgetTracker();
        _observerDispatcher = observerDispatcher;
        _maxHistoryTurns = maxHistoryTurns;
        _maxAuditRecords = Math.Max(64, maxHistoryTurns * 16);
        _toolTranscriptRetentionTurns = toolTranscriptRetentionTurns;
        _maxPersistedToolResultBytes = maxPersistedToolResultBytes;
        _maxContextTokens = maxContextTokens;
        _maxSummaryTokens = maxSummaryTokens;
        _history.Add(ChatMessage.System(_systemPrompt));
    }

    public int? MaxContextTokens => _maxContextTokens;

    public int ToolDefinitionsRawTokens
    {
        get
        {
            lock (_lock)
                return _staticToolDefinitionsRawTokens;
        }
    }

    public int CommittedResponseTurnCount
    {
        get
        {
            lock (_lock)
                return _committedResponseTurnIds.Count;
        }
    }

    public void SetToolDefinitionsRawTokens(int rawTokens)
    {
        lock (_lock)
            _staticToolDefinitionsRawTokens = Math.Max(0, rawTokens);
    }

    /// <summary>在单次持锁内原子捕获已提交历史副本与当前滚动摘要，消除并发压缩导致的撕裂读。</summary>
    public (IReadOnlyList<ChatMessage> CommittedHistory, string? RollingSummary) GetContextSnapshot()
    {
        ChatMessage[] snapshot;
        string? summary;
        lock (_lock)
        {
            summary = _rollingSummary;
            int count = _history.Count - 1;
            if (count <= 0)
                return (Array.Empty<ChatMessage>(), summary);
            snapshot = new ChatMessage[count];
            _history.CopyTo(1, snapshot, 0, count);
        }

        for (int i = 0; i < snapshot.Length; i++)
            snapshot[i] = CopyMessage(snapshot[i]);
        return (Array.AsReadOnly(snapshot), summary);
    }

    /// <summary>
    /// 估算“工具定义 + 系统提示 + 滚动摘要 + 已提交历史 + 本轮新增内容”的 prompt 总 token 数，供发给模型前决定是否等待或触发压缩。
    /// </summary>
    public int EstimateProjectedPromptTokens(string userText, string? systemStableContext, string? turnEphemeralContext)
    {
        string? normalizedStable = NormalizeOptionalText(systemStableContext);
        string? normalizedEphemeral = NormalizeOptionalText(turnEphemeralContext);
        ChatMessage incomingUser = BuildPromptUserMessage(userText, normalizedEphemeral);
        int incomingRawTokens = _budget.EstimateRawMessage(incomingUser);

        lock (_lock)
        {
            int rawTotal = ComputeBaseSystemAndCommittedRawTokensLocked(normalizedStable) + incomingRawTokens;
            return _budget.Scale(rawTotal);
        }
    }

    /// <summary>
    /// 追加本轮 pending 用户消息并返回发送给模型的 prompt。
    /// 若设置了 <c>MaxContextTokens</c> 且超预算，仅对本轮返回的 prompt 做无副作用视图投影（不修改已提交历史，也不触发淘汰回调），
    /// 以确保取消或失败回滚时既有历史完整无损。
    /// </summary>
    public ChatMessage AddUserMessage(
        long turnId,
        Guid requestId,
        string userText,
        string? systemStableContext,
        string? turnEphemeralContext,
        out ChatMessage[] prompt)
    {
        var userMessage = ChatMessage.User(userText);
        int userRawTokens = _budget.EstimateRawMessage(userMessage);
        string? normalizedStable = NormalizeOptionalText(systemStableContext);
        string? normalizedEphemeral = NormalizeOptionalText(turnEphemeralContext);

        lock (_lock)
        {
            _history.Add(userMessage);
            _turnUserMessages[turnId] = userMessage;
            _turnRecords.Add(new ConversationTurnRecord(turnId, requestId, userMessage, AssistantMessage: null, [], [], RawBaseTokens: userRawTokens));
            prompt = BuildPromptLocked(normalizedStable, normalizedEphemeral, userText);
        }

        return userMessage;
    }

    /// <summary>
    /// Commits a completely generated turn: tool messages go between the user message and the
    /// spoken answer, then the assistant text (when non-empty). Empty or thinking-only replies
    /// still commit the user message and are trimmed by the same rules.
    /// </summary>
    public bool CommitGeneratedResponse(long turnId, string assistantText, out CommittedTurnSnapshot? committedTurn, out CommittedTurnSnapshot[] evictedTurns)
    {
        ChatMessage? assistantMessage = string.IsNullOrEmpty(assistantText) ? null : ChatMessage.Assistant(assistantText);
        int assistantRawTokens = assistantMessage is null ? 0 : _budget.EstimateRawMessage(assistantMessage);
        List<CommittedTurnSnapshot>? evicted = null;
        bool droppedCommitted = false;
        bool droppedEvicted = false;

        lock (_lock)
        {
            if (!_turnUserMessages.TryGetValue(turnId, out ChatMessage? userMessage) || !_committedResponseTurnIds.Add(turnId))
            {
                committedTurn = null;
                evictedTurns = [];
                return false;
            }

            if (!ContainsReferenceLocked(userMessage))
                _history.Add(userMessage);

            int turnRecordIndex = FindTurnRecordIndexLocked(turnId, userMessage);
            if (turnRecordIndex >= 0)
                AppendToolMessagesLocked(_turnRecords[turnRecordIndex].ToolMessages);

            if (assistantMessage is not null)
                _history.Add(assistantMessage);

            DateTimeOffset committedAt = DateTimeOffset.UtcNow;
            ConversationTurnRecord updatedRecord;
            if (turnRecordIndex == -1)
            {
                int userRawTokens = _budget.EstimateRawMessage(userMessage);
                updatedRecord = new ConversationTurnRecord(
                    turnId,
                    Guid.Empty,
                    userMessage,
                    assistantMessage,
                    [],
                    [],
                    committedAt,
                    userRawTokens + assistantRawTokens,
                    RawToolTokens: 0);
                _turnRecords.Add(updatedRecord);
            }
            else
            {
                ConversationTurnRecord existing = _turnRecords[turnRecordIndex];
                updatedRecord = existing with
                {
                    AssistantMessage = assistantMessage,
                    CommittedAtUtc = committedAt,
                    RawBaseTokens = existing.RawBaseTokens + assistantRawTokens,
                };
                _turnRecords[turnRecordIndex] = updatedRecord;
            }

            _turnUserMessages.Remove(turnId);
            committedTurn = CreateSnapshot(updatedRecord, isBackgroundUpdate: false);

            // Even an empty assistant reply commits the user message, so trimming must run
            // unconditionally to keep a long-running session bounded.
            TrimHistoryAfterCommitLocked(ref evicted);

            evictedTurns = evicted is null ? [] : evicted.ToArray();
            if (_observerDispatcher is not null)
            {
                // 在状态锁内非阻塞按全局提交顺序入队，确保观察者绝不看到先 Evicted 后 Committed 的因果倒序。
                droppedCommitted = !_observerDispatcher.TryEnqueueCommitted(committedTurn);
                if (evictedTurns.Length > 0)
                    droppedEvicted = !_observerDispatcher.TryEnqueueEvicted(evictedTurns);
            }
        }

        if (droppedCommitted)
            _observerDispatcher?.LogDropped("committed");
        if (droppedEvicted)
            _observerDispatcher?.LogDropped("evicted");

        return true;
    }

    /// <summary>
    /// Removes an unanswered turn. Every exit path that did not commit the turn calls this;
    /// committed turns are never rolled back by a later enumerator disposal.
    /// </summary>
    public void RemoveUnansweredUserMessage(long turnId)
    {
        lock (_lock)
        {
            if (_committedResponseTurnIds.Contains(turnId))
                return;

            if (!_turnUserMessages.TryGetValue(turnId, out ChatMessage? userMessage))
                return;

            RemoveReferenceLocked(userMessage);
            _turnUserMessages.Remove(turnId);
            RemovePendingTurnRecordLocked(turnId, userMessage);
        }
    }

    /// <summary>
    /// Records the outcome of one tool call for the audit trail. A call keeps one entry: a later terminal
    /// outcome replaces an earlier acknowledgement, never the other way round.
    /// </summary>
    public void RecordToolActivity(long turnId, string callId, ConversationToolId toolId, ConversationToolResultKind kind)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(callId);
        lock (_lock)
        {
            var entry = new ToolAuditRecord(turnId, callId, toolId, kind);
            int index = FindLastTurnRecordIndexLocked(turnId);
            if (index < 0)
            {
                RecordToolAuditEntryLocked(entry);
                return;
            }

            ConversationTurnRecord record = _turnRecords[index];
            IReadOnlyList<ToolAuditRecord> existingList = record.ToolActivity;
            int existing = -1;
            for (int i = 0; i < existingList.Count; i++)
            {
                if (string.Equals(existingList[i].CallId, callId, StringComparison.Ordinal))
                {
                    existing = i;
                    break;
                }
            }

            ToolAuditRecord[] updated;
            if (existing < 0)
            {
                updated = new ToolAuditRecord[existingList.Count + 1];
                for (int i = 0; i < existingList.Count; i++)
                    updated[i] = existingList[i];
                updated[existingList.Count] = entry;
            }
            else if (kind != ConversationToolResultKind.Accepted || existingList[existing].ResultKind == ConversationToolResultKind.Accepted)
            {
                updated = new ToolAuditRecord[existingList.Count];
                for (int i = 0; i < existingList.Count; i++)
                    updated[i] = existingList[i];
                updated[existing] = entry;
            }
            else
            {
                return;
            }

            _turnRecords[index] = record with { ToolActivity = updated };
            RecordToolAuditEntryLocked(entry);
        }
    }

    /// <summary>
    /// Stores the provider transcript slice a foreground tool round produced. The messages stay pending on
    /// the turn record until the turn commits, so an interrupted turn discards them together with
    /// its user message and no orphaned tool call can reach a later prompt.
    /// </summary>
    public void RecordToolExchange(long turnId, IReadOnlyList<ChatMessage> toolMessages)
    {
        ArgumentNullException.ThrowIfNull(toolMessages);
        if (_toolTranscriptRetentionTurns == 0 || toolMessages.Count == 0)
            return;

        var truncated = new ChatMessage[toolMessages.Count];
        int addedRawTokens = 0;
        for (int i = 0; i < toolMessages.Count; i++)
        {
            truncated[i] = ToolResultTruncator.TruncateMessageIfNeeded(toolMessages[i], _maxPersistedToolResultBytes, forPersistence: true);
            addedRawTokens += _budget.EstimateRawMessage(truncated[i]);
        }

        lock (_lock)
        {
            int index = FindLastTurnRecordIndexLocked(turnId);
            if (index < 0)
                return;

            ConversationTurnRecord record = _turnRecords[index];
            ChatMessage[] combined = CombineMessages(record.ToolMessages, truncated);
            _turnRecords[index] = record with
            {
                ToolMessages = combined,
                RawToolTokens = record.RawToolTokens + addedRawTokens,
            };
        }
    }

    /// <summary>
    /// Adds the background tool exchange and summary atomically to a committed originating turn.
    /// Background execution is admitted only after the foreground acknowledgement commits.
    /// Results for canceled or expired turns do not recreate those turns.
    /// </summary>
    public bool RecordBackgroundResult(
        long turnId,
        string assistantText,
        IReadOnlyList<ChatMessage> toolMessages,
        out CommittedTurnSnapshot? updatedTurn,
        out CommittedTurnSnapshot[] evictedTurns)
    {
        ArgumentNullException.ThrowIfNull(toolMessages);
        if (string.IsNullOrWhiteSpace(assistantText))
        {
            updatedTurn = null;
            evictedTurns = [];
            return false;
        }

        ChatMessage[] retained;
        int retainedRawToolTokens = 0;
        if (_toolTranscriptRetentionTurns == 0 || toolMessages.Count == 0)
        {
            retained = [];
        }
        else
        {
            retained = new ChatMessage[toolMessages.Count];
            for (int i = 0; i < toolMessages.Count; i++)
            {
                retained[i] = ToolResultTruncator.TruncateMessageIfNeeded(toolMessages[i], _maxPersistedToolResultBytes, forPersistence: true);
                retainedRawToolTokens += _budget.EstimateRawMessage(retained[i]);
            }
        }

        var message = ChatMessage.Assistant(assistantText);
        int bgMessageRawTokens = _budget.EstimateRawMessage(message);
        List<CommittedTurnSnapshot>? evicted = null;
        bool droppedCommitted = false;
        bool droppedEvicted = false;

        lock (_lock)
        {
            int index = FindLastTurnRecordIndexLocked(turnId);
            if (index < 0 || !_committedResponseTurnIds.Contains(turnId))
            {
                updatedTurn = null;
                evictedTurns = [];
                return false;
            }

            ConversationTurnRecord record = _turnRecords[index];
            ChatMessage[] combinedBgTools = retained.Length == 0
                ? (record.BackgroundToolMessages is ChatMessage[] arr ? arr : [.. record.BackgroundToolMessages])
                : CombineMessages(record.BackgroundToolMessages, retained);
            var combinedBackground = new ChatMessage[record.BackgroundAssistantMessages.Count + 1];
            for (int i = 0; i < record.BackgroundAssistantMessages.Count; i++)
                combinedBackground[i] = record.BackgroundAssistantMessages[i];
            combinedBackground[^1] = message;

            ConversationTurnRecord updatedRecord = record with
            {
                BackgroundToolMessages = combinedBgTools,
                BackgroundAssistantMessages = combinedBackground,
                RawBaseTokens = record.RawBaseTokens + bgMessageRawTokens,
                RawToolTokens = record.RawToolTokens + retainedRawToolTokens,
            };
            _turnRecords[index] = updatedRecord;

            // 记录本次后台回填目标轮次，用于精准判定在途压缩计划是否受影响。
            _backgroundUpdateSeq++;
            _backgroundUpdateLog.Add((_backgroundUpdateSeq, turnId));
            if (_backgroundUpdateLog.Count > MaxBackgroundUpdateLogEntries)
                _backgroundUpdateLog.RemoveAt(0);

            int insertIndex = FindBackgroundInsertIndexLocked();
            InsertToolMessagesLocked(insertIndex, retained, out int insertedCount);
            _history.Insert(insertIndex + insertedCount, message);
            updatedTurn = CreateSnapshot(updatedRecord, isBackgroundUpdate: true);
            TrimHistoryAfterCommitLocked(ref evicted);

            evictedTurns = evicted is null ? [] : evicted.ToArray();
            if (_observerDispatcher is not null)
            {
                droppedCommitted = !_observerDispatcher.TryEnqueueCommitted(updatedTurn);
                if (evictedTurns.Length > 0)
                    droppedEvicted = !_observerDispatcher.TryEnqueueEvicted(evictedTurns);
            }
        }

        if (droppedCommitted)
            _observerDispatcher?.LogDropped("committed");
        if (droppedEvicted)
            _observerDispatcher?.LogDropped("evicted");

        return true;
    }

    /// <summary>判断是否达到后台滚动摘要触发条件，满足时返回不可变的压缩计划。</summary>
    public CompactionPlan? TryCreateCompactionPlan(ConversationContextOptions options, bool forceForBudget)
    {
        ArgumentNullException.ThrowIfNull(options);
        lock (_lock)
        {
            int committedCount = _committedResponseTurnIds.Count;
            if (committedCount < 2)
                return null;

            int keepRecent;
            if (forceForBudget)
            {
                keepRecent = committedCount > options.MinRecentVerbatimTurns ? options.MinRecentVerbatimTurns : 1;
            }
            else
            {
                if (committedCount <= options.MinRecentVerbatimTurns)
                    return null;
                if (!ShouldTriggerProactiveCompactionLocked(options, committedCount))
                    return null;
                keepRecent = options.MinRecentVerbatimTurns;
            }

            int compactCount = committedCount - keepRecent;
            if (compactCount <= 0)
                return null;

            var turnsToCompact = new List<CommittedTurnSnapshot>(compactCount);
            long throughTurnId = 0;
            for (int i = 0; i < _turnRecords.Count && turnsToCompact.Count < compactCount; i++)
            {
                ConversationTurnRecord record = _turnRecords[i];
                if (!_committedResponseTurnIds.Contains(record.TurnId))
                    continue;
                turnsToCompact.Add(CreateSnapshot(record, isBackgroundUpdate: false));
                throughTurnId = record.TurnId;
            }

            if (turnsToCompact.Count == 0)
                return null;

            return new CompactionPlan(_summaryVersion, _backgroundUpdateSeq, throughTurnId, _rollingSummary, turnsToCompact.ToArray(), forceForBudget);
        }
    }

    /// <summary>
    /// 原子校验并应用后台压缩生成的滚动摘要。
    /// 若期间摘要版本变化或目标范围内轮次收到了新的后台结果，返回 false 且 <paramref name="invalidatedByConcurrentMutation"/> 为 true。
    /// 若期间目标轮次已被并发硬裁剪移除但摘要仍有效，仍更新摘要并推进版本（不再重复派发已淘汰轮次）。
    /// </summary>
    public bool TryApplyCompaction(
        CompactionPlan plan,
        string newSummary,
        int maxSummaryTokens,
        out CommittedTurnSnapshot[] evictedTurns,
        out bool invalidatedByConcurrentMutation)
    {
        ArgumentNullException.ThrowIfNull(plan);
        string? normalized = NormalizeOptionalText(newSummary);
        if (normalized is null)
        {
            evictedTurns = [];
            invalidatedByConcurrentMutation = false;
            return false;
        }

        bool droppedEvicted = false;
        lock (_lock)
        {
            if (_summaryVersion != plan.BaseSummaryVersion || HasBackgroundUpdateAffectingPlanLocked(plan.BackgroundUpdateSeq, plan.CompactedThroughTurnId))
            {
                evictedTurns = [];
                invalidatedByConcurrentMutation = true;
                return false;
            }

            string boundedSummary = BoundSummaryToTokenBudgetLocked(normalized, maxSummaryTokens);

            List<CommittedTurnSnapshot>? removed = null;
            for (int i = 0; i < _turnRecords.Count;)
            {
                ConversationTurnRecord record = _turnRecords[i];
                if (record.TurnId > plan.CompactedThroughTurnId || !_committedResponseTurnIds.Contains(record.TurnId))
                {
                    i++;
                    continue;
                }

                (removed ??= []).Add(CreateSnapshot(record, isBackgroundUpdate: false));
                RemoveTurnRecordAtLocked(i);
            }

            // 即使原轮次在压缩期间已被硬裁剪掉，只要版本连续且推进了压缩边界，仍保留算出的有效摘要避免失忆。
            if ((removed is null || removed.Count == 0) && plan.CompactedThroughTurnId <= _compactedThroughTurnId)
            {
                evictedTurns = [];
                invalidatedByConcurrentMutation = false;
                return false;
            }

            _rollingSummary = boundedSummary;
            _compactedThroughTurnId = Math.Max(_compactedThroughTurnId, plan.CompactedThroughTurnId);
            _summaryVersion++;
            evictedTurns = removed is null ? [] : removed.ToArray();
            invalidatedByConcurrentMutation = false;

            if (_observerDispatcher is not null && evictedTurns.Length > 0)
                droppedEvicted = !_observerDispatcher.TryEnqueueEvicted(evictedTurns);
        }

        if (droppedEvicted)
            _observerDispatcher?.LogDropped("evicted");

        return true;
    }

    public ConversationSessionSnapshot ExportSnapshot(long lastTurnId)
    {
        lock (_lock)
        {
            var turns = new List<CommittedTurnSnapshot>(_committedResponseTurnIds.Count);
            long maxTurnId = Math.Max(lastTurnId, _compactedThroughTurnId);
            for (int i = 0; i < _turnRecords.Count; i++)
            {
                ConversationTurnRecord record = _turnRecords[i];
                if (!_committedResponseTurnIds.Contains(record.TurnId))
                    continue;
                turns.Add(CreateSnapshot(record, isBackgroundUpdate: false));
                if (record.TurnId > maxTurnId)
                    maxTurnId = record.TurnId;
            }

            return new ConversationSessionSnapshot(_conversationId, _rollingSummary, maxTurnId, turns.ToArray());
        }
    }

    /// <summary>从已导出的会话快照恢复滚动摘要与活动轮次，返回恢复后的最大 TurnId。</summary>
    public long RestoreSnapshot(ConversationSessionSnapshot snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (snapshot.LastTurnId < 0)
            throw new ArgumentOutOfRangeException(nameof(snapshot), "Snapshot LastTurnId must be >= 0.");
        if (snapshot.Turns is null)
            throw new ArgumentException("Snapshot Turns cannot be null.", nameof(snapshot));

        long prevTurnId = 0;
        var prepared = new List<(ConversationTurnRecord Record, ChatMessage[] Messages)>(snapshot.Turns.Count);
        for (int i = 0; i < snapshot.Turns.Count; i++)
        {
            CommittedTurnSnapshot turn = snapshot.Turns[i] ?? throw new ArgumentException("Snapshot Turns cannot contain null entries.", nameof(snapshot));
            if (turn.TurnId <= prevTurnId)
                throw new ArgumentException("Snapshot Turns must have strictly increasing positive TurnId values.", nameof(snapshot));
            if (string.IsNullOrWhiteSpace(turn.UserText))
                throw new ArgumentException("Snapshot turn UserText cannot be null or whitespace.", nameof(snapshot));

            prevTurnId = turn.TurnId;
            var userMsg = ChatMessage.User(turn.UserText);
            ChatMessage? assistantMsg = string.IsNullOrEmpty(turn.AssistantText) ? null : ChatMessage.Assistant(turn.AssistantText);

            ChatMessage[] copiedFgTools = CopyAndValidateRestoredToolMessages(turn.ToolMessages, out int rawFgToolTokens);
            ChatMessage[] copiedBgTools = CopyAndValidateRestoredToolMessages(turn.BackgroundToolMessages, out int rawBgToolTokens);

            ChatMessage[] bgMessages = [];
            int rawBgTokens = 0;
            if (turn.BackgroundReplies is { Count: > 0 })
            {
                var bgList = new List<ChatMessage>(turn.BackgroundReplies.Count);
                for (int b = 0; b < turn.BackgroundReplies.Count; b++)
                {
                    if (string.IsNullOrWhiteSpace(turn.BackgroundReplies[b]))
                        continue;
                    var bgMsg = ChatMessage.Assistant(turn.BackgroundReplies[b]);
                    bgList.Add(bgMsg);
                    rawBgTokens += _budget.EstimateRawMessage(bgMsg);
                }
                bgMessages = bgList.ToArray();
            }

            int rawBaseTokens = _budget.EstimateRawMessage(userMsg) + (assistantMsg is null ? 0 : _budget.EstimateRawMessage(assistantMsg)) + rawBgTokens;

            var record = new ConversationTurnRecord(
                turn.TurnId,
                turn.RequestId,
                userMsg,
                assistantMsg,
                [],
                bgMessages,
                turn.CommittedAtUtc,
                rawBaseTokens,
                rawFgToolTokens + rawBgToolTokens)
            {
                ToolMessages = copiedFgTools,
                BackgroundToolMessages = copiedBgTools,
            };

            // 严格还原真实时间序：User -> ForegroundTools -> ForegroundAssistant -> BackgroundTools -> BackgroundReplies。
            int messageCount = 1 + copiedFgTools.Length + (assistantMsg is null ? 0 : 1) + copiedBgTools.Length + bgMessages.Length;
            var turnMessages = new List<ChatMessage>(messageCount) { userMsg };
            turnMessages.AddRange(copiedFgTools);
            if (assistantMsg is not null)
                turnMessages.Add(assistantMsg);
            turnMessages.AddRange(copiedBgTools);
            turnMessages.AddRange(bgMessages);
            prepared.Add((record, turnMessages.ToArray()));
        }

        if (snapshot.LastTurnId < prevTurnId)
            throw new ArgumentException("Snapshot LastTurnId cannot be less than the highest TurnId in Turns.", nameof(snapshot));

        lock (_lock)
        {
            if (_turnRecords.Count > 0 || _history.Count > 1 || _rollingSummary is not null)
                throw new InvalidOperationException("Cannot restore a snapshot into a non-empty history store.");

            string? restoredSummary = NormalizeOptionalText(snapshot.RollingSummary);
            _rollingSummary = restoredSummary is null ? null : BoundSummaryToTokenBudgetLocked(restoredSummary, _maxSummaryTokens);

            for (int i = 0; i < prepared.Count; i++)
            {
                (ConversationTurnRecord record, ChatMessage[] messages) = prepared[i];
                _turnRecords.Add(record);
                _committedResponseTurnIds.Add(record.TurnId);
                _history.AddRange(messages);
            }

            List<CommittedTurnSnapshot>? discarded = null;
            TrimHistoryAfterCommitLocked(ref discarded);
            if (_rollingSummary is not null)
                _compactedThroughTurnId = _turnRecords.Count > 0 ? _turnRecords[0].TurnId - 1 : snapshot.LastTurnId;
            return snapshot.LastTurnId;
        }
    }

    /// <summary>Committed model transcript copy (including the system message with any active rolling summary).</summary>
    public ChatMessage[] GetModelTranscriptSnapshot()
    {
        lock (_lock)
        {
            ChatMessage[] snapshot = _history.ToArray();
            snapshot[0] = BuildSystemMessageLocked(systemStableContext: null);
            return snapshot;
        }
    }

    /// <summary>Committed model transcript without the system message, copied for an external observer.</summary>
    public IReadOnlyList<ChatMessage> GetCommittedTranscriptCopy() => GetContextSnapshot().CommittedHistory;

    /// <summary>Product-facing projection: the user turns and the assistant replies they saw.</summary>
    public ChatMessage[] GetUserConversationHistorySnapshot()
    {
        List<ChatMessage>? visible = null;
        lock (_lock)
        {
            for (int i = 1; i < _history.Count; i++)
            {
                ChatMessage message = _history[i];
                if (IsUserVisible(message))
                    (visible ??= new List<ChatMessage>(_history.Count - 1)).Add(message);
            }
        }

        if (visible is null)
            return [];

        var copied = new ChatMessage[visible.Count];
        for (int i = 0; i < visible.Count; i++)
            copied[i] = CopyMessage(visible[i]);
        return copied;
    }

    /// <summary>Audit projection: one entry per tool call, bounded independently from history trimming.</summary>
    public ToolAuditRecord[] GetToolAuditTrailSnapshot()
    {
        lock (_lock)
            return _toolAuditTrail.ToArray();
    }

    private ChatMessage[] CopyAndValidateRestoredToolMessages(IReadOnlyList<ChatMessage>? messages, out int rawToolTokens)
    {
        rawToolTokens = 0;
        if (_toolTranscriptRetentionTurns == 0 || messages is null || messages.Count == 0)
            return [];

        var copied = new ChatMessage[messages.Count];
        for (int i = 0; i < messages.Count; i++)
        {
            ChatMessage source = messages[i] ?? throw new ArgumentException("Snapshot tool messages cannot contain null entries.");
            if (!IsValidToolExchangeMessage(source))
                throw new ArgumentException($"Snapshot tool message at index {i} must be a Tool result or an Assistant tool-call message.");

            ChatMessage cloned = ToolResultTruncator.TruncateMessageIfNeeded(CopyMessage(source), _maxPersistedToolResultBytes, forPersistence: true);
            copied[i] = cloned;
            rawToolTokens += _budget.EstimateRawMessage(cloned);
        }

        return copied;
    }

    private static bool IsValidToolExchangeMessage(ChatMessage message)
    {
        if (message.Role == ChatRole.Tool)
            return message.Content.Count > 0 && message.Content.All(static c => c is ToolResultContent);

        if (message.Role == ChatRole.Assistant)
            return message.Content.Any(static c => c is ToolCallContent);

        return false;
    }

    private bool HasBackgroundUpdateAffectingPlanLocked(long planBackgroundUpdateSeq, long compactedThroughTurnId)
    {
        if (_backgroundUpdateSeq == planBackgroundUpdateSeq)
            return false;

        if (_backgroundUpdateSeq - planBackgroundUpdateSeq > _backgroundUpdateLog.Count)
            return true;

        for (int i = _backgroundUpdateLog.Count - 1; i >= 0; i--)
        {
            (long seq, long turnId) = _backgroundUpdateLog[i];
            if (seq <= planBackgroundUpdateSeq)
                break;
            if (turnId <= compactedThroughTurnId)
                return true;
        }

        return false;
    }

    private bool ShouldTriggerProactiveCompactionLocked(ConversationContextOptions options, int committedCount)
    {
        if (options.CompactionTriggerTurns is int triggerTurns && committedCount >= triggerTurns)
            return true;

        if (committedCount >= _maxHistoryTurns)
            return true;

        if (_maxContextTokens is int maxTokens)
        {
            int triggerTokens = Math.Max(1, (int)Math.Ceiling(maxTokens * options.CompactionTriggerRatio));
            int currentTokens = _budget.Scale(ComputeBaseSystemAndCommittedRawTokensLocked(systemStableContext: null));
            if (currentTokens >= triggerTokens)
                return true;
        }

        return false;
    }

    private ChatMessage[] BuildPromptLocked(string? systemStableContext, string? turnEphemeralContext, string userText)
    {
        ChatMessage systemMessage = BuildSystemMessageLocked(systemStableContext);
        if (_maxContextTokens is not int maxTokens)
        {
            ChatMessage[] full = _history.ToArray();
            full[0] = systemMessage;
            if (turnEphemeralContext is not null)
                full[^1] = BuildPromptUserMessage(userText, turnEphemeralContext);
            return full;
        }

        return BuildBudgetedPromptViewLocked(maxTokens, systemMessage, turnEphemeralContext, userText);
    }

    /// <summary>
    /// 在不修改已提交历史的前提下构造满足 <c>MaxContextTokens</c> 的本轮模型视图：
    /// 1) 若历史本身未超窗，仅裁剪超长临时背景，完整保留历史；
    /// 2) 若历史已超窗，先软限临时背景不超过 1/3 窗口避免单轮召回挤光历史，再依次视图级剥离旧工具消息、跳过最老轮次，最后按剩余预算截断临时背景。
    /// </summary>
    private ChatMessage[] BuildBudgetedPromptViewLocked(int maxTokens, ChatMessage systemMessage, string? turnEphemeralContext, string userText)
    {
        int systemAndToolsRaw = _budget.EstimateRawMessage(systemMessage) + _staticToolDefinitionsRawTokens;
        var committedRecords = new List<ConversationTurnRecord>(_committedResponseTurnIds.Count);
        int committedRaw = 0;
        for (int i = 0; i < _turnRecords.Count; i++)
        {
            ConversationTurnRecord record = _turnRecords[i];
            if (!_committedResponseTurnIds.Contains(record.TurnId))
                continue;
            committedRecords.Add(record);
            committedRaw += record.RawBaseTokens + record.RawToolTokens;
        }

        string? effectiveEphemeral = turnEphemeralContext;
        int incomingRaw = _budget.EstimateRawMessage(BuildPromptUserMessage(userText, effectiveEphemeral));
        if (_budget.Scale(systemAndToolsRaw + committedRaw + incomingRaw) <= maxTokens)
        {
            ChatMessage[] all = _history.ToArray();
            all[0] = systemMessage;
            if (effectiveEphemeral is not null)
                all[^1] = BuildPromptUserMessage(userText, effectiveEphemeral);
            return all;
        }

        // 历史本身不超预算时，只裁短本轮临时背景，一轮历史都不丢。
        int pureUserRaw = _budget.EstimateRawMessage(ChatMessage.User(userText));
        if (effectiveEphemeral is not null && _budget.Scale(systemAndToolsRaw + committedRaw + pureUserRaw) <= maxTokens)
        {
            effectiveEphemeral = FitEphemeralContextToBudget(effectiveEphemeral, userText, systemAndToolsRaw + committedRaw, maxTokens);
            ChatMessage[] keptAll = _history.ToArray();
            keptAll[0] = systemMessage;
            keptAll[^1] = BuildPromptUserMessage(userText, effectiveEphemeral);
            return keptAll;
        }

        // 历史本身也超预算时，先将临时背景软限制在 1/3 窗口内，避免单轮巨量召回把全部近期对话挤出视图。
        if (effectiveEphemeral is not null)
        {
            int softEphemeralCap = Math.Max(64, maxTokens / 3);
            if (_budget.EstimateText(effectiveEphemeral) > softEphemeralCap)
                effectiveEphemeral = FitOptionalTextToBudget(effectiveEphemeral, softEphemeralCap);
            incomingRaw = _budget.EstimateRawMessage(BuildPromptUserMessage(userText, effectiveEphemeral));
        }

        bool[] stripTools = new bool[committedRecords.Count];
        bool[] skipTurn = new bool[committedRecords.Count];
        int currentRaw = systemAndToolsRaw + committedRaw + incomingRaw;

        // Pass 1: 优先在本轮视图中跳过最老轮次的工具交互消息。
        for (int i = 0; i < committedRecords.Count && _budget.Scale(currentRaw) > maxTokens; i++)
        {
            if (committedRecords[i].RawToolTokens <= 0)
                continue;
            stripTools[i] = true;
            currentRaw -= committedRecords[i].RawToolTokens;
        }

        // Pass 2: 仍超预算时，从最老轮次开始整轮跳过。
        for (int i = 0; i < committedRecords.Count && _budget.Scale(currentRaw) > maxTokens; i++)
        {
            skipTurn[i] = true;
            currentRaw -= committedRecords[i].RawBaseTokens + (stripTools[i] ? 0 : committedRecords[i].RawToolTokens);
        }

        // Pass 3: 全部历史都已跳过仍超预算时，按严格剩余空间截断临时背景（绝不丢弃 SystemPrompt 与用户原话）。
        if (_budget.Scale(currentRaw) > maxTokens && effectiveEphemeral is not null)
            effectiveEphemeral = FitEphemeralContextToBudget(effectiveEphemeral, userText, systemAndToolsRaw, maxTokens);

        var excludedMessages = new HashSet<ChatMessage>(ReferenceEqualityComparer.Instance);
        for (int i = 0; i < committedRecords.Count; i++)
        {
            ConversationTurnRecord record = committedRecords[i];
            if (skipTurn[i])
            {
                excludedMessages.Add(record.UserMessage);
                if (record.AssistantMessage is not null)
                    excludedMessages.Add(record.AssistantMessage);
                AddAll(excludedMessages, record.ToolMessages);
                AddAll(excludedMessages, record.BackgroundToolMessages);
                AddAll(excludedMessages, record.BackgroundAssistantMessages);
            }
            else if (stripTools[i])
            {
                AddAll(excludedMessages, record.ToolMessages);
                AddAll(excludedMessages, record.BackgroundToolMessages);
            }
        }

        var result = new List<ChatMessage>(_history.Count - excludedMessages.Count) { systemMessage };
        for (int i = 1; i < _history.Count - 1; i++)
        {
            ChatMessage message = _history[i];
            if (!excludedMessages.Contains(message))
                result.Add(message);
        }

        result.Add(effectiveEphemeral is null ? _history[^1] : BuildPromptUserMessage(userText, effectiveEphemeral));
        return result.ToArray();
    }

    private void TrimHistoryAfterCommitLocked(ref List<CommittedTurnSnapshot>? evicted)
    {
        TrimToolTranscriptRetentionLocked();

        while (_committedResponseTurnIds.Count > _maxHistoryTurns)
        {
            int oldestIndex = FindOldestCommittedTurnIndexLocked();
            if (oldestIndex < 0)
                break;
            (evicted ??= []).Add(CreateSnapshot(_turnRecords[oldestIndex], isBackgroundUpdate: false));
            RemoveTurnRecordAtLocked(oldestIndex);
        }

        if (_maxContextTokens is not int maxTokens)
            return;

        int currentScaled = _budget.Scale(ComputeBaseSystemAndCommittedRawTokensLocked(systemStableContext: null));
        if (currentScaled <= maxTokens)
            return;

        for (int i = 0; i < _turnRecords.Count && currentScaled > maxTokens; i++)
        {
            ConversationTurnRecord record = _turnRecords[i];
            if ((record.ToolMessages.Count == 0 && record.BackgroundToolMessages.Count == 0) || !_committedResponseTurnIds.Contains(record.TurnId))
                continue;

            StripToolMessagesAtLocked(i);
            currentScaled = _budget.Scale(ComputeBaseSystemAndCommittedRawTokensLocked(systemStableContext: null));
        }

        // 提交后至少保留最新一轮已提交对话，避免刚结束的一轮在下一句追问前立即蒸发。
        while (currentScaled > maxTokens && _committedResponseTurnIds.Count > 1)
        {
            int oldestIndex = FindOldestCommittedTurnIndexLocked();
            if (oldestIndex < 0)
                break;

            (evicted ??= []).Add(CreateSnapshot(_turnRecords[oldestIndex], isBackgroundUpdate: false));
            RemoveTurnRecordAtLocked(oldestIndex);
            currentScaled = _budget.Scale(ComputeBaseSystemAndCommittedRawTokensLocked(systemStableContext: null));
        }
    }

    private ChatMessage BuildSystemMessageLocked(string? systemStableContext)
    {
        if (systemStableContext is null && _rollingSummary is null)
            return _history[0];

        var sb = new StringBuilder(_systemPrompt.Length + (systemStableContext?.Length ?? 0) + (_rollingSummary?.Length ?? 0) + 32);
        if (_systemPrompt.Length > 0)
            sb.Append(_systemPrompt);

        if (systemStableContext is not null)
        {
            sb.Append(sb.Length > 0 ? StableContextHeader : "[稳定背景]\n");
            sb.Append(systemStableContext);
        }

        if (_rollingSummary is not null)
        {
            sb.Append(sb.Length > 0 ? RollingSummaryHeader : "[前情摘要]\n");
            sb.Append(_rollingSummary);
        }

        return ChatMessage.System(sb.ToString());
    }

    private static ChatMessage BuildPromptUserMessage(string userText, string? turnEphemeralContext)
        => turnEphemeralContext is null
            ? ChatMessage.User(userText)
            : ChatMessage.User(EphemeralContextPrefix + turnEphemeralContext + EphemeralUserSeparator + userText);

    private int ComputeBaseSystemAndCommittedRawTokensLocked(string? systemStableContext)
    {
        int total = _budget.EstimateRawMessage(BuildSystemMessageLocked(systemStableContext)) + _staticToolDefinitionsRawTokens;
        for (int i = 0; i < _turnRecords.Count; i++)
        {
            ConversationTurnRecord record = _turnRecords[i];
            if (!_committedResponseTurnIds.Contains(record.TurnId))
                continue;
            total += record.RawBaseTokens + record.RawToolTokens;
        }
        return total;
    }

    private string? FitEphemeralContextToBudget(string ephemeralText, string userText, int systemAndHistoryRawTokens, int maxScaledTokens)
    {
        int withoutEphemeral = _budget.Scale(systemAndHistoryRawTokens + _budget.EstimateRawMessage(ChatMessage.User(userText)));
        if (withoutEphemeral >= maxScaledTokens)
            return null;

        int low = 0;
        int high = ephemeralText.Length;
        while (low < high)
        {
            int mid = low + ((high - low + 1) / 2);
            int safeMid = AdjustToSafeUtf16Boundary(ephemeralText, mid);
            if (safeMid == 0)
            {
                // 索引 0 为高代理导致 mid=1 切裂代理对；空前缀必然放得下，向右侧推进以测试完整代理对（mid=2）。
                low = mid;
                continue;
            }

            string candidate = safeMid == ephemeralText.Length ? ephemeralText : ephemeralText[..safeMid] + TruncatedSuffix;
            int totalScaled = _budget.Scale(systemAndHistoryRawTokens + _budget.EstimateRawMessage(BuildPromptUserMessage(userText, candidate)));
            if (totalScaled <= maxScaledTokens)
                low = mid;
            else
                high = mid - 1;
        }

        int finalLength = AdjustToSafeUtf16Boundary(ephemeralText, low);
        if (finalLength == 0)
            return null;
        return finalLength == ephemeralText.Length ? ephemeralText : ephemeralText[..finalLength] + TruncatedSuffix;
    }

    private string? FitOptionalTextToBudget(string text, int maxScaledTokens)
    {
        if (maxScaledTokens <= 0)
            return null;
        if (_budget.EstimateText(text) <= maxScaledTokens)
            return text;

        int low = 0;
        int high = text.Length;
        while (low < high)
        {
            int mid = low + ((high - low + 1) / 2);
            int safeMid = AdjustToSafeUtf16Boundary(text, mid);
            if (safeMid == 0)
            {
                low = mid;
                continue;
            }

            string candidate = text[..safeMid] + TruncatedSuffix;
            if (_budget.EstimateText(candidate) <= maxScaledTokens)
                low = mid;
            else
                high = mid - 1;
        }

        int finalLength = AdjustToSafeUtf16Boundary(text, low);
        return finalLength == 0 ? null : text[..finalLength] + TruncatedSuffix;
    }

    private string BoundSummaryToTokenBudgetLocked(string summary, int maxSummaryTokens)
    {
        // 允许 25% 合理缓冲避免轻易裁掉合法摘要末尾，同时严格封顶于 MaxContextTokens 可用份额内，绝不让摘要自身撑爆上下文。
        int hardLimit = Math.Max(maxSummaryTokens, (int)Math.Ceiling(maxSummaryTokens * 1.25));
        if (_maxContextTokens is int maxContext)
        {
            int reservedBase = _budget.Scale(_budget.EstimateRawMessage(_history[0]) + _staticToolDefinitionsRawTokens);
            int availableForSummary = Math.Max(32, maxContext - reservedBase - 32);
            hardLimit = Math.Min(hardLimit, Math.Min(maxContext - 1, availableForSummary));
        }

        if (_budget.EstimateText(summary) <= hardLimit)
            return summary;

        if (FitOptionalTextToBudget(summary, hardLimit) is { } fitted)
            return fitted;

        // 极窄预算连后缀都放不下时，按 token 二分截断纯前缀（绝不混用字节与 token）。
        int low = 0;
        int high = summary.Length;
        while (low < high)
        {
            int mid = low + ((high - low + 1) / 2);
            int safeMid = AdjustToSafeUtf16Boundary(summary, mid);
            if (safeMid == 0)
            {
                low = mid;
                continue;
            }
            if (_budget.EstimateText(summary[..safeMid]) <= hardLimit)
                low = mid;
            else
                high = mid - 1;
        }

        int finalLength = AdjustToSafeUtf16Boundary(summary, low);
        return finalLength > 0 ? summary[..finalLength] : summary[..AdjustToSafeUtf16Boundary(summary, Math.Min(summary.Length, 2))];
    }

    private static int AdjustToSafeUtf16Boundary(string text, int length)
    {
        if (length <= 0)
            return 0;
        if (length >= text.Length)
            return text.Length;
        return char.IsHighSurrogate(text[length - 1]) ? length - 1 : length;
    }

    private void RecordToolAuditEntryLocked(ToolAuditRecord entry)
    {
        for (int i = _toolAuditTrail.Count - 1; i >= 0; i--)
        {
            ToolAuditRecord existing = _toolAuditTrail[i];
            if (existing.TurnId == entry.TurnId && string.Equals(existing.CallId, entry.CallId, StringComparison.Ordinal))
            {
                if (entry.ResultKind != ConversationToolResultKind.Accepted || existing.ResultKind == ConversationToolResultKind.Accepted)
                    _toolAuditTrail[i] = entry;
                return;
            }
        }

        _toolAuditTrail.Add(entry);
        if (_toolAuditTrail.Count > _maxAuditRecords)
            _toolAuditTrail.RemoveRange(0, _toolAuditTrail.Count - _maxAuditRecords);
    }

    private void AppendToolMessagesLocked(IReadOnlyList<ChatMessage> toolMessages)
    {
        for (int i = 0; i < toolMessages.Count; i++)
        {
            ChatMessage message = toolMessages[i];
            if (!ContainsReferenceLocked(message))
                _history.Add(message);
        }
    }

    private int FindBackgroundInsertIndexLocked()
    {
        if (_turnUserMessages.Count == 0)
            return _history.Count;

        int earliest = _history.Count;
        foreach (ChatMessage pendingUser in _turnUserMessages.Values)
        {
            for (int i = 1; i < earliest; i++)
            {
                if (ReferenceEquals(_history[i], pendingUser))
                {
                    earliest = i;
                    break;
                }
            }
        }
        return earliest;
    }

    private void InsertToolMessagesLocked(int insertIndex, IReadOnlyList<ChatMessage> toolMessages, out int insertedCount)
    {
        insertedCount = 0;
        for (int i = 0; i < toolMessages.Count; i++)
        {
            ChatMessage message = toolMessages[i];
            if (!ContainsReferenceLocked(message))
            {
                _history.Insert(insertIndex + insertedCount, message);
                insertedCount++;
            }
        }
    }

    private void TrimToolTranscriptRetentionLocked()
    {
        int turnsWithToolMessages = 0;
        for (int index = 0; index < _turnRecords.Count; index++)
        {
            ConversationTurnRecord record = _turnRecords[index];
            if ((record.ToolMessages.Count > 0 || record.BackgroundToolMessages.Count > 0) && _committedResponseTurnIds.Contains(record.TurnId))
                turnsWithToolMessages++;
        }
        if (turnsWithToolMessages <= _toolTranscriptRetentionTurns)
            return;

        int dropCount = turnsWithToolMessages - _toolTranscriptRetentionTurns;
        for (int index = 0; index < _turnRecords.Count && dropCount > 0; index++)
        {
            ConversationTurnRecord record = _turnRecords[index];
            if ((record.ToolMessages.Count == 0 && record.BackgroundToolMessages.Count == 0) || !_committedResponseTurnIds.Contains(record.TurnId))
                continue;

            StripToolMessagesAtLocked(index);
            dropCount--;
        }
    }

    private void StripToolMessagesAtLocked(int recordIndex)
    {
        ConversationTurnRecord record = _turnRecords[recordIndex];
        for (int i = _history.Count - 1; i >= 1; i--)
        {
            ChatMessage message = _history[i];
            if (ContainsReference(record.ToolMessages, message) || ContainsReference(record.BackgroundToolMessages, message))
                _history.RemoveAt(i);
        }
        _turnRecords[recordIndex] = record with
        {
            ToolMessages = Array.Empty<ChatMessage>(),
            BackgroundToolMessages = Array.Empty<ChatMessage>(),
            RawToolTokens = 0,
        };
    }

    private void RemoveTurnRecordAtLocked(int recordIndex)
    {
        ConversationTurnRecord target = _turnRecords[recordIndex];
        _turnRecords.RemoveAt(recordIndex);
        _committedResponseTurnIds.Remove(target.TurnId);
        for (int i = _history.Count - 1; i >= 1; i--)
        {
            ChatMessage message = _history[i];
            if (ReferenceEquals(message, target.UserMessage) ||
                (target.AssistantMessage is not null && ReferenceEquals(message, target.AssistantMessage)) ||
                ContainsReference(target.BackgroundAssistantMessages, message) ||
                ContainsReference(target.ToolMessages, message) ||
                ContainsReference(target.BackgroundToolMessages, message))
            {
                _history.RemoveAt(i);
            }
        }
    }

    private int FindOldestCommittedTurnIndexLocked()
    {
        for (int i = 0; i < _turnRecords.Count; i++)
        {
            if (_committedResponseTurnIds.Contains(_turnRecords[i].TurnId))
                return i;
        }
        return -1;
    }

    private void RemovePendingTurnRecordLocked(long turnId, ChatMessage userMessage)
    {
        for (int index = _turnRecords.Count - 1; index >= 0; index--)
        {
            ConversationTurnRecord record = _turnRecords[index];
            if (record.TurnId != turnId)
                continue;
            if (record.AssistantMessage is not null)
                continue;
            if (!ReferenceEquals(record.UserMessage, userMessage))
                continue;

            // Tool audit records are preserved in _toolAuditTrail independently so cancelled turns
            // never stay pinned as zombie entries inside _turnRecords.
            _turnRecords.RemoveAt(index);
        }
    }

    private CommittedTurnSnapshot CreateSnapshot(ConversationTurnRecord record, bool isBackgroundUpdate)
    {
        ChatMessage[] copiedFgTools = CopyMessageList(record.ToolMessages);
        ChatMessage[] copiedBgTools = CopyMessageList(record.BackgroundToolMessages);

        string[] bgReplies;
        if (record.BackgroundAssistantMessages.Count == 0)
        {
            bgReplies = [];
        }
        else
        {
            bgReplies = new string[record.BackgroundAssistantMessages.Count];
            for (int i = 0; i < record.BackgroundAssistantMessages.Count; i++)
                bgReplies[i] = ExtractText(record.BackgroundAssistantMessages[i]);
        }

        return new CommittedTurnSnapshot(
            _conversationId,
            record.TurnId,
            record.RequestId,
            ExtractText(record.UserMessage),
            record.AssistantMessage is null ? string.Empty : ExtractText(record.AssistantMessage),
            Array.AsReadOnly(copiedFgTools),
            Array.AsReadOnly(bgReplies),
            record.CommittedAtUtc,
            isBackgroundUpdate,
            Array.AsReadOnly(copiedBgTools));
    }

    private static ChatMessage[] CopyMessageList(IReadOnlyList<ChatMessage> messages)
    {
        if (messages.Count == 0)
            return [];
        var copied = new ChatMessage[messages.Count];
        for (int i = 0; i < messages.Count; i++)
            copied[i] = CopyMessage(messages[i]);
        return copied;
    }

    private static void AddAll(HashSet<ChatMessage> target, IReadOnlyList<ChatMessage> items)
    {
        for (int i = 0; i < items.Count; i++)
            target.Add(items[i]);
    }

    private static string ExtractText(ChatMessage message)
    {
        IReadOnlyList<ChatContent> content = message.Content;
        if (content.Count == 1 && content[0] is TextContent single)
            return single.Text;

        var sb = new StringBuilder();
        for (int i = 0; i < content.Count; i++)
        {
            if (content[i] is TextContent text)
                sb.Append(text.Text);
        }
        return sb.ToString();
    }

    private static string? NormalizeOptionalText(string? value) => string.IsNullOrWhiteSpace(value) ? null : value.Trim();

    internal static ChatMessage CopyMessage(ChatMessage message)
    {
        IReadOnlyList<ChatContent> content = message.Content;
        var copied = new ChatContent[content.Count];
        for (int i = 0; i < content.Count; i++)
            copied[i] = CopyContent(content[i]);
        return new ChatMessage(message.Role, copied);
    }

    private static ChatContent CopyContent(ChatContent content) => content switch
    {
        TextContent text => new TextContent(text.Text),
        ToolCallContent call => new ToolCallContent(call.CallId, call.ToolName, call.ArgumentsJson),
        ToolResultContent result => new ToolResultContent(result.CallId, result.ResultJson, result.IsError),
        AudioContent audio when audio.Bytes is not null => new AudioContent(audio.Bytes),
        AudioContent audio when audio.Path is not null => new AudioContent(audio.Path),
        ImageContent image when image.Bytes is not null => new ImageContent(image.Bytes),
        ImageContent image when image.Path is not null => new ImageContent(image.Path),
        _ => throw new InvalidOperationException($"Unsupported chat content type '{content.GetType().Name}'."),
    };

    private static bool IsUserVisible(ChatMessage message)
    {
        if (message.Role == ChatRole.Tool)
            return false;

        IReadOnlyList<ChatContent> content = message.Content;
        for (int i = 0; i < content.Count; i++)
        {
            if (content[i] is ToolCallContent)
                return false;
        }
        return true;
    }

    private bool ContainsReferenceLocked(ChatMessage target)
    {
        for (int i = _history.Count - 1; i >= 0; i--)
        {
            if (ReferenceEquals(_history[i], target))
                return true;
        }
        return false;
    }

    private void RemoveReferenceLocked(ChatMessage target)
    {
        for (int i = _history.Count - 1; i >= 0; i--)
        {
            if (ReferenceEquals(_history[i], target))
                _history.RemoveAt(i);
        }
    }

    private int FindTurnRecordIndexLocked(long turnId, ChatMessage userMessage)
    {
        for (int i = _turnRecords.Count - 1; i >= 0; i--)
        {
            ConversationTurnRecord record = _turnRecords[i];
            if (record.TurnId == turnId && ReferenceEquals(record.UserMessage, userMessage))
                return i;
        }
        return -1;
    }

    private int FindLastTurnRecordIndexLocked(long turnId)
    {
        for (int i = _turnRecords.Count - 1; i >= 0; i--)
        {
            if (_turnRecords[i].TurnId == turnId)
                return i;
        }
        return -1;
    }

    private static bool ContainsReference(IReadOnlyList<ChatMessage> list, ChatMessage target)
    {
        for (int i = 0; i < list.Count; i++)
        {
            if (ReferenceEquals(list[i], target))
                return true;
        }
        return false;
    }

    private static ChatMessage[] CombineMessages(IReadOnlyList<ChatMessage> existing, ChatMessage[] added)
    {
        var combined = new ChatMessage[existing.Count + added.Length];
        for (int i = 0; i < existing.Count; i++)
            combined[i] = existing[i];
        Array.Copy(added, 0, combined, existing.Count, added.Length);
        return combined;
    }
}
