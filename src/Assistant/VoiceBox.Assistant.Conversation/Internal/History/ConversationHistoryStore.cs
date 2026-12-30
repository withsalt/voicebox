using System.Text;
using System.Text.Json;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation.Internal.History;

/// <summary>
/// Owns one session's model transcript and the pending/committed state of each turn. Only the
/// session execution flow drives it; no external port can read or mutate a half-built turn.
/// </summary>
internal sealed class ConversationHistoryStore
{
    private const string AdditionalContextSeparator = "\n\n[附加上下文]\n";

    private readonly object _lock = new();
    private readonly string _systemPrompt;
    private readonly List<ChatMessage> _history = new();
    private readonly List<ConversationTurnRecord> _turnRecords = new();
    private readonly List<ToolAuditRecord> _toolAuditTrail = new();
    private readonly Dictionary<long, ChatMessage> _turnUserMessages = new();
    private readonly HashSet<long> _committedResponseTurnIds = new();
    private readonly int _maxHistoryTurns;
    private readonly int _maxAuditRecords;
    private readonly int _toolTranscriptRetentionTurns;
    private readonly int _maxPersistedToolResultBytes;

    public ConversationHistoryStore(string systemPrompt, int maxHistoryTurns, int toolTranscriptRetentionTurns = 0, int maxPersistedToolResultBytes = 8 * 1024)
    {
        if (maxHistoryTurns < 1)
            throw new ArgumentOutOfRangeException(nameof(maxHistoryTurns), "Max history turns must be >= 1.");
        if (toolTranscriptRetentionTurns < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(toolTranscriptRetentionTurns), "Tool transcript retention turns must be >= 0.");
        }
        if (maxPersistedToolResultBytes < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxPersistedToolResultBytes), "Max persisted tool result bytes must be >= 1.");
        }

        _systemPrompt = systemPrompt ?? string.Empty;
        _maxHistoryTurns = maxHistoryTurns;
        _maxAuditRecords = Math.Max(64, maxHistoryTurns * 16);
        _toolTranscriptRetentionTurns = toolTranscriptRetentionTurns;
        _maxPersistedToolResultBytes = maxPersistedToolResultBytes;
        _history.Add(ChatMessage.System(_systemPrompt));
    }

    /// <summary>
    /// Appends the user message and returns the prompt for this turn. Additional context is only
    /// attached to the returned system message; the committed transcript keeps the base prompt and
    /// never turns retrieved context into a permanent user message.
    /// </summary>
    public ChatMessage AddUserMessage(long turnId, string userText, string? additionalContext, out ChatMessage[] prompt)
    {
        var userMessage = ChatMessage.User(userText);
        lock (_lock)
        {
            _history.Add(userMessage);
            _turnUserMessages[turnId] = userMessage;
            _turnRecords.Add(new ConversationTurnRecord(turnId, userMessage, AssistantMessage: null, [], []));
            prompt = BuildPromptLocked(additionalContext);
        }

        return userMessage;
    }

    private ChatMessage[] BuildPromptLocked(string? additionalContext)
    {
        ChatMessage[] prompt = _history.ToArray();
        if (!string.IsNullOrWhiteSpace(additionalContext))
        {
            prompt[0] = ChatMessage.System(
                _systemPrompt.Length == 0
                    ? additionalContext.Trim()
                    : _systemPrompt + AdditionalContextSeparator + additionalContext.Trim());
        }

        return prompt;
    }

    /// <summary>
    /// Commits a completely generated turn: tool messages go between the user message and the
    /// spoken answer, then the assistant text (when non-empty). Empty or thinking-only replies
    /// still commit the user message and are trimmed by the same rules.
    /// </summary>
    public bool CommitGeneratedResponse(long turnId, string assistantText)
    {
        lock (_lock)
        {
            if (!_turnUserMessages.TryGetValue(turnId, out ChatMessage? userMessage))
                return false;
            return CommitGeneratedResponseLocked(turnId, userMessage, assistantText);
        }
    }

    private bool CommitGeneratedResponseLocked(long turnId, ChatMessage userMessage, string assistantText)
    {
        if (!_committedResponseTurnIds.Add(turnId))
            return false;

        if (!ContainsReferenceLocked(userMessage))
            _history.Add(userMessage);

        int turnRecordIndex = FindTurnRecordIndexLocked(turnId, userMessage);
        if (turnRecordIndex >= 0)
            AppendToolMessagesLocked(_turnRecords[turnRecordIndex].ToolMessages);

        ChatMessage? assistantMessage = null;
        if (!string.IsNullOrEmpty(assistantText))
        {
            assistantMessage = ChatMessage.Assistant(assistantText);
            _history.Add(assistantMessage);
        }
        if (turnRecordIndex == -1)
        {
            _turnRecords.Add(new ConversationTurnRecord(turnId, userMessage, assistantMessage, [], []));
        }
        else
        {
            _turnRecords[turnRecordIndex] = _turnRecords[turnRecordIndex] with
            {
                AssistantMessage = assistantMessage,
            };
        }
        _turnUserMessages.Remove(turnId);

        // Even an empty assistant reply commits the user message, so trimming must run
        // unconditionally to keep a long-running session bounded.
        TrimHistoryLocked();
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

    private void AppendToolMessagesLocked(IReadOnlyList<ChatMessage> toolMessages)
    {
        for (int i = 0; i < toolMessages.Count; i++)
        {
            ChatMessage message = toolMessages[i];
            if (!ContainsReferenceLocked(message))
                _history.Add(message);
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
                // Update the independent audit trail even if a cancelled or trimmed turn record was already removed.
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
                // A delayed acknowledgement must never overwrite the terminal outcome of a fast
                // background execution.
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

    /// <summary>
    /// Stores the provider transcript slice a tool round produced. The messages stay pending on
    /// the turn record until the turn commits, so an interrupted turn discards them together with
    /// its user message and no orphaned tool call can reach a later prompt.
    /// </summary>
    public void RecordToolExchange(long turnId, IReadOnlyList<ChatMessage> toolMessages)
    {
        ArgumentNullException.ThrowIfNull(toolMessages);
        if (_toolTranscriptRetentionTurns == 0 || toolMessages.Count == 0)
            return;

        lock (_lock)
        {
            int index = FindLastTurnRecordIndexLocked(turnId);
            if (index < 0)
                return;

            ConversationTurnRecord record = _turnRecords[index];
            IReadOnlyList<ChatMessage> existing = record.ToolMessages;
            var retained = new ChatMessage[existing.Count + toolMessages.Count];
            for (int i = 0; i < existing.Count; i++)
                retained[i] = existing[i];
            for (int i = 0; i < toolMessages.Count; i++)
                retained[existing.Count + i] = TruncateToolResultIfNeeded(toolMessages[i]);
            _turnRecords[index] = record with { ToolMessages = retained };
        }
    }

    private ChatMessage TruncateToolResultIfNeeded(ChatMessage message)
    {
        if (message.Role != ChatRole.Tool || message.Content.Count != 1 || message.Content[0] is not ToolResultContent result)
            return message;

        if ((long)result.ResultJson.Length * 3 <= _maxPersistedToolResultBytes)
            return message;

        int byteCount = Encoding.UTF8.GetByteCount(result.ResultJson);
        if (byteCount <= _maxPersistedToolResultBytes)
            return message;

        string replacement = JsonSerializer.Serialize(new
        {
            __truncated = true,
            __originalBytes = byteCount,
            note = "This tool result was truncated for context retention. Call the tool again if the full payload is required.",
        });
        return ChatMessage.ToolResult(result.CallId, replacement, result.IsError);
    }

    /// <summary>
    /// Adds the background tool exchange and summary atomically to a committed originating turn.
    /// Background execution is admitted only after the foreground acknowledgement commits.
    /// Results for canceled or expired turns do not recreate those turns.
    /// </summary>
    public bool RecordBackgroundResult(long turnId, string assistantText, IReadOnlyList<ChatMessage> toolMessages)
    {
        ArgumentNullException.ThrowIfNull(toolMessages);
        if (string.IsNullOrWhiteSpace(assistantText))
            return false;

        lock (_lock)
        {
            int index = FindLastTurnRecordIndexLocked(turnId);
            if (index < 0 || !_committedResponseTurnIds.Contains(turnId))
                return false;

            ConversationTurnRecord record = _turnRecords[index];
            ChatMessage[] retained;
            if (_toolTranscriptRetentionTurns == 0 || toolMessages.Count == 0)
            {
                retained = [];
            }
            else
            {
                retained = new ChatMessage[toolMessages.Count];
                for (int i = 0; i < toolMessages.Count; i++)
                    retained[i] = TruncateToolResultIfNeeded(toolMessages[i]);
            }

            var message = ChatMessage.Assistant(assistantText);
            ChatMessage[] combinedTools = retained.Length == 0
                ? (record.ToolMessages is ChatMessage[] arr ? arr : [.. record.ToolMessages])
                : CombineMessages(record.ToolMessages, retained);
            var combinedBackground = new ChatMessage[record.BackgroundAssistantMessages.Count + 1];
            for (int i = 0; i < record.BackgroundAssistantMessages.Count; i++)
                combinedBackground[i] = record.BackgroundAssistantMessages[i];
            combinedBackground[^1] = message;

            _turnRecords[index] = record with
            {
                ToolMessages = combinedTools,
                BackgroundAssistantMessages = combinedBackground,
            };

            int insertIndex = FindBackgroundInsertIndexLocked();
            InsertToolMessagesLocked(insertIndex, retained, out int insertedCount);
            _history.Insert(insertIndex + insertedCount, message);
            TrimHistoryLocked();
            return true;
        }
    }

    internal int CommittedResponseTurnCount
    {
        get
        {
            lock (_lock)
                return _committedResponseTurnIds.Count;
        }
    }

    /// <summary>
    /// Committed model transcript copy (including the system message). Used internally to build
    /// the next prompt; callers outside the session get a copied projection.
    /// </summary>
    public ChatMessage[] GetModelTranscriptSnapshot()
    {
        lock (_lock)
            return _history.ToArray();
    }

    /// <summary>
    /// Committed model transcript without the system message, copied for an external observer.
    /// </summary>
    public IReadOnlyList<ChatMessage> GetCommittedTranscriptCopy()
    {
        ChatMessage[] snapshot;
        lock (_lock)
        {
            int count = _history.Count - 1;
            if (count <= 0)
                return Array.Empty<ChatMessage>();
            snapshot = new ChatMessage[count];
            _history.CopyTo(1, snapshot, 0, count);
        }

        for (int i = 0; i < snapshot.Length; i++)
            snapshot[i] = CopyMessage(snapshot[i]);
        return Array.AsReadOnly(snapshot);
    }

    /// <summary>
    /// Product-facing projection: the user turns and the assistant replies they saw.
    /// </summary>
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

    private static ChatMessage CopyMessage(ChatMessage message)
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

    /// <summary>
    /// Audit projection over per-turn records: one entry per tool call, including outcomes recorded
    /// before a model round completes.
    /// </summary>
    public ToolAuditRecord[] GetToolAuditTrailSnapshot()
    {
        lock (_lock)
            return _toolAuditTrail.ToArray();
    }

    /// <summary>
    /// Keeps the most recent <c>MaxHistoryTurns</c> user/assistant turns; the system message stays
    /// pinned. Text-only turns trim by message count so their prompt stays byte-identical; once a
    /// retained turn carries tool correlation, whole turns are dropped instead.
    /// </summary>
    private void TrimHistoryLocked()
    {
        if (HasToolCorrelatedRecordsLocked())
        {
            TrimToolTranscriptRetentionLocked();
            TrimToolCorrelatedTurnsLocked();
            return;
        }

        long maxConvMessages = (long)_maxHistoryTurns * 2;
        int convMessages = _history.Count - 1;
        if (convMessages <= maxConvMessages) return;

        int drop = checked((int)(convMessages - maxConvMessages));
        _history.RemoveRange(1, drop);

        if (_history[1].Role != ChatRole.User)
            _history.RemoveAt(1);

        for (int i = _turnRecords.Count - 1; i >= 0; i--)
        {
            if (!ContainsReferenceLocked(_turnRecords[i].UserMessage))
            {
                _committedResponseTurnIds.Remove(_turnRecords[i].TurnId);
                _turnRecords.RemoveAt(i);
            }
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

    private bool HasToolCorrelatedRecordsLocked()
    {
        for (int i = 0; i < _turnRecords.Count; i++)
        {
            ConversationTurnRecord record = _turnRecords[i];
            if (record.ToolActivity.Count > 0 || record.ToolMessages.Count > 0 || record.BackgroundAssistantMessages.Count > 0)
                return true;
        }

        return false;
    }

    private void TrimToolCorrelatedTurnsLocked()
    {
        while (_committedResponseTurnIds.Count > _maxHistoryTurns && _turnRecords.Count > 0)
        {
            int dropIndex = -1;
            for (int i = 0; i < _turnRecords.Count; i++)
            {
                if (_committedResponseTurnIds.Contains(_turnRecords[i].TurnId))
                {
                    dropIndex = i;
                    break;
                }
            }
            if (dropIndex < 0)
                break;

            ConversationTurnRecord oldest = _turnRecords[dropIndex];
            _turnRecords.RemoveAt(dropIndex);
            _committedResponseTurnIds.Remove(oldest.TurnId);
            for (int i = _history.Count - 1; i >= 1; i--)
            {
                ChatMessage message = _history[i];
                if (ReferenceEquals(message, oldest.UserMessage) ||
                    (oldest.AssistantMessage is not null && ReferenceEquals(message, oldest.AssistantMessage)) ||
                    ContainsReference(oldest.BackgroundAssistantMessages, message) ||
                    ContainsReference(oldest.ToolMessages, message))
                {
                    _history.RemoveAt(i);
                }
            }
        }
    }

    private void TrimToolTranscriptRetentionLocked()
    {
        int turnsWithToolMessages = 0;
        for (int index = 0; index < _turnRecords.Count; index++)
        {
            ConversationTurnRecord record = _turnRecords[index];
            if (record.ToolMessages.Count > 0 && !_turnUserMessages.ContainsKey(record.TurnId))
                turnsWithToolMessages++;
        }
        if (turnsWithToolMessages <= _toolTranscriptRetentionTurns)
            return;

        int dropCount = turnsWithToolMessages - _toolTranscriptRetentionTurns;
        for (int index = 0; index < _turnRecords.Count && dropCount > 0; index++)
        {
            ConversationTurnRecord record = _turnRecords[index];
            if (record.ToolMessages.Count == 0 || _turnUserMessages.ContainsKey(record.TurnId))
                continue;

            for (int i = _history.Count - 1; i >= 1; i--)
            {
                if (ContainsReference(record.ToolMessages, _history[i]))
                    _history.RemoveAt(i);
            }
            _turnRecords[index] = record with { ToolMessages = Array.Empty<ChatMessage>() };
            dropCount--;
        }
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
