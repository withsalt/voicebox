using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 目录式原子 JSON 会话快照存储：每用户独立保存为 <c>&lt;root&gt;/{userId}.snapshot.json</c>，
/// 通过临时文件 + 原子替换防止半写损坏，并强制校验 <see cref="ConversationUser.IsValidUserId"/> 防路径穿越。
/// </summary>
public sealed class FileConversationSnapshotStore : IConversationSnapshotStore
{
    public const int CurrentFormatVersion = 1;
    public const string CurrentSchema = "conversation-snapshot-v1";
    private const int MaxSnapshotBytes = 4 * 1024 * 1024;

    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    private readonly string _rootDirectory;

    public FileConversationSnapshotStore(string rootDirectory)
    {
        if (string.IsNullOrWhiteSpace(rootDirectory))
            throw new ArgumentException("Root directory cannot be null or whitespace.", nameof(rootDirectory));
        _rootDirectory = Path.GetFullPath(rootDirectory);
    }

    public string RootDirectory => _rootDirectory;

    public string ResolveUserPath(string userId)
    {
        if (!ConversationUser.IsValidUserId(userId))
            throw new ArgumentException("UserId must be a valid user identifier.", nameof(userId));
        return Path.Combine(_rootDirectory, $"{userId}.snapshot.json");
    }

    public async ValueTask<ConversationSessionSnapshot?> LoadAsync(string userId, CancellationToken cancellationToken = default)
    {
        string path = ResolveUserPath(userId);
        if (!File.Exists(path))
            return null;

        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, bufferSize: 4096, FileOptions.Asynchronous);
        if (stream.Length <= 0)
            return null;
        if (stream.Length > MaxSnapshotBytes)
            throw new InvalidDataException($"Conversation snapshot '{path}' exceeds maximum size ({stream.Length} bytes).");

        SnapshotDocument document = await JsonSerializer.DeserializeAsync<SnapshotDocument>(stream, JsonOptions, cancellationToken).ConfigureAwait(false)
            ?? throw new InvalidDataException($"Conversation snapshot '{path}' is empty.");
        return Decode(document, userId, path);
    }

    public async ValueTask SaveAsync(string userId, ConversationSessionSnapshot snapshot, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        string path = ResolveUserPath(userId);
        Directory.CreateDirectory(_rootDirectory);

        string tempPath = Path.Combine(_rootDirectory, $".{userId}.{Guid.NewGuid():N}.tmp");
        SnapshotDocument document = Encode(userId, snapshot);
        try
        {
            const FileOptions writeOpts = FileOptions.Asynchronous | FileOptions.WriteThrough;
            await using (var stream = new FileStream(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 4096, writeOpts))
            {
                await JsonSerializer.SerializeAsync(stream, document, JsonOptions, cancellationToken).ConfigureAwait(false);
                if (stream.Length > MaxSnapshotBytes)
                {
                    throw new InvalidOperationException(
                        $"Conversation snapshot for user '{userId}' exceeds maximum size ({stream.Length} > {MaxSnapshotBytes} bytes).");
                }
                await stream.FlushAsync(cancellationToken).ConfigureAwait(false);
            }

            File.Move(tempPath, path, overwrite: true);
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
        }
    }

    public ValueTask DeleteAsync(string userId, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string path = ResolveUserPath(userId);
        if (File.Exists(path))
            File.Delete(path);
        return ValueTask.CompletedTask;
    }

    private static SnapshotDocument Encode(string userId, ConversationSessionSnapshot snapshot)
        => new()
        {
            FormatVersion = CurrentFormatVersion,
            Schema = CurrentSchema,
            UserId = userId,
            ConversationId = snapshot.ConversationId,
            RollingSummary = snapshot.RollingSummary,
            LastTurnId = snapshot.LastTurnId,
            SavedAtUtc = DateTimeOffset.UtcNow,
            Turns = snapshot.Turns.Select(EncodeTurn).ToList(),
        };

    private static TurnDocument EncodeTurn(CommittedTurnSnapshot turn)
        => new()
        {
            TurnId = turn.TurnId,
            RequestId = turn.RequestId,
            UserText = turn.UserText,
            AssistantText = turn.AssistantText,
            CommittedAtUtc = turn.CommittedAtUtc,
            ToolMessages = turn.ToolMessages.Count == 0 ? null : turn.ToolMessages.Select(EncodeMessage).ToList(),
            BackgroundReplies = turn.BackgroundReplies.Count == 0 ? null : turn.BackgroundReplies.ToList(),
            BackgroundToolMessages = turn.BackgroundToolMessages.Count == 0 ? null : turn.BackgroundToolMessages.Select(EncodeMessage).ToList(),
        };

    private static MessageDocument EncodeMessage(ChatMessage message)
        => new()
        {
            Role = message.Role.ToString(),
            Parts = message.Content.Select(EncodePart).ToList(),
        };

    private static PartDocument EncodePart(ChatContent part)
        => part switch
        {
            TextContent text => new PartDocument { Kind = "text", Text = text.Text },
            ToolCallContent call => new PartDocument { Kind = "tool_call", CallId = call.CallId, ToolName = call.ToolName, Json = call.ArgumentsJson },
            ToolResultContent result => new PartDocument { Kind = "tool_result", CallId = result.CallId, Json = result.ResultJson, IsError = result.IsError },
            _ => throw new NotSupportedException($"Unsupported chat content type '{part.GetType().Name}' in conversation snapshot."),
        };

    private static ConversationSessionSnapshot Decode(SnapshotDocument doc, string expectedUserId, string path)
    {
        if (doc.FormatVersion != CurrentFormatVersion || !string.Equals(doc.Schema, CurrentSchema, StringComparison.Ordinal))
            throw new InvalidDataException($"Conversation snapshot '{path}' uses unsupported format {doc.FormatVersion} ('{doc.Schema}').");
        if (!string.Equals(doc.UserId, expectedUserId, StringComparison.Ordinal))
            throw new InvalidDataException($"Conversation snapshot '{path}' belongs to user '{doc.UserId}', expected '{expectedUserId}'.");
        if (string.IsNullOrWhiteSpace(doc.ConversationId))
            throw new InvalidDataException($"Conversation snapshot '{path}' has no conversationId.");

        var turns = new List<CommittedTurnSnapshot>(doc.Turns?.Count ?? 0);
        foreach (TurnDocument turn in doc.Turns ?? [])
        {
            if (turn is null)
                throw new InvalidDataException($"Conversation snapshot '{path}' contains a null turn.");
            turns.Add(new CommittedTurnSnapshot(
                doc.ConversationId,
                turn.TurnId,
                turn.RequestId,
                turn.UserText ?? string.Empty,
                turn.AssistantText ?? string.Empty,
                DecodeMessages(turn.ToolMessages, path),
                turn.BackgroundReplies is null ? Array.Empty<string>() : turn.BackgroundReplies.ToArray(),
                turn.CommittedAtUtc,
                IsBackgroundUpdate: false,
                BackgroundToolMessages: DecodeMessages(turn.BackgroundToolMessages, path)));
        }

        return new ConversationSessionSnapshot(doc.ConversationId, doc.RollingSummary, doc.LastTurnId, turns.AsReadOnly());
    }

    private static IReadOnlyList<ChatMessage> DecodeMessages(List<MessageDocument>? docs, string path)
    {
        if (docs is null || docs.Count == 0)
            return Array.Empty<ChatMessage>();

        var result = new ChatMessage[docs.Count];
        for (int i = 0; i < docs.Count; i++)
        {
            MessageDocument doc = docs[i] ?? throw new InvalidDataException($"Conversation snapshot '{path}' contains a null message.");
            if (!Enum.TryParse(doc.Role, ignoreCase: true, out ChatRole role))
                throw new InvalidDataException($"Conversation snapshot '{path}' contains invalid role '{doc.Role}'.");

            var parts = new List<ChatContent>(doc.Parts?.Count ?? 0);
            foreach (PartDocument part in doc.Parts ?? [])
            {
                if (part is null)
                    throw new InvalidDataException($"Conversation snapshot '{path}' contains a null content part.");
                parts.Add(part.Kind switch
                {
                    "text" => new TextContent(part.Text ?? string.Empty),
                    "tool_call" => new ToolCallContent(part.CallId ?? string.Empty, part.ToolName ?? string.Empty, part.Json ?? "{}"),
                    "tool_result" => new ToolResultContent(part.CallId ?? string.Empty, part.Json ?? string.Empty, part.IsError ?? false),
                    _ => throw new InvalidDataException($"Conversation snapshot '{path}' contains unsupported part kind '{part.Kind}'."),
                });
            }

            result[i] = new ChatMessage(role, parts);
        }

        return result;
    }

    private sealed class SnapshotDocument
    {
        public int FormatVersion { get; set; }
        public string? Schema { get; set; }
        public string? UserId { get; set; }
        public string? ConversationId { get; set; }
        public string? RollingSummary { get; set; }
        public long LastTurnId { get; set; }
        public DateTimeOffset SavedAtUtc { get; set; }
        public List<TurnDocument>? Turns { get; set; }
    }

    private sealed class TurnDocument
    {
        public long TurnId { get; set; }
        public Guid RequestId { get; set; }
        public string? UserText { get; set; }
        public string? AssistantText { get; set; }
        public DateTimeOffset CommittedAtUtc { get; set; }
        public List<MessageDocument>? ToolMessages { get; set; }
        public List<string>? BackgroundReplies { get; set; }
        public List<MessageDocument>? BackgroundToolMessages { get; set; }
    }

    private sealed class MessageDocument
    {
        public string? Role { get; set; }
        public List<PartDocument>? Parts { get; set; }
    }

    private sealed class PartDocument
    {
        public string? Kind { get; set; }
        public string? Text { get; set; }
        public string? CallId { get; set; }
        public string? ToolName { get; set; }
        public string? Json { get; set; }
        public bool? IsError { get; set; }
    }
}
