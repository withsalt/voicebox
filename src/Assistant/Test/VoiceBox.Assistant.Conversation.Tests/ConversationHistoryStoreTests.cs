using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Internal.History;
using VoiceBox.Core.Services.LLMService.Models;
using Xunit;

namespace VoiceBox.Assistant.Conversation.Tests;

public sealed class ConversationHistoryStoreTests
{
    private static readonly ConversationToolId SampleTool = new("local", "search");

    [Fact]
    public void RecordBackgroundResult_WhileNextTurnPending_InsertsBeforePendingUserMessage()
    {
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 4, toolTranscriptRetentionTurns: 3);

        store.AddUserMessage(1, "user-1", additionalContext: null, out _);
        store.RecordToolActivity(1, "call-1", SampleTool, ConversationToolResultKind.Accepted);
        Assert.True(store.CommitGeneratedResponse(1, "bg-ack-1"));

        // Foreground turn 2 starts before turn 1's background tool finishes.
        store.AddUserMessage(2, "user-2", additionalContext: null, out _);

        ChatMessage[] bgTools =
        [
            new ChatMessage(ChatRole.Assistant, [new ToolCallContent("call-1", "local__search", "{}")]),
            ChatMessage.ToolResult("call-1", "{\"ok\":true}", isError: false),
        ];
        Assert.True(store.RecordBackgroundResult(1, "bg-result-1", bgTools));
        Assert.True(store.CommitGeneratedResponse(2, "assistant-2"));

        ChatMessage[] snapshot = store.GetModelTranscriptSnapshot();
        Assert.Equal(8, snapshot.Length);
        Assert.Equal(ChatRole.System, snapshot[0].Role);
        Assert.Equal("user-1", ((TextContent)snapshot[1].Content[0]).Text);
        Assert.Equal("bg-ack-1", ((TextContent)snapshot[2].Content[0]).Text);
        Assert.Equal(ChatRole.Assistant, snapshot[3].Role);
        Assert.IsType<ToolCallContent>(snapshot[3].Content[0]);
        Assert.Equal(ChatRole.Tool, snapshot[4].Role);
        Assert.Equal("bg-result-1", ((TextContent)snapshot[5].Content[0]).Text);
        Assert.Equal("user-2", ((TextContent)snapshot[6].Content[0]).Text);
        Assert.Equal("assistant-2", ((TextContent)snapshot[7].Content[0]).Text);
    }

    [Fact]
    public void RecordBackgroundResult_WithPendingTurnAtMaxHistoryTurns_DoesNotEvictOriginatingTurn()
    {
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 1, toolTranscriptRetentionTurns: 2);

        store.AddUserMessage(1, "user-1", additionalContext: null, out _);
        store.RecordToolActivity(1, "call-1", SampleTool, ConversationToolResultKind.Accepted);
        Assert.True(store.CommitGeneratedResponse(1, "bg-ack-1"));

        // Turn 2 is pending; committed turn count is still 1 (within MaxHistoryTurns = 1).
        store.AddUserMessage(2, "user-2", additionalContext: null, out _);
        Assert.True(store.RecordBackgroundResult(1, "bg-result-1", []));

        // Cancel turn 2: turn 1 and its background reply must remain intact.
        store.RemoveUnansweredUserMessage(2);

        ChatMessage[] visible = store.GetUserConversationHistorySnapshot();
        Assert.Equal(3, visible.Length);
        Assert.Equal("user-1", ((TextContent)visible[0].Content[0]).Text);
        Assert.Equal("bg-ack-1", ((TextContent)visible[1].Content[0]).Text);
        Assert.Equal("bg-result-1", ((TextContent)visible[2].Content[0]).Text);
    }

    [Fact]
    public void TrimHistory_CancelledToolTurnAuditRecord_DoesNotStealCommittedHistorySlots()
    {
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 2, toolTranscriptRetentionTurns: 2);

        store.AddUserMessage(1, "user-1", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(1, "assistant-1"));

        store.AddUserMessage(2, "user-2", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(2, "assistant-2"));

        // Turn 3 executes a tool then cancels before committing; its audit entry is preserved.
        store.AddUserMessage(3, "user-3-cancelled", additionalContext: null, out _);
        store.RecordToolActivity(3, "call-3", SampleTool, ConversationToolResultKind.Success);
        store.RemoveUnansweredUserMessage(3);

        // Turn 4 commits; MaxHistoryTurns = 2 should keep turns 2 and 4 (not evict turn 2 because of turn 3's audit entry).
        store.AddUserMessage(4, "user-4", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(4, "assistant-4"));

        ChatMessage[] visible = store.GetUserConversationHistorySnapshot();
        Assert.Equal(4, visible.Length);
        Assert.Equal("user-2", ((TextContent)visible[0].Content[0]).Text);
        Assert.Equal("assistant-2", ((TextContent)visible[1].Content[0]).Text);
        Assert.Equal("user-4", ((TextContent)visible[2].Content[0]).Text);
        Assert.Equal("assistant-4", ((TextContent)visible[3].Content[0]).Text);
        Assert.Single(store.GetToolAuditTrailSnapshot());
    }

    [Fact]
    public void RecordBackgroundResult_WithoutToolActivity_TrimsWholeTurnsInsteadOfSlicingMidTurn()
    {
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 1, toolTranscriptRetentionTurns: 0);

        store.AddUserMessage(1, "user-1", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(1, "ack-1"));
        Assert.True(store.RecordBackgroundResult(1, "bg-1", []));

        // Turn 1 now has 3 messages (user-1, ack-1, bg-1) and must still be preserved as 1 turn.
        ChatMessage[] visible = store.GetUserConversationHistorySnapshot();
        Assert.Equal(3, visible.Length);
        Assert.Equal("user-1", ((TextContent)visible[0].Content[0]).Text);
        Assert.Equal("ack-1", ((TextContent)visible[1].Content[0]).Text);
        Assert.Equal("bg-1", ((TextContent)visible[2].Content[0]).Text);
    }

    [Fact]
    public void RemoveUnansweredUserMessage_RepeatedCancelledToolTurns_EvictsPendingRecordsAndBoundsAuditTrail()
    {
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 2, toolTranscriptRetentionTurns: 2);

        for (int turnId = 1; turnId <= 100; turnId++)
        {
            store.AddUserMessage(turnId, $"cancelled-{turnId}", additionalContext: null, out _);
            store.RecordToolActivity(turnId, $"call-{turnId}", SampleTool, ConversationToolResultKind.Success);
            store.RemoveUnansweredUserMessage(turnId);
        }

        store.AddUserMessage(101, "user-101", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(101, "assistant-101"));
        store.AddUserMessage(102, "user-102", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(102, "assistant-102"));

        ChatMessage[] visible = store.GetUserConversationHistorySnapshot();
        Assert.Equal(4, visible.Length);
        Assert.Equal("user-101", ((TextContent)visible[0].Content[0]).Text);
        Assert.Equal("assistant-101", ((TextContent)visible[1].Content[0]).Text);
        Assert.Equal("user-102", ((TextContent)visible[2].Content[0]).Text);
        Assert.Equal("assistant-102", ((TextContent)visible[3].Content[0]).Text);

        ToolAuditRecord[] audit = store.GetToolAuditTrailSnapshot();
        Assert.Equal(64, audit.Length);
        Assert.Equal(100L, audit[^1].TurnId);
    }

    [Fact]
    public void TrimHistory_CancelledToolTurnBeforeCommittedTurns_DoesNotDoubleEvictCommittedTurns()
    {
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 2, toolTranscriptRetentionTurns: 2);

        store.AddUserMessage(1, "user-1", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(1, "assistant-1"));

        store.AddUserMessage(2, "user-2-cancelled", additionalContext: null, out _);
        store.RecordToolActivity(2, "call-2", SampleTool, ConversationToolResultKind.Success);
        store.RemoveUnansweredUserMessage(2);

        store.AddUserMessage(3, "user-3", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(3, "assistant-3"));

        store.AddUserMessage(4, "user-4", additionalContext: null, out _);
        Assert.True(store.CommitGeneratedResponse(4, "assistant-4"));

        ChatMessage[] visible = store.GetUserConversationHistorySnapshot();
        Assert.Equal(4, visible.Length);
        Assert.Equal("user-3", ((TextContent)visible[0].Content[0]).Text);
        Assert.Equal("assistant-3", ((TextContent)visible[1].Content[0]).Text);
        Assert.Equal("user-4", ((TextContent)visible[2].Content[0]).Text);
        Assert.Equal("assistant-4", ((TextContent)visible[3].Content[0]).Text);
        ToolAuditRecord auditEntry = Assert.Single(store.GetToolAuditTrailSnapshot());
        Assert.Equal(2L, auditEntry.TurnId);
        Assert.Equal("call-2", auditEntry.CallId);
    }

    [Fact]
    public void RecordToolActivity_LateTerminalOutcomeAfterCancelledTurnRemoval_UpdatesIndependentAuditTrail()
    {
        // Arrange
        var store = new ConversationHistoryStore("sys", maxHistoryTurns: 2, toolTranscriptRetentionTurns: 2);
        store.AddUserMessage(1, "cancelled-with-async-tool", additionalContext: null, out _);
        store.RecordToolActivity(1, "call-async", SampleTool, ConversationToolResultKind.Accepted);
        store.RemoveUnansweredUserMessage(1);

        // Act: Terminal tool completion arrives after turn 1 was already removed from _turnRecords.
        store.RecordToolActivity(1, "call-async", SampleTool, ConversationToolResultKind.Success);

        // Assert
        ToolAuditRecord entry = Assert.Single(store.GetToolAuditTrailSnapshot());
        Assert.Equal(1L, entry.TurnId);
        Assert.Equal("call-async", entry.CallId);
        Assert.Equal(ConversationToolResultKind.Success, entry.ResultKind);
    }
}
