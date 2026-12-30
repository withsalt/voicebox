using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Conversation.Internal;
using VoiceBox.Assistant.Conversation.Internal.Context;
using VoiceBox.Assistant.Conversation.Internal.Execution;
using VoiceBox.Core.Services.LlmService;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 基础 LLM 会话：有限内存历史、token 预算控制、异步滚动摘要、观察者与流式输出。
/// </summary>
/// <remarks>
/// 构造完成即可使用，不需要启动步骤。借用调用方的 <see cref="IStreamingLlmService"/>；会话创建并
/// 拥有 provider conversation。历史只在完全生成后提交，取消或失败清理暂存状态。
/// </remarks>
public sealed class LlmConversationSession : IConversationSession, IConversationSnapshotProvider
{
    private readonly ConversationSessionCore _core;

    internal LlmConversationSession(
        string conversationId,
        LlmConversationOptions options,
        IReadOnlyList<IConversationContextProvider> contextProviders,
        IReadOnlyList<IConversationTurnObserver> turnObservers,
        ITokenEstimator? tokenEstimator,
        IConversationCompactor? compactor,
        ConversationSessionSnapshot? initialSnapshot,
        IStreamingLlmService service,
        ILogger logger,
        string? boundUserId = null,
        IConversationSnapshotStore? snapshotStore = null,
        string? snapshotUserId = null)
    {
        var contextManager = new ConversationContextManager(conversationId, options, tokenEstimator, turnObservers, compactor, initialSnapshot, logger);
        _core = new ConversationSessionCore(
            conversationId,
            contextManager,
            options,
            contextProviders,
            new TextOnlyTurnExecutor(service),
            logger,
            boundUserId,
            snapshotStore,
            snapshotUserId);
    }

    public string ConversationId => _core.ConversationId;

    public IAsyncEnumerable<ConversationEvent> StreamAsync(ConversationRequest request, CancellationToken cancellationToken = default)
        => _core.StreamAsync(request, cancellationToken);

    public ConversationSessionSnapshot ExportSnapshot() => _core.ExportSnapshot();

    public ValueTask DisposeAsync() => _core.DisposeAsync();
}
