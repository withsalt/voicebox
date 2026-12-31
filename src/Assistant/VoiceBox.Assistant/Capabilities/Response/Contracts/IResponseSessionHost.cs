using VoiceBox.Assistant.Api.Events;

namespace VoiceBox.Assistant.Capabilities.Response.Contracts;

/// <summary>
/// 响应模块纯单向宿主契约：仅提供回合操作令牌租约、操作代次栅栏校验与事件/状态上报，
/// 绝不包含任何控制面业务决策或输入/回声/打断门控副作用。
/// </summary>
internal interface IResponseSessionHost
{
    bool IsCurrentOperation(long turnId, long operationId);

    bool TryAcquireOperationToken(long turnId, long operationId, out IDisposable? lease, out CancellationToken turnToken);

    ValueTask<bool> TryTransitionToSpeakingAsync(long turnId, long operationId, CancellationToken cancellationToken);

    bool TryPublishTextDelta(long turnId, long operationId, ResponseTextDeltaEventArgs args);

    ValueTask PublishResponseGeneratedAsync(long turnId, long operationId, string text, CancellationToken cancellationToken);

    ValueTask PublishPlaybackCompletedAsync(long turnId, long operationId, string spokenText, TimeSpan duration, CancellationToken cancellationToken);

    ValueTask PublishResponseTerminatedAsync(long turnId, long operationId, bool isFailure);
}
