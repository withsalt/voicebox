namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>后台消息回合准入契约（默认由 <see cref="ControlChannel"/> 实现，同时作为后台投递控制器的单测隔离边界）。</summary>
internal interface IBackgroundTurnAdmitter
{
    bool CanAcceptSignals { get; }

    bool HasTerminalFault { get; }

    long NextOperationId();

    ValueTask<ControlVerdict> TryAdmitBackgroundResponseAsync(
        long turnId,
        long operationId,
        string? userId,
        bool requireOwnerFocus,
        CancellationToken cancellationToken = default);

    ValueTask<ControlVerdict> CompleteBackgroundTurnAsync(long turnId, CancellationToken cancellationToken = default);
}
