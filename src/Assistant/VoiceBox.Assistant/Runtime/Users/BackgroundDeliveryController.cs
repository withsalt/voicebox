using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>
/// 后台消息投递编排器（实现 <see cref="ILifecycleParticipant"/>）。
/// - 订阅 <see cref="UserSlotRegistry.SessionActivated"/> 原子快照驱动 <see cref="ConversationBackgroundBridge"/>（零 Bind* 回绑）；
/// - 使用 <see cref="BackgroundDeliveryOutcome"/> 四态精准区分播完、播前抢占重试、播中打断与停机取消，且通过 <see cref="StateStore.WaitForChangeAsync"/> 零自旋等待（修复 BUG-09）；
/// - 通过 <see cref="ResponseCoordinator"/> 链接回合令牌与控制器停机令牌，使前台用户打断精准识别为 <see cref="BackgroundDeliveryOutcome.Interrupted"/>。
/// </summary>
internal sealed class BackgroundDeliveryController : ILifecycleParticipant, IDisposable
{
    private readonly UserSlotRegistry _registry;
    private readonly StateStore _stateStore;
    private readonly IBackgroundTurnAdmitter _admitter;
    private readonly ResponseCoordinator _responses;
    private readonly VoiceAssistantOptions _options;
    private readonly bool _voiceprintMode;
    private readonly IRuntimeTaskTracker _tasks;
    private readonly CancellationToken _runtimeStoppingToken;
    private readonly ILogger _logger;
    private readonly Lock _sync = new();

    private CancellationTokenSource? _runCts;
    private bool _started;
    private int _disposed;

    public BackgroundDeliveryController(
        RuntimeContext runtime,
        UserSlotRegistry registry,
        ResponseCoordinator responses,
        VoiceAssistantOptions options,
        bool voiceprintMode,
        IBackgroundTurnAdmitter? admitter = null,
        ILogger? logger = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        _registry = registry ?? throw new ArgumentNullException(nameof(registry));
        _stateStore = runtime.State;
        _admitter = admitter ?? runtime.Control;
        _responses = responses ?? throw new ArgumentNullException(nameof(responses));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _voiceprintMode = voiceprintMode;
        _tasks = runtime.Tasks;
        _runtimeStoppingToken = runtime.StoppingToken;
        _logger = logger ?? runtime.Loggers.CreateLogger<BackgroundDeliveryController>();
    }

    public string Name => nameof(BackgroundDeliveryController);

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started)
                return Task.CompletedTask;

            _started = true;
            _runCts = CancellationTokenSource.CreateLinkedTokenSource(_runtimeStoppingToken);
        }

        _registry.SessionActivated += OnSessionActivated;
        foreach (UserSessionActivation activation in _registry.SnapshotActiveBackgroundSessions())
            StartBridgeForActivation(activation);

        return Task.CompletedTask;
    }

    public void NotifyUserFocused(string userId)
    {
        if (string.IsNullOrEmpty(userId))
            return;

        PendingBackgroundInbox? inbox = _registry.TryGetInbox(userId);
        if (inbox is null || !inbox.HasPending)
            return;

        TrySchedulePendingDrain(userId, inbox);
    }

    public async Task<BackgroundDeliveryOutcome> PlayAsync(
        string userId,
        string text,
        bool requireOwnerFocus,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(userId);
        using CancellationTokenSource? linked = TryCreateLinkedRunCts(cancellationToken, _runtimeStoppingToken);
        if (linked is null)
            return BackgroundDeliveryOutcome.Cancelled;

        CancellationToken token = linked.Token;

        try
        {
            while (true)
            {
                if (token.IsCancellationRequested || !_admitter.CanAcceptSignals)
                    return BackgroundDeliveryOutcome.Cancelled;

                AssistantSnapshot observed = _stateStore.Current;
                if (observed.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                    return BackgroundDeliveryOutcome.Cancelled;

                if (observed.Phase != LifecyclePhase.Running)
                {
                    await _stateStore.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                    continue;
                }

                if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(observed, userId))
                    return BackgroundDeliveryOutcome.HeldForRetry;

                if (observed.ConversationState != AssistantState.Idle)
                {
                    await _stateStore.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                    continue;
                }

                long turnId = observed.NextTurnOrdinal;
                long operationId = _admitter.NextOperationId();
                ControlVerdict admission = await _admitter
                    .TryAdmitBackgroundResponseAsync(turnId, operationId, userId, requireOwnerFocus, token)
                    .ConfigureAwait(false);
                if (!admission.Accepted)
                {
                    if (!_admitter.CanAcceptSignals || token.IsCancellationRequested)
                        return BackgroundDeliveryOutcome.Cancelled;

                    AssistantSnapshot latest = _stateStore.Current;
                    if (latest.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                        return BackgroundDeliveryOutcome.Cancelled;
                    if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(latest, userId))
                        return BackgroundDeliveryOutcome.HeldForRetry;

                    if (ReferenceEquals(observed, latest))
                        await _stateStore.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                    continue;
                }

                BackgroundTurnOutcome turnOutcome;
                try
                {
                    turnOutcome = await _responses
                        .RunBackgroundTextTurnAsync(turnId, operationId, userId, text, token)
                        .ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (token.IsCancellationRequested || _runtimeStoppingToken.IsCancellationRequested)
                {
                    return BackgroundDeliveryOutcome.Cancelled;
                }
                finally
                {
                    try
                    {
                        _ = await _admitter.CompleteBackgroundTurnAsync(turnId, CancellationToken.None).ConfigureAwait(false);
                    }
                    catch (OperationCanceledException) when (IsStoppingOrFaulted(token)) { }
                    catch (InvalidOperationException) when (IsStoppingOrFaulted(token)) { }
                }

                return turnOutcome switch
                {
                    BackgroundTurnOutcome.Played => BackgroundDeliveryOutcome.Played,
                    BackgroundTurnOutcome.InterruptedDuringPlayback => BackgroundDeliveryOutcome.Interrupted,
                    BackgroundTurnOutcome.PreemptedBeforeSpeaking => token.IsCancellationRequested || !_admitter.CanAcceptSignals
                        ? BackgroundDeliveryOutcome.Cancelled
                        : BackgroundDeliveryOutcome.HeldForRetry,
                    _ => BackgroundDeliveryOutcome.Played,
                };
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested || _runtimeStoppingToken.IsCancellationRequested)
        {
            return BackgroundDeliveryOutcome.Cancelled;
        }
    }

    public async Task StopAsync()
    {
        CancellationTokenSource? runCts;
        lock (_sync)
        {
            if (!_started && _runCts is null)
                return;

            _started = false;
            runCts = _runCts;
            _runCts = null;
        }

        _registry.SessionActivated -= OnSessionActivated;
        if (runCts is not null)
        {
            try { await runCts.CancelAsync().ConfigureAwait(false); } catch { }
            runCts.Dispose();
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        await StopAsync().ConfigureAwait(false);
    }

    public void Dispose()
    {
        try { DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        catch { }
    }

    private void OnSessionActivated(object? sender, UserSessionActivatedEventArgs e)
        => StartBridgeForActivation(e.Activation);

    private void StartBridgeForActivation(UserSessionActivation activation)
    {
        // 先注册 slot bridge 句柄，保证并发 StopAndReleaseSlotAsync 在释放 slotCts 前等待本桥接启动收敛，杜绝 ObjectDisposedException。
        TaskCompletionSource<Task>? bridgeHandle = _registry.TryBeginSlotBridge(activation.UserId, activation.SlotToken);
        if (bridgeHandle is null)
            return;

        CancellationTokenSource? bridgeCts = TryCreateLinkedRunCts(activation.SlotToken, default);
        if (bridgeCts is null)
        {
            bridgeHandle.TrySetResult(Task.CompletedTask);
            return;
        }

        try
        {
            Task bridgeTask = RunBridgeAsync(activation, bridgeCts);
            bridgeHandle.TrySetResult(bridgeTask);
            _tasks.Track(bridgeTask, $"conversation.background-output.{activation.UserId}", ownerTurnId: null);
        }
        catch
        {
            bridgeCts.Dispose();
            bridgeHandle.TrySetResult(Task.CompletedTask);
            throw;
        }
    }

    private async Task RunBridgeAsync(UserSessionActivation activation, CancellationTokenSource bridgeCts)
    {
        using (bridgeCts)
        {
            var delivery = new SlotBackgroundDelivery(this, activation.UserId);
            var bridge = new ConversationBackgroundBridge(activation.BackgroundOutput, activation.Adapter, delivery, _logger);
            await bridge.RunAsync(bridgeCts.Token).ConfigureAwait(false);
        }
    }

    private CancellationTokenSource? TryCreateLinkedRunCts(CancellationToken secondary, CancellationToken tertiary)
    {
        lock (_sync)
        {
            if (!_started || _runCts is null || _runCts.IsCancellationRequested || secondary.IsCancellationRequested || tertiary.IsCancellationRequested)
                return null;

            try
            {
                return tertiary.CanBeCanceled
                    ? CancellationTokenSource.CreateLinkedTokenSource(_runCts.Token, secondary, tertiary)
                    : CancellationTokenSource.CreateLinkedTokenSource(_runCts.Token, secondary);
            }
            catch (ObjectDisposedException)
            {
                return null;
            }
        }
    }

    private async Task HandleBackgroundMessageAsync(string slotUserId, ConversationBackgroundMessage message, CancellationToken cancellationToken)
    {
        if (!string.Equals(message.UserId, slotUserId, StringComparison.Ordinal))
        {
            _logger.LogWarning(
                "Dropping background message whose UserId '{MessageUserId}' does not match slot '{SlotUserId}'.",
                message.UserId,
                slotUserId);
            return;
        }

        PendingBackgroundInbox? inbox = _registry.TryGetInbox(slotUserId);
        if (inbox is null)
            return;

        bool requireOwnerFocus = RequiresOwnerFocus(message);
        if (!requireOwnerFocus)
        {
            while (!cancellationToken.IsCancellationRequested && _admitter.CanAcceptSignals)
            {
                AssistantSnapshot beforeAttempt = _stateStore.Current;
                BackgroundDeliveryOutcome publicOutcome = await PlayAsync(
                    slotUserId,
                    message.Text,
                    requireOwnerFocus: false,
                    cancellationToken).ConfigureAwait(false);
                if (publicOutcome != BackgroundDeliveryOutcome.HeldForRetry)
                    return;

                AssistantSnapshot afterAttempt = _stateStore.Current;
                if (afterAttempt.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                    return;

                if (afterAttempt.ConversationState != AssistantState.Idle || ReferenceEquals(beforeAttempt, afterAttempt))
                    await _stateStore.WaitForChangeAsync(afterAttempt, cancellationToken).ConfigureAwait(false);
            }

            return;
        }

        bool focusedNow = IsOwnerEligibleForPrivatePlayback(_stateStore.Current, slotUserId);
        if (!focusedNow || inbox.HasPending || inbox.IsDrainActive)
        {
            inbox.Enqueue(message);
            _logger.LogDebug(
                "Queued private background message for user '{UserId}' (focused={Focused}, inboxCount={Count}).",
                slotUserId,
                focusedNow,
                inbox.Count);
            if (IsOwnerEligibleForPrivatePlayback(_stateStore.Current, slotUserId))
                TrySchedulePendingDrain(slotUserId, inbox);
            return;
        }

        BackgroundDeliveryOutcome outcome = await PlayAsync(slotUserId, message.Text, requireOwnerFocus: true, cancellationToken).ConfigureAwait(false);
        if (outcome == BackgroundDeliveryOutcome.HeldForRetry)
        {
            inbox.RequeueFront(message);
            _logger.LogDebug(
                "Held private background message for retry for user '{UserId}' (inboxCount={Count}).",
                slotUserId,
                inbox.Count);
            if (IsOwnerEligibleForPrivatePlayback(_stateStore.Current, slotUserId))
                TrySchedulePendingDrain(slotUserId, inbox);
        }
    }

    private void TrySchedulePendingDrain(string userId, PendingBackgroundInbox inbox)
    {
        if (!inbox.TryStartDrain())
            return;

        CancellationTokenSource? drainCts = TryCreateLinkedRunCts(_runtimeStoppingToken, default);
        if (drainCts is null)
        {
            inbox.EndDrain();
            return;
        }

        try
        {
            Task drainTask = DrainPendingInboxAsync(userId, inbox, drainCts);
            _tasks.Track(drainTask, $"conversation.background-drain.{userId}", ownerTurnId: null);
        }
        catch
        {
            drainCts.Dispose();
            inbox.EndDrain();
            throw;
        }
    }

    private async Task DrainPendingInboxAsync(string userId, PendingBackgroundInbox inbox, CancellationTokenSource drainCts)
    {
        CancellationToken cancellationToken = drainCts.Token;
        bool stopDrain = false;
        try
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                if (_stateStore.Current.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                {
                    stopDrain = true;
                    break;
                }

                if (!inbox.TryDequeue(out ConversationBackgroundMessage? message) || message is null)
                    break;

                AssistantSnapshot snapshot = _stateStore.Current;
                if (snapshot.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                {
                    inbox.RequeueFront(message);
                    stopDrain = true;
                    break;
                }

                bool requireOwnerFocus = RequiresOwnerFocus(message);
                if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(snapshot, userId))
                {
                    inbox.RequeueFront(message);
                    // Do not set stopDrain: finally performs a Dekker re-check after EndDrain() so concurrent focus restoration is never lost.
                    break;
                }

                BackgroundDeliveryOutcome outcome = await PlayAsync(userId, message.Text, requireOwnerFocus, cancellationToken).ConfigureAwait(false);
                if (outcome == BackgroundDeliveryOutcome.HeldForRetry)
                {
                    inbox.RequeueFront(message);
                    AssistantSnapshot latest = _stateStore.Current;
                    if (latest.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                    {
                        stopDrain = true;
                        break;
                    }

                    if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(latest, userId))
                        break;

                    // If state already returned to Idle (and advanced past snapshot), retry immediately to avoid lost wakeup;
                    // otherwise wait cleanly on StateStore for the next transition (zero spin).
                    if (latest.ConversationState != AssistantState.Idle || ReferenceEquals(snapshot, latest))
                        await _stateStore.WaitForChangeAsync(latest, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                if (outcome == BackgroundDeliveryOutcome.Cancelled)
                {
                    stopDrain = true;
                    break;
                }
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            stopDrain = true;
        }
        catch (Exception ex)
        {
            stopDrain = true;
            _logger.LogError(ex, "Draining held background messages for user '{UserId}' failed.", userId);
        }
        finally
        {
            inbox.EndDrain();
            bool shouldReschedule = !stopDrain
                && !cancellationToken.IsCancellationRequested
                && _admitter.CanAcceptSignals
                && inbox.HasPending
                && (!_voiceprintMode || IsOwnerEligibleForPrivatePlayback(_stateStore.Current, userId));
            drainCts.Dispose();
            if (shouldReschedule)
                TrySchedulePendingDrain(userId, inbox);
        }
    }

    private bool RequiresOwnerFocus(ConversationBackgroundMessage message)
        => _voiceprintMode && _options.Users.DeferPrivateBackgroundMessages && message.Sensitivity == BackgroundMessageSensitivity.Private;

    private bool IsOwnerEligibleForPrivatePlayback(AssistantSnapshot snapshot, string userId)
    {
        if (snapshot.Phase is LifecyclePhase.Stopping or LifecyclePhase.Stopped or LifecyclePhase.Disposed)
            return false;
        if (_voiceprintMode && snapshot.PublicWakeMode == AssistantWakeMode.WaitingForWakeWord)
            return false;
        if (!string.Equals(snapshot.SessionFocusUserId, userId, StringComparison.Ordinal))
            return false;
        if (snapshot.ActiveTurn.Authorization == TurnAuthorizationStatus.PendingSpeaker)
            return false;

        return snapshot.ActiveTurn.ActiveUserId is null || string.Equals(snapshot.ActiveTurn.ActiveUserId, userId, StringComparison.Ordinal);
    }

    private bool IsStoppingOrFaulted(CancellationToken token)
        => token.IsCancellationRequested || _runtimeStoppingToken.IsCancellationRequested || _admitter.HasTerminalFault;

    private sealed class SlotBackgroundDelivery(BackgroundDeliveryController owner, string slotUserId) : IBackgroundMessageDelivery
    {
        public Task DeliverAsync(ConversationBackgroundMessage message, CancellationToken cancellationToken)
            => owner.HandleBackgroundMessageAsync(slotUserId, message, cancellationToken);
    }
}
