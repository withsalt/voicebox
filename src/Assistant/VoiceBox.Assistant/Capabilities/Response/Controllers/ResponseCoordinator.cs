using Microsoft.Extensions.Logging;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Capabilities.Response.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Response.Controllers;

/// <summary>
/// 纯语义响应与流式播报执行器：零 Runtime / 兄弟能力耦合、零控制面逻辑、零重复操作 CTS。
/// 唯一回合取消令牌由 Runtime 经 <see cref="IResponseSessionHost.TryAcquireOperationToken"/> 授予，
/// 并在每个文本增量与终态上报点校验 <c>IsActiveOperation</c> 与 <c>(TurnId, OperationId)</c> 栅栏（BUG-04）。
/// </summary>
internal sealed class ResponseCoordinator
{
    private readonly AssistantContext _context;
    private readonly IResponseUserResolver _userResolver;
    private readonly ISpeechPlaybackRunner _playbackRunner;
    private readonly IResponseSessionHost _host;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;

    public ResponseCoordinator(
        AssistantContext context,
        IResponseUserResolver userResolver,
        ISpeechPlaybackRunner playbackRunner,
        IResponseSessionHost host,
        ILogger? logger = null)
    {
        _context = context ?? throw new ArgumentNullException(nameof(context));
        _userResolver = userResolver ?? throw new ArgumentNullException(nameof(userResolver));
        _playbackRunner = playbackRunner ?? throw new ArgumentNullException(nameof(playbackRunner));
        _host = host ?? throw new ArgumentNullException(nameof(host));
        _timeProvider = context.Time;
        _logger = logger ?? context.Loggers.CreateLogger<ResponseCoordinator>();
    }

    public async Task RunRecognizedTextTurnAsync(
        long turnId,
        long operationId,
        string userId,
        string userText,
        ReadOnlyMemory<float> audio = default,
        ConversationTurnTriggerKind triggerKind = ConversationTurnTriggerKind.Normal)
    {
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        if (!_host.TryAcquireOperationToken(turnId, operationId, out IDisposable? turnLease, out CancellationToken turnToken))
            throw new ResponseOperationAdmissionRejectedException();

        var state = new ExecutionState();
        using (turnLease)
        {
            try
            {
                if (!IsActiveOperation(turnId, operationId, turnToken))
                    throw new OperationCanceledException(turnToken);

                using IResponseUserLease lease = await _userResolver.AcquireAsync(userId, turnToken).ConfigureAwait(false);
                if (!IsActiveOperation(turnId, operationId, turnToken))
                    throw new OperationCanceledException(turnToken);

                var metadata = new ConversationTurnMetadata(triggerKind, TimestampUtc: _timeProvider.GetUtcNow());
                await PlayAndPublishCompletionAsync(
                    turnId,
                    operationId,
                    ReadRecognizedSpeakableTextAsync(
                        turnId,
                        operationId,
                        lease.Adapter,
                        lease.ConversationUser,
                        lease.SpeakerInfo,
                        userText,
                        audio,
                        metadata,
                        state,
                        turnToken),
                    lease.TtsOptions,
                    state,
                    turnToken).ConfigureAwait(false);
            }
            catch (OperationCanceledException exception) when (IsOperationCancelled(turnId, operationId, turnToken, state, exception))
            {
                await TryPublishTerminalOutcomeAsync(turnId, operationId, isFailure: false).ConfigureAwait(false);
                throw;
            }
            catch (Exception)
            {
                await TryPublishTerminalOutcomeAsync(turnId, operationId, isFailure: true).ConfigureAwait(false);
                throw;
            }
        }
    }

    public async Task<BackgroundTurnOutcome> RunBackgroundTextTurnAsync(
        long turnId,
        long operationId,
        string userId,
        string text,
        CancellationToken controllerCancellationToken)
    {
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        controllerCancellationToken.ThrowIfCancellationRequested();
        if (_context.IsStopping)
            throw new OperationCanceledException(_context.StoppingToken);

        if (!_host.TryAcquireOperationToken(turnId, operationId, out IDisposable? turnLease, out CancellationToken turnToken))
            return BackgroundTurnOutcome.PreemptedBeforeSpeaking;

        var state = new ExecutionState();
        using (turnLease)
        using (CancellationTokenSource linked = CancellationTokenSource.CreateLinkedTokenSource(turnToken, controllerCancellationToken))
        {
            CancellationToken ct = linked.Token;
            try
            {
                if (!IsActiveOperation(turnId, operationId, ct))
                    throw new OperationCanceledException(ct);

                AssistantUserIdentity speakerInfo = _userResolver.ResolveSpeakerInfo(userId);
                TtsSynthesisOptions? ttsOptions = _userResolver.ResolveTtsOptions(userId);
                await PlayAndPublishCompletionAsync(
                    turnId,
                    operationId,
                    ReadBackgroundSpeakableTextAsync(turnId, operationId, speakerInfo, text, state, ct),
                    ttsOptions,
                    state,
                    ct).ConfigureAwait(false);
                return BackgroundTurnOutcome.Played;
            }
            catch (OperationCanceledException exception) when (IsOperationCancelled(turnId, operationId, ct, state, exception))
            {
                bool interrupted = !controllerCancellationToken.IsCancellationRequested && !_context.IsStopping;
                await TryPublishTerminalOutcomeAsync(turnId, operationId, isFailure: false).ConfigureAwait(false);
                if (!interrupted)
                    throw;

                bool audiblePlaybackStarted = state.PlaybackCompleted || exception is ResponsePlaybackCanceledException { AudiblePlaybackStarted: true };
                _logger.LogDebug(
                    "Background response interrupted (speakingStarted={SpeakingStarted}, audiblePlaybackStarted={AudiblePlaybackStarted}): turnId={TurnId}.",
                    state.SpeakingStarted,
                    audiblePlaybackStarted,
                    turnId);
                return audiblePlaybackStarted ? BackgroundTurnOutcome.InterruptedDuringPlayback : BackgroundTurnOutcome.PreemptedBeforeSpeaking;
            }
            catch (Exception)
            {
                await TryPublishTerminalOutcomeAsync(turnId, operationId, isFailure: true).ConfigureAwait(false);
                throw;
            }
        }
    }

    private async Task PlayAndPublishCompletionAsync(
        long turnId,
        long operationId,
        IAsyncEnumerable<SpeakableTextDelta> speakableText,
        TtsSynthesisOptions? ttsOptions,
        ExecutionState state,
        CancellationToken ct)
    {
        if (!IsActiveOperation(turnId, operationId, ct))
            throw new OperationCanceledException(ct);

        long roundStartTicks = _timeProvider.GetTimestamp();
        string spokenText = await _playbackRunner.PlayAsync(turnId, speakableText, ct, ttsOptions).ConfigureAwait(false);
        state.PlaybackCompleted = true;

        if (IsActiveOperation(turnId, operationId, ct))
        {
            if (state.SpeakingStarted)
            {
                await _host
                    .PublishPlaybackCompletedAsync(turnId, operationId, spokenText, _timeProvider.GetElapsedTime(roundStartTicks), ct)
                    .ConfigureAwait(false);
            }
        }
        else
        {
            throw new OperationCanceledException(ct);
        }
    }

    private async IAsyncEnumerable<SpeakableTextDelta> ReadRecognizedSpeakableTextAsync(
        long turnId,
        long operationId,
        ConversationResponseAdapter adapter,
        ConversationUser conversationUser,
        AssistantUserIdentity speakerInfo,
        string userText,
        ReadOnlyMemory<float> audio,
        ConversationTurnMetadata metadata,
        ExecutionState state,
        [EnumeratorCancellation] CancellationToken streamCancellation = default)
    {
        bool responseGenerated = false;

        await foreach (ConversationTurnEvent update in adapter
            .StreamAsync(userText, audio, streamCancellation, conversationUser, metadata)
            .WithCancellation(streamCancellation)
            .ConfigureAwait(false))
        {
            switch (update)
            {
                case ConversationTurnThinking thinkingDelta when !string.IsNullOrEmpty(thinkingDelta.Text):
                    if (!IsActiveOperation(turnId, operationId, streamCancellation))
                        throw new OperationCanceledException(streamCancellation);
                    if (!_host.TryPublishTextDelta(
                        turnId,
                        operationId,
                        new ResponseTextDeltaEventArgs
                        {
                            Text = thinkingDelta.Text,
                            IsThinking = true,
                            User = speakerInfo,
                        }))
                    {
                        state.AbortedByHost = true;
                        throw new OperationCanceledException(streamCancellation);
                    }
                    break;
                case ConversationTurnText textDelta when !string.IsNullOrEmpty(textDelta.Text):
                    // BUG-04 逐增量早停守卫：无论抢占还是显式取消，均立即中止并经宿主原子栅栏防泄漏。
                    if (!IsActiveOperation(turnId, operationId, streamCancellation))
                        throw new OperationCanceledException(streamCancellation);
                    if (!state.SpeakingStarted)
                    {
                        if (!await _host.TryTransitionToSpeakingAsync(turnId, operationId, streamCancellation).ConfigureAwait(false))
                        {
                            state.AbortedByHost = true;
                            throw new OperationCanceledException(streamCancellation);
                        }
                        if (!IsActiveOperation(turnId, operationId, streamCancellation))
                            throw new OperationCanceledException(streamCancellation);
                        state.SpeakingStarted = true;
                    }

                    if (!_host.TryPublishTextDelta(
                        turnId,
                        operationId,
                        new ResponseTextDeltaEventArgs
                        {
                            Text = textDelta.Text,
                            IsThinking = false,
                            User = speakerInfo,
                        }))
                    {
                        state.AbortedByHost = true;
                        throw new OperationCanceledException(streamCancellation);
                    }

                    yield return new SpeakableTextDelta(
                        textDelta.Text,
                        textDelta.EndsTextSegment,
                        textDelta.EndsTextSegment ? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously) : null);
                    break;
                case ConversationTurnCompleted completion:
                    if (!responseGenerated)
                    {
                        responseGenerated = true;
                        if (IsActiveOperation(turnId, operationId, streamCancellation))
                        {
                            await _host
                                .PublishResponseGeneratedAsync(turnId, operationId, completion.Text, streamCancellation)
                                .ConfigureAwait(false);
                        }
                    }

                    adapter.ReleaseForegroundBoundary(completion.RequestId);
                    break;
            }
        }
    }

    private async IAsyncEnumerable<SpeakableTextDelta> ReadBackgroundSpeakableTextAsync(
        long turnId,
        long operationId,
        AssistantUserIdentity speakerInfo,
        string text,
        ExecutionState state,
        [EnumeratorCancellation] CancellationToken streamCancellation = default)
    {
        if (!IsActiveOperation(turnId, operationId, streamCancellation)
            || !await _host.TryTransitionToSpeakingAsync(turnId, operationId, streamCancellation).ConfigureAwait(false))
        {
            state.AbortedByHost = true;
            throw new OperationCanceledException(streamCancellation);
        }

        if (!IsActiveOperation(turnId, operationId, streamCancellation))
            throw new OperationCanceledException(streamCancellation);

        state.SpeakingStarted = true;
        if (!_host.TryPublishTextDelta(
            turnId,
            operationId,
            new ResponseTextDeltaEventArgs
            {
                Text = text,
                IsThinking = false,
                User = speakerInfo,
            }))
        {
            state.AbortedByHost = true;
            throw new OperationCanceledException(streamCancellation);
        }

        yield return new SpeakableTextDelta(text);
    }

    private bool IsActiveOperation(long turnId, long operationId, CancellationToken ct)
        => !ct.IsCancellationRequested && _host.IsCurrentOperation(turnId, operationId);

    private bool IsOperationCancelled(long turnId, long operationId, CancellationToken ct, ExecutionState state, OperationCanceledException exception) =>
        ct.IsCancellationRequested
        || state.AbortedByHost
        || exception is ResponsePlaybackCanceledException
        || !_host.IsCurrentOperation(turnId, operationId);

    private async ValueTask TryPublishTerminalOutcomeAsync(long turnId, long operationId, bool isFailure)
    {
        try
        {
            await _host.PublishResponseTerminatedAsync(turnId, operationId, isFailure).ConfigureAwait(false);
        }
        catch (OperationCanceledException) { }
        catch (InvalidOperationException) { }
    }

    private sealed class ExecutionState
    {
        public bool SpeakingStarted { get; set; }

        public bool PlaybackCompleted { get; set; }

        public bool AbortedByHost { get; set; }
    }
}
