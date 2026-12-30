using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Response.Adapters;
using VoiceBox.Assistant.Modules.Response.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Core.Services.TTSService.Models;

namespace VoiceBox.Assistant.Modules.Response.Controllers;

/// <summary>
/// Owns one semantic response operation and coordinates the conversation stream with playback.
/// Uses <see cref="TurnSlots"/> dual-slot ownership directly and emits unified <see cref="ControlMessage"/>
/// notifications to <see cref="ControlMailbox"/>.
/// </summary>
internal sealed class ResponseCoordinator : IDisposable
{
    private readonly VoiceAssistantOptions _options;
    private readonly bool _bargeInInstalled;
    private readonly UserSlotManager _userSlots;
    private readonly SpeechPlaybackCoordinator _playbackSessions;
    private readonly ControlMailbox _mailbox;
    private readonly ITurnStateView _turnState;
    private readonly TurnSlots _slots;
    private readonly InputGate _inputGate;
    private readonly AssistantLifecycle _lifecycle;
    private readonly AssistantEventPublisher _textStream;
    private readonly PlaybackStartupGuard _playbackStartupGuard;
    private readonly ILogger _logger;
    private readonly BargeInDataPlaneController _bargeInDecisionReset;
    private readonly PlaybackTextEchoGuard _playbackTextEchoGuard;
    private readonly object _operationLock = new();
    private ResponseOperation? _currentOperation;
    private int _disposed;

    public ResponseCoordinator(
        VoiceAssistantOptions options,
        bool bargeInInstalled,
        UserSlotManager userSlots,
        SpeechPlaybackCoordinator playbackSessions,
        ControlMailbox mailbox,
        ITurnStateView turnState,
        TurnSlots slots,
        InputGate inputGate,
        AssistantLifecycle lifecycle,
        AssistantEventPublisher textStream,
        PlaybackStartupGuard playbackStartupGuard,
        ILogger logger,
        BargeInDataPlaneController bargeInDecisionReset,
        PlaybackTextEchoGuard playbackTextEchoGuard)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _bargeInInstalled = bargeInInstalled;
        _userSlots = userSlots ?? throw new ArgumentNullException(nameof(userSlots));
        _playbackSessions = playbackSessions ?? throw new ArgumentNullException(nameof(playbackSessions));
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _slots = slots ?? throw new ArgumentNullException(nameof(slots));
        _inputGate = inputGate ?? throw new ArgumentNullException(nameof(inputGate));
        _lifecycle = lifecycle ?? throw new ArgumentNullException(nameof(lifecycle));
        _textStream = textStream ?? throw new ArgumentNullException(nameof(textStream));
        _playbackStartupGuard = playbackStartupGuard ?? throw new ArgumentNullException(nameof(playbackStartupGuard));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _bargeInDecisionReset = bargeInDecisionReset ?? throw new ArgumentNullException(nameof(bargeInDecisionReset));
        _playbackTextEchoGuard = playbackTextEchoGuard ?? throw new ArgumentNullException(nameof(playbackTextEchoGuard));
    }

    public async Task<ResponseTurnResult> RunRecognizedTextTurnAsync(
        long turnId,
        string userId,
        string userText,
        CancellationToken cancellationToken,
        long operationId,
        bool canEndContinuousConversation = false,
        CancellationToken runtimeCancellationToken = default,
        ReadOnlyMemory<float> audio = default,
        ConversationTurnTriggerKind triggerKind = ConversationTurnTriggerKind.Normal)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        ResponseOperation operation = BeginOperation(turnId, operationId, cancellationToken, runtimeCancellationToken);
        try
        {
            if (string.IsNullOrEmpty(userText) || !AsrTextNormalizer.HasMeaningfulCharacters(userText))
            {
                if (_logger.IsEnabled(LogLevel.Debug))
                    _logger.LogDebug("ASR returned unusable text; skipping response generation.");
                return new ResponseTurnResult(false);
            }

            if (canEndContinuousConversation && AsrTextNormalizer.ContainsAnyPhrase(userText, _options.Wakeup.EndConversationKeywords))
            {
                _bargeInDecisionReset.ResetDecisionState();
                _logger.LogInformation("Detected continuous-conversation termination phrase; returning to wake-word mode.");
                return new ResponseTurnResult(true);
            }

            CancellationToken ct = operation.Cancellation.Token;
            if (!IsCurrentOperation(operation))
                throw new OperationCanceledException(ct);

            AssistantUserIdentity speakerInfo = _userSlots.ResolveSpeakerInfo(userId);
            ConversationUser conversationUser = _userSlots.ResolveConversationUser(userId);
            TtsSynthesisOptions? ttsOptions = _userSlots.ResolveTtsOptions(userId);
            using UserSlotLease slotLease = await _userSlots.AcquireAdapterLeaseAsync(userId, ct).ConfigureAwait(false);
            var metadata = new ConversationTurnMetadata(triggerKind, TimestampUtc: DateTimeOffset.UtcNow);

            await PlayAndPublishCompletionAsync(
                operation,
                ReadRecognizedSpeakableTextAsync(operation, slotLease.Adapter, conversationUser, speakerInfo, userText, audio, metadata, ct),
                ttsOptions,
                ct).ConfigureAwait(false);
            return new ResponseTurnResult(false);
        }
        catch (OperationCanceledException exception) when (IsOperationCancelled(operation, exception))
        {
            await TryPublishTerminalOutcomeAsync(operation, isFailure: false, failure: null).ConfigureAwait(false);
            throw;
        }
        catch (Exception exception)
        {
            await TryPublishTerminalOutcomeAsync(operation, isFailure: true, failure: exception.GetType().Name).ConfigureAwait(false);
            throw;
        }
        finally
        {
            EndOperation(operation);
        }
    }

    internal async Task RunBackgroundTextTurnAsync(long turnId, long operationId, string userId, string text, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ResponseOperation operation = BeginOperation(turnId, operationId, cancellationToken, _lifecycle.Token);
        CancellationToken ct = operation.Cancellation.Token;
        try
        {
            if (!IsCurrentOperation(operation))
                throw new OperationCanceledException(ct);

            AssistantUserIdentity speakerInfo = _userSlots.ResolveSpeakerInfo(userId);
            TtsSynthesisOptions? ttsOptions = _userSlots.ResolveTtsOptions(userId);
            await PlayAndPublishCompletionAsync(
                operation,
                ReadBackgroundSpeakableTextAsync(operation, speakerInfo, text, ct),
                ttsOptions,
                ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException exception) when (IsOperationCancelled(operation, exception))
        {
            bool interrupted = (ct.IsCancellationRequested || exception is ResponsePlaybackCanceledException) &&
                !cancellationToken.IsCancellationRequested &&
                !_lifecycle.Token.IsCancellationRequested;
            await TryPublishTerminalOutcomeAsync(operation, isFailure: false, failure: null).ConfigureAwait(false);
            if (interrupted)
                _logger.LogDebug("Background response interrupted: turnId={TurnId}.", turnId);
            else
                throw;
        }
        catch (Exception exception)
        {
            await TryPublishTerminalOutcomeAsync(operation, isFailure: true, failure: exception.GetType().Name).ConfigureAwait(false);
            throw;
        }
        finally
        {
            EndOperation(operation);
        }
    }

    public bool Cancel(long turnId, long operationId = 0)
    {
        ResponseOperation? operation;
        lock (_operationLock)
        {
            operation = _currentOperation;
            if (operation is null || operation.TurnId != turnId || (operationId > 0 && operation.OperationId != operationId))
                return false;
        }

        try { operation.Cancellation.Cancel(); }
        catch (ObjectDisposedException) { return false; }
        return true;
    }

    public void CancelActiveResponse()
    {
        ResponseOperation? operation;
        lock (_operationLock)
            operation = _currentOperation;

        if (operation is not null)
            Cancel(operation.TurnId, operation.OperationId);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        ResponseOperation? operation;
        lock (_operationLock)
        {
            operation = _currentOperation;
            Volatile.Write(ref _currentOperation, null);
        }

        // Cancel only; EndOperation's finally releases/disposes the CTS once the active task exits.
        if (operation is not null)
        {
            try { operation.Cancellation.Cancel(); }
            catch (ObjectDisposedException) { }
        }
    }

    private async Task PlayAndPublishCompletionAsync(
        ResponseOperation operation,
        IAsyncEnumerable<SpeakableTextDelta> speakableText,
        TtsSynthesisOptions? ttsOptions,
        CancellationToken ct)
    {
        _playbackTextEchoGuard.BeginResponse(operation.TurnId);
        _playbackStartupGuard.Clear();
        OpenInputForBargeInIfEnabled(operation.TurnId);

        long roundStartTicks = Stopwatch.GetTimestamp();
        string spokenText = await _playbackSessions.PlayAsync(operation.TurnId, speakableText, ct, ttsOptions).ConfigureAwait(false);

        if (!ct.IsCancellationRequested && IsCurrentOperation(operation))
        {
            _bargeInDecisionReset.ResetDecisionState();
            _ = await _mailbox.EnqueueAsync(
                ControlMessage.PlaybackCompleted(operation.TurnId, operation.OperationId, spokenText, Stopwatch.GetElapsedTime(roundStartTicks)),
                ct).ConfigureAwait(false);
        }
    }

    private async IAsyncEnumerable<SpeakableTextDelta> ReadRecognizedSpeakableTextAsync(
        ResponseOperation operation,
        ConversationResponseAdapter adapter,
        ConversationUser conversationUser,
        AssistantUserIdentity speakerInfo,
        string userText,
        ReadOnlyMemory<float> audio,
        ConversationTurnMetadata metadata,
        [EnumeratorCancellation] CancellationToken streamCancellation = default)
    {
        bool transitionedToSpeaking = false;
        bool responseGenerated = false;

        await foreach (ConversationTurnEvent update in adapter
            .StreamAsync(userText, audio, streamCancellation, conversationUser, metadata)
            .WithCancellation(streamCancellation)
            .ConfigureAwait(false))
        {
            switch (update)
            {
                case ConversationTurnThinking thinkingDelta when !string.IsNullOrEmpty(thinkingDelta.Text):
                    if (!IsCurrentOperation(operation))
                        throw new OperationCanceledException(streamCancellation);
                    _textStream.PublishResponseTextDelta(new ResponseTextDeltaEventArgs
                    {
                        Text = thinkingDelta.Text,
                        IsThinking = true,
                        User = speakerInfo,
                    });
                    break;
                case ConversationTurnText textDelta when !string.IsNullOrEmpty(textDelta.Text):
                    if (!transitionedToSpeaking)
                    {
                        transitionedToSpeaking = true;
                        if (!await TryTransitionToSpeakingAsync(operation, streamCancellation).ConfigureAwait(false))
                            throw new OperationCanceledException(streamCancellation);
                    }

                    _textStream.PublishResponseTextDelta(new ResponseTextDeltaEventArgs
                    {
                        Text = textDelta.Text,
                        IsThinking = false,
                        User = speakerInfo,
                    });
                    yield return new SpeakableTextDelta(
                        textDelta.Text,
                        textDelta.EndsTextSegment,
                        textDelta.EndsTextSegment ? new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously) : null);
                    break;
                case ConversationTurnCompleted completion:
                    if (!responseGenerated)
                    {
                        responseGenerated = true;
                        if (IsCurrentOperation(operation))
                        {
                            _ = await _mailbox.EnqueueAsync(
                                ControlMessage.ResponseGenerated(operation.TurnId, operation.OperationId, completion.Text),
                                streamCancellation).ConfigureAwait(false);
                        }
                    }

                    adapter.ReleaseForegroundBoundary(completion.RequestId);
                    break;
            }
        }
    }

    private async IAsyncEnumerable<SpeakableTextDelta> ReadBackgroundSpeakableTextAsync(
        ResponseOperation operation,
        AssistantUserIdentity speakerInfo,
        string text,
        [EnumeratorCancellation] CancellationToken streamCancellation = default)
    {
        if (!await TryTransitionToSpeakingAsync(operation, streamCancellation).ConfigureAwait(false))
            throw new OperationCanceledException(streamCancellation);
        _textStream.PublishResponseTextDelta(new ResponseTextDeltaEventArgs
        {
            Text = text,
            IsThinking = false,
            User = speakerInfo,
        });
        yield return new SpeakableTextDelta(text);
    }

    private ResponseOperation BeginOperation(
        long turnId,
        long requestedOperationId,
        CancellationToken cancellationToken,
        CancellationToken runtimeCancellationToken)
    {
        CancellationTokenSource operationCancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, runtimeCancellationToken);
        var operation = new ResponseOperation(turnId, requestedOperationId, operationCancellation);
        lock (_operationLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_slots.TryAttachResponseCts(turnId, operationCancellation, _turnState))
            {
                operationCancellation.Dispose();
                throw new ResponseOperationAdmissionRejectedException();
            }

            Volatile.Write(ref _currentOperation, operation);
        }

        return operation;
    }

    private void EndOperation(ResponseOperation operation)
    {
        lock (_operationLock)
        {
            if (ReferenceEquals(_currentOperation, operation))
                Volatile.Write(ref _currentOperation, null);
        }

        _slots.ReleaseResponseCts(operation.TurnId, operation.Cancellation);
    }

    private bool IsCurrentOperation(ResponseOperation operation)
        => ReferenceEquals(Volatile.Read(ref _currentOperation), operation) && _turnState.IsCurrentTurn(operation.TurnId);

    private bool IsOperationCancelled(ResponseOperation operation, OperationCanceledException exception)
        => operation.Token.IsCancellationRequested || exception is ResponsePlaybackCanceledException || !IsCurrentOperation(operation);

    private async ValueTask<bool> TryTransitionToSpeakingAsync(ResponseOperation operation, CancellationToken cancellationToken)
    {
        if (!IsCurrentOperation(operation))
            return false;

        ControlVerdict verdict = await _mailbox.EnqueueAsync(
            ControlMessage.ResponseSpeakableStarted(operation.TurnId, operation.OperationId),
            cancellationToken).ConfigureAwait(false);
        if (!verdict.Accepted)
        {
            Cancel(operation.TurnId, operation.OperationId);
            return false;
        }

        // EO-08 (R7): AssistantEventPublisher is a single-reader FIFO channel and HandleResponseSpeakableStarted
        // has already enqueued StateChanged(Thinking -> Speaking) before EnqueueAsync returned, so the subsequent
        // AssistantText is strictly ordered after StateChanged without blocking the response thread on subscribers.
        return true;
    }

    private void OpenInputForBargeInIfEnabled(long turnId)
    {
        if (!_bargeInInstalled)
            return;

        if (_turnState.IsCurrentTurn(turnId) && _lifecycle.CanOpenInput)
            _inputGate.Open();
    }

    private async ValueTask TryPublishTerminalOutcomeAsync(ResponseOperation operation, bool isFailure, string? failure)
    {
        if (!IsCurrentOperation(operation))
            return;

        try
        {
            AssistantFailure assistantFailure = isFailure
                ? new AssistantFailure("VBX-RESP-001", "response", "ResponseCoordinator", failure ?? "response-failed")
                : default;
            _ = await _mailbox.EnqueueAsync(
                ControlMessage.ResponseTerminated(operation.TurnId, operation.OperationId, isFailure, assistantFailure),
                CancellationToken.None).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
        catch (InvalidOperationException)
        {
        }
    }

    private sealed class ResponseOperation(long turnId, long operationId, CancellationTokenSource cancellation)
    {
        public long TurnId { get; } = turnId;
        public long OperationId { get; } = operationId;
        public CancellationTokenSource Cancellation { get; } = cancellation;
        public CancellationToken Token { get; } = cancellation.Token;
    }

    internal sealed class ResponseOperationAdmissionRejectedException : Exception
    {
    }
}
