using Microsoft.Extensions.Logging;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.Playback.Buffering;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Audio.Common.Resampling.Service;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.TTSService.Models;

namespace VoiceBox.Assistant.Modules.Playback.Controllers;

/// <summary>
/// Owns active speech playback execution, owner-scoped stop/duck/restore, and the direct device
/// PCM boundary, delegating bounded request queueing to <see cref="BoundedPlaybackQueue"/>.
/// Has zero reverse dependencies on Runtime or BargeIn.
/// </summary>
internal sealed class SpeechPlaybackCoordinator : IDisposable
{
    private const int QueueCapacity = 32;

    private readonly object _gate = new();
    private readonly BoundedPlaybackQueue _queue = new(QueueCapacity);
    private readonly IStreamingTtsService _tts;
    private readonly TtsSynthesisOptions? _ttsOptions;
    private readonly IAssistantAudioOutput _audioOutput;
    private readonly PlaybackStartupGuard _startupGuard;
    private readonly ILogger _logger;
    private readonly VoiceAssistantOptions _options;
    private readonly AudioResampleService _resampler;
    private float[] _resampleScratch = new float[4096];
    private readonly Action<long>? _onPlaybackStarted;
    private readonly Action<long, string>? _onSpeechScheduled;
    private readonly Action<string?>? _onTtsVoiceChanged;
    private readonly TimeProvider _timeProvider;
    private string? _lastEffectiveTtsVoice;
    private bool _hasObservedTtsVoice;
    private CancellationTokenSource? _runCancellation;
    private Task? _worker;
    private SpeechPlaybackRequest? _active;
    private TaskCompletionSource? _activeStopCompletion;
    private long _lastStoppedOwnerTurnId;
    private int _activeUnownedPlayback;
    private bool _started;
    private bool _stopping;
    private bool _disposed;

    public SpeechPlaybackCoordinator(
        IStreamingTtsService tts,
        IAssistantAudioOutput audioOutput,
        PlaybackStartupGuard startupGuard,
        ILogger logger,
        VoiceAssistantOptions options,
        int targetSampleRate,
        int targetChannels,
        Action<long>? onPlaybackStarted = null,
        Action<long, string>? onSpeechScheduled = null,
        TimeProvider? timeProvider = null,
        Action<string?>? onTtsVoiceChanged = null)
    {
        _tts = tts ?? throw new ArgumentNullException(nameof(tts));
        _audioOutput = audioOutput ?? throw new ArgumentNullException(nameof(audioOutput));
        _startupGuard = startupGuard ?? throw new ArgumentNullException(nameof(startupGuard));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        if (targetSampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetSampleRate), "Target sample rate must be > 0.");
        if (targetChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(targetChannels), "Target channels must be > 0.");

        _ttsOptions = options.TtsVoice is null && options.TtsSpeed is null
            ? null
            : new TtsSynthesisOptions
            {
                Voice = options.TtsVoice,
                Speed = options.TtsSpeed,
            };
        _resampler = new AudioResampleService(new AudioResampleOptions
        {
            TargetSampleRate = targetSampleRate,
            TargetChannels = targetChannels,
        });
        _onPlaybackStarted = onPlaybackStarted;
        _onSpeechScheduled = onSpeechScheduled;
        _onTtsVoiceChanged = onTtsVoiceChanged;
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public bool IsPlaybackActive => _audioOutput.IsPlaying || _audioOutput.QueueSize > 0;

    /// <summary>True while an unowned host speech request (<c>OwnerTurnId == null</c>) is active.</summary>
    public bool IsUnownedPlaybackActive => Volatile.Read(ref _activeUnownedPlayback) != 0;

    /// <summary>The turn owning the active request, or null when none (or the active request is host speech).</summary>
    public long? ActiveOwnerTurnId
    {
        get { lock (_gate) return _active?.OwnerTurnId; }
    }

    public Task Start(CancellationToken runCancellation)
    {
        runCancellation.ThrowIfCancellationRequested();
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_started)
                throw new InvalidOperationException("Speech playback coordinator has already started.");

            _started = true;
            _stopping = false;
            _queue.Open();
            _runCancellation = CancellationTokenSource.CreateLinkedTokenSource(runCancellation);
            _worker = RunAsync(_runCancellation.Token);
            return _worker;
        }
    }

    public async Task<string> PlayAsync(
        long turnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken cancellationToken,
        TtsSynthesisOptions? ttsOptions = null)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        ArgumentNullException.ThrowIfNull(text);

        SpeechPlaybackHandle submission = await EnqueueAsync(
            turnId,
            text,
            cancellationToken,
            SpeechQueuePosition.Tail,
            ttsOptions).ConfigureAwait(false);
        Task<string> completion = (Task<string>)submission.Completion;
        try
        {
            return await completion.ConfigureAwait(false);
        }
        catch (OperationCanceledException exception) when (completion.IsCanceled)
        {
            throw new ResponsePlaybackCanceledException(exception);
        }
    }

    public async ValueTask<SpeechPlaybackHandle> EnqueueSpeechAsync(string text, SpeechQueuePosition queuePosition, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(text);
        cancellationToken.ThrowIfCancellationRequested();
        return await EnqueueAsync(ownerTurnId: null, ToTextStream(text, cancellationToken), cancellationToken, queuePosition).ConfigureAwait(false);
    }

    public async ValueTask<SpeechPlaybackHandle> EnqueueAsync(
        long? ownerTurnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken cancellationToken,
        SpeechQueuePosition queuePosition = SpeechQueuePosition.Tail,
        TtsSynthesisOptions? ttsOptions = null)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (queuePosition is not SpeechQueuePosition.Head and not SpeechQueuePosition.Tail)
            throw new ArgumentOutOfRangeException(nameof(queuePosition), queuePosition, null);

        CancellationToken runToken;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_started || _stopping || _runCancellation is null)
                throw new InvalidOperationException("Speech playback coordinator is not running.");
            runToken = _runCancellation.Token;
        }

        SpeechPlaybackRequest request = await _queue
            .EnqueueAsync(ownerTurnId, text, cancellationToken, runToken, queuePosition, ttsOptions)
            .ConfigureAwait(false);
        return new SpeechPlaybackHandle(request.RequestId, request.CompletionSource.Task);
    }

    public void StopCurrentSpeech()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed), this);
        if (TryStopActivePlayback(expectedOwnerTurnId: null) == PlaybackStopOutcome.Stopped)
            _startupGuard.Clear();
    }

    public bool StopOwnedPlayback(long expectedOwnerTurnId)
    {
        if (expectedOwnerTurnId <= 0)
            return false;

        PlaybackStopOutcome outcome;
        try
        {
            outcome = TryStopActivePlayback(expectedOwnerTurnId);
        }
        catch (Exception exception)
        {
            _logger.LogWarning(exception, "停止回合 {TurnId} 的播放失败。", expectedOwnerTurnId);
            return false;
        }

        if (outcome == PlaybackStopOutcome.Stopped)
            _startupGuard.Clear();

        return outcome is PlaybackStopOutcome.Stopped or PlaybackStopOutcome.AlreadyStopped;
    }

    public bool TryDuckPlayback(long ownerTurnId, float gain, float originalGain)
    {
        lock (_gate)
        {
            if (ownerTurnId <= 0 || _stopping || _active is not { StopIssued: false } active ||
                active.OwnerTurnId != ownerTurnId || active.Cancellation.IsCancellationRequested)
                return false;
            if (active.RestoreGain.HasValue)
                return true;
            if (!float.IsFinite(gain) || !float.IsFinite(originalGain) || gain < 0 || originalGain > 1 || gain >= originalGain)
                return false;

            _audioOutput.SetGain(gain);
            active.RestoreGain = originalGain;
            return true;
        }
    }

    public bool TryRestorePlayback(long ownerTurnId)
    {
        lock (_gate)
        {
            if (ownerTurnId <= 0 || _active is not { StopIssued: false } active ||
                active.OwnerTurnId != ownerTurnId || active.Cancellation.IsCancellationRequested ||
                active.RestoreGain is not { } gain)
                return false;

            _audioOutput.SetGain(gain);
            active.RestoreGain = null;
            return true;
        }
    }

    /// <summary>
    /// Owner-scoped stop: checks owner and reserves stop under the same gate so a newer turn
    /// or host speech (ownerTurnId == null) is never killed by a stale turn stop.
    /// </summary>
    public PlaybackStopOutcome TryStopActivePlayback(long? expectedOwnerTurnId)
    {
        SpeechPlaybackRequest active;
        TaskCompletionSource completion;
        lock (_gate)
        {
            active = _active!;
            if (active is null || (expectedOwnerTurnId is { } owner && active.OwnerTurnId != owner))
            {
                return expectedOwnerTurnId is { } stoppedOwner && stoppedOwner == _lastStoppedOwnerTurnId
                    ? PlaybackStopOutcome.AlreadyStopped
                    : PlaybackStopOutcome.NotOwned;
            }

            if (active.StopIssued)
                return PlaybackStopOutcome.AlreadyStopped;

            active.StopIssued = true;
            active.CloseWrites();
            completion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _activeStopCompletion = completion;
        }

        Exception? clearFailure = null;
        try
        {
            _audioOutput.ClearQueue();
            active.MarkStopClearCompleted();
        }
        catch (Exception exception)
        {
            clearFailure = exception;
        }

        Exception? cancellationFailure = null;
        try { active.Cancellation.Cancel(); }
        catch (ObjectDisposedException) { }
        catch (Exception exception) { cancellationFailure = exception; }

        if (clearFailure is not null)
        {
            Exception failure = cancellationFailure is null ? clearFailure : new AggregateException(cancellationFailure, clearFailure);
            completion.TrySetException(failure);
            ExceptionDispatchInfo.Throw(failure);
        }

        completion.TrySetResult();
        if (cancellationFailure is not null)
            ExceptionDispatchInfo.Throw(cancellationFailure);
        return PlaybackStopOutcome.Stopped;
    }

    public void CancelActivePlayback()
    {
        SpeechPlaybackRequest? active;
        lock (_gate)
        {
            active = _active;
            active?.CloseWrites();
        }

        if (active is not null)
        {
            try { active.Cancellation.Cancel(); }
            catch (ObjectDisposedException) { }
        }
    }

    public async Task StopAsync()
    {
        Task? worker;
        CancellationTokenSource? runToCancel = null;
        lock (_gate)
        {
            if (!_started || _stopping)
            {
                worker = _worker;
            }
            else
            {
                _stopping = true;
                _queue.Close();
                runToCancel = _runCancellation;
                worker = _worker;
            }
        }

        Exception? cancellationFailure = null;
        try { runToCancel?.Cancel(); }
        catch (ObjectDisposedException) { }
        catch (Exception exception) { cancellationFailure = exception; }
        try { CancelActivePlayback(); }
        catch (Exception exception)
        {
            cancellationFailure = cancellationFailure is null ? exception : new AggregateException(cancellationFailure, exception);
        }

        try
        {
            if (worker is not null)
            {
                try { await worker.ConfigureAwait(false); }
                catch (OperationCanceledException) { }
            }
        }
        catch (Exception exception) when (cancellationFailure is not null)
        {
            throw new AggregateException(cancellationFailure, exception);
        }
        finally
        {
            _queue.CancelPendingRequests();
            lock (_gate)
            {
                _started = false;
                _active = null;
                Volatile.Write(ref _activeUnownedPlayback, 0);
                _worker = null;
                _runCancellation?.Dispose();
                _runCancellation = null;
            }
        }

        if (cancellationFailure is not null)
            ExceptionDispatchInfo.Throw(cancellationFailure);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, true) != false)
            return;

        try { StopAsync().GetAwaiter().GetResult(); }
        catch { }
        _resampler.Dispose();
        _queue.Dispose();
    }

    private async Task<string> ExecuteAsync(SpeechPlaybackRequest request, CancellationToken cancellationToken)
    {
        TtsSynthesisOptions? effectiveTtsOptions = request.TtsOptions ?? _ttsOptions;
        string? effectiveVoice = effectiveTtsOptions?.Voice;
        if (_hasObservedTtsVoice && !string.Equals(_lastEffectiveTtsVoice, effectiveVoice, StringComparison.Ordinal))
            _onTtsVoiceChanged?.Invoke(effectiveVoice);
        _lastEffectiveTtsVoice = effectiveVoice;
        _hasObservedTtsVoice = true;

        _resampler.Reset();
        var pump = new TtsPlaybackPump(
            _tts,
            effectiveTtsOptions,
            _audioOutput,
            _logger,
            _options.MinSentenceChars,
            checked((int)Math.Round(_options.PlaybackTailBuffer.TotalMilliseconds)),
            checked((int)Math.Round(_options.PlaybackPreRoll.TotalMilliseconds)),
            _resampler,
            request.OwnerTurnId,
            _onPlaybackStarted,
            _onSpeechScheduled,
            _resampleScratch,
            request,
            _timeProvider,
            _startupGuard,
            checked((int)Math.Round(_options.BargeIn.StartupGuard.TotalMilliseconds)));
        try
        {
            return await pump.RunAsync(request.Text, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _resampleScratch = pump.ScratchBuffer;
        }
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> ToTextStream(string text, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!string.IsNullOrEmpty(text))
            yield return new SpeakableTextDelta(text);
        await Task.CompletedTask.ConfigureAwait(false);
    }

    private async Task RunAsync(CancellationToken cancellationToken)
    {
        try
        {
            while (true)
            {
                SpeechPlaybackRequest? request = await _queue.DequeueAsync(cancellationToken).ConfigureAwait(false);
                if (request is null)
                    continue;

                lock (_gate)
                {
                    _active = request;
                    if (request.OwnerTurnId is null)
                        Volatile.Write(ref _activeUnownedPlayback, 1);
                }

                string? result = null;
                Exception? failure = null;
                bool cancelled = false;
                try
                {
                    if (request.Cancellation.IsCancellationRequested || request.IsWriteClosed)
                    {
                        cancelled = true;
                    }
                    else
                    {
                        result = await ExecuteAsync(request, request.Cancellation.Token).ConfigureAwait(false);
                        if (request.Cancellation.IsCancellationRequested || request.IsWriteClosed)
                            cancelled = true;
                    }
                }
                catch (OperationCanceledException) when (request.Cancellation.IsCancellationRequested || request.IsWriteClosed)
                {
                    cancelled = true;
                }
                catch (Exception exception)
                {
                    failure = exception;
                }
                finally
                {
                    try
                    {
                        try
                        {
                            float? restoreGain = null;
                            try
                            {
                                restoreGain = await ClearActiveAsync(request, cancelled, failure).ConfigureAwait(false);
                            }
                            finally
                            {
                                if (restoreGain is { } gain)
                                {
                                    try { _audioOutput.SetGain(gain); }
                                    catch (Exception gainEx)
                                    {
                                        _logger.LogWarning(gainEx, "播放结束后恢复播放增益失败 (requestId={RequestId}, gain={Gain})。", request.RequestId, gain);
                                    }
                                }
                            }
                        }
                        finally
                        {
                            _queue.ReleaseTurn(request.OwnerTurnId);
                            request.Dispose();
                        }
                    }
                    catch (Exception exception)
                    {
                        if (failure is null)
                            request.TrySetException(exception);
                        else
                            request.TrySetException(failure);
                        throw;
                    }
                }

                if (cancelled)
                    request.TrySetCanceled();
                else if (failure is not null)
                    request.TrySetException(failure);
                else
                    request.TrySetResult(result ?? string.Empty);
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
        finally
        {
            CancellationTokenSource? run;
            lock (_gate)
            {
                _stopping = true;
                _queue.Close();
                run = _runCancellation;
            }

            try { run?.Cancel(); } catch { }
            _queue.CancelPendingRequests();
        }
    }

    private async Task<float?> ClearActiveAsync(SpeechPlaybackRequest request, bool cancelled, Exception? failure)
    {
        bool clearDevice;
        Task barrier;
        float? restoreGain;
        lock (_gate)
        {
            if (ReferenceEquals(_active, request))
            {
                _active = null;
                if (request.OwnerTurnId is null)
                    Volatile.Write(ref _activeUnownedPlayback, 0);
            }
            restoreGain = request.RestoreGain;
            request.RestoreGain = null;
            request.CloseWrites();
            barrier = _activeStopCompletion?.Task ?? Task.CompletedTask;
            _activeStopCompletion = null;
            bool aborted = cancelled || failure is not null;
            bool clearAfterOverlappingWrite = request.StopIssued && request.WriteOverlappedClose;
            clearDevice = (aborted && !request.StopIssued) || clearAfterOverlappingWrite;
            if (aborted && !request.StopIssued)
                request.StopIssued = true;
            if (request.StopIssued && request.OwnerTurnId is > 0)
                _lastStoppedOwnerTurnId = request.OwnerTurnId.Value;
        }

        Exception? cleanupFailure = null;
        try
        {
            await barrier.ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            cleanupFailure = exception;
        }

        if (clearDevice)
        {
            try
            {
                _audioOutput.ClearQueue();
            }
            catch (Exception exception)
            {
                cleanupFailure = cleanupFailure is null ? exception : new AggregateException(cleanupFailure, exception);
            }
        }

        if (cleanupFailure is not null)
        {
            _logger.LogWarning(
                cleanupFailure,
                "播放请求结束后的设备队列清理失败 (requestId={RequestId}, ownerTurnId={OwnerTurnId}, cancelled={Cancelled}, hasFailure={HasFailure})。",
                request.RequestId,
                request.OwnerTurnId,
                cancelled,
                failure is not null);
        }

        return restoreGain;
    }
}
