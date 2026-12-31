using Microsoft.Extensions.Logging;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Capabilities.Playback.Buffering;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Audio.Common.Resampling.Service;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Playback.Controllers;

/// <summary>
/// 播放引擎协调器：独占管理活跃播报执行、按回合归属停止与降音恢复（<see cref="IPlaybackDucker"/>）及直接设备 PCM 边界，
/// 对外零反向依赖 Runtime、BargeIn 或 AudioFrontend，所有外向事件经 <see cref="IPlaybackObserver"/> 单向发出。
/// </summary>
internal sealed class PlaybackCoordinator : IPlaybackDucker, ISpeechPlaybackRunner, ILifecycleParticipant, IDisposable
{
    private const int QueueCapacity = 32;

    private readonly Lock _gate = new();
    private readonly BoundedPlaybackQueue _queue = new(QueueCapacity);
    private readonly PlaybackConfig _config;
    private readonly IStreamingTtsService _tts;
    private readonly IAssistantAudioOutput _audioOutput;
    private readonly PlaybackStartupGuard _startupGuard;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;
    private readonly IPlaybackObserver? _observer;
    private readonly IAudioResampleService _resampler;
    private readonly bool _ownsResampler;
    private float[] _resampleScratch = new float[4096];
    private string? _lastEffectiveTtsVoice;
    private bool _hasObservedTtsVoice;
    private float _currentGain = 1.0f;
    private CancellationTokenSource? _runCancellation;
    private Task? _worker;
    private Task? _activeStopTask;
    private SpeechPlaybackRequest? _active;
    private TaskCompletionSource? _activeStopCompletion;
    private long _lastStoppedOwnerTurnId;
    private int _activeUnownedPlayback;
    private bool _started;
    private bool _stopping;
    private int _disposed;

    public PlaybackCoordinator(
        AssistantContext context,
        PlaybackConfig config,
        IStreamingTtsService tts,
        IAssistantAudioOutput audioOutput,
        PlaybackStartupGuard startupGuard,
        IPlaybackObserver? observer = null,
        IAudioResampleService? resampler = null,
        ILogger? logger = null)
    {
        ArgumentNullException.ThrowIfNull(context);
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _tts = tts ?? throw new ArgumentNullException(nameof(tts));
        _audioOutput = audioOutput ?? throw new ArgumentNullException(nameof(audioOutput));
        _startupGuard = startupGuard ?? throw new ArgumentNullException(nameof(startupGuard));
        _timeProvider = context.Time;
        _logger = logger ?? context.Loggers.CreateLogger<PlaybackCoordinator>();
        _observer = observer;

        if (resampler is not null)
        {
            if (resampler.TargetSampleRate != config.TargetFormat.SampleRate || resampler.TargetChannels != config.TargetFormat.Channels)
                throw new ArgumentException("Injected resampler target format must match PlaybackConfig.TargetFormat.", nameof(resampler));
            _resampler = resampler;
            _ownsResampler = false;
        }
        else
        {
            _resampler = new AudioResampleService(new AudioResampleOptions
            {
                TargetSampleRate = config.TargetFormat.SampleRate,
                TargetChannels = config.TargetFormat.Channels,
            });
            _ownsResampler = true;
        }
    }

    public string Name => "Playback";

    public bool IsPlaybackActive => _audioOutput.IsPlaying || _audioOutput.QueueSize > 0;

    public bool IsUnownedPlaybackActive => Volatile.Read(ref _activeUnownedPlayback) != 0;

    public long? ActiveOwnerTurnId
    {
        get { lock (_gate) return _active?.OwnerTurnId; }
    }

    public PlaybackActivitySnapshot Activity
    {
        get
        {
            bool hardwareActive = _audioOutput.IsPlaying || _audioOutput.QueueSize > 0;
            lock (_gate)
            {
                SpeechPlaybackRequest? active = _active;
                bool hasActiveRequest = active is not null && !active.StopIssued && !active.Cancellation.IsCancellationRequested;
                if (!hasActiveRequest && !hardwareActive)
                    return new PlaybackActivitySnapshot(false, false, false, 0, _currentGain);

                if (hasActiveRequest && active!.OwnerTurnId is > 0)
                    return new PlaybackActivitySnapshot(true, IsOwnedByTurn: true, IsUnownedActive: false, active.OwnerTurnId.Value, _currentGain);

                bool isUnowned = hasActiveRequest && active!.OwnerTurnId is null;
                return new PlaybackActivitySnapshot(true, IsOwnedByTurn: false, IsUnownedActive: isUnowned, OwnerTurnId: 0, _currentGain);
            }
        }
    }

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started)
                throw new InvalidOperationException("Speech playback coordinator has already started.");

            _started = true;
            _stopping = false;
            _queue.Open();
            // 播放工作循环生命周期由 StopAsync 独立掌控，不绑定外部启动超时令牌，避免启动完成后误杀活跃播放循环。
            _runCancellation = new CancellationTokenSource();
            _worker = RunAsync(_runCancellation.Token);
        }

        return Task.CompletedTask;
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

        SpeechPlaybackRequest request = await EnqueueRequestAsync(turnId, text, cancellationToken, SpeechQueuePosition.Tail, ttsOptions).ConfigureAwait(false);
        Task<string> completion = request.CompletionSource.Task;
        try
        {
            return await completion.ConfigureAwait(false);
        }
        catch (OperationCanceledException exception) when (completion.IsCanceled)
        {
            throw new ResponsePlaybackCanceledException(exception, request.AudiblePlaybackStarted);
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
        SpeechPlaybackRequest request = await EnqueueRequestAsync(ownerTurnId, text, cancellationToken, queuePosition, ttsOptions).ConfigureAwait(false);
        return new SpeechPlaybackHandle(request.RequestId, request.CompletionSource.Task);
    }

    private async ValueTask<SpeechPlaybackRequest> EnqueueRequestAsync(
        long? ownerTurnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken cancellationToken,
        SpeechQueuePosition queuePosition,
        TtsSynthesisOptions? ttsOptions)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (queuePosition is not SpeechQueuePosition.Head and not SpeechQueuePosition.Tail)
            throw new ArgumentOutOfRangeException(nameof(queuePosition), queuePosition, null);

        CancellationToken runToken;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (!_started || _stopping || _runCancellation is null)
                throw new InvalidOperationException("Speech playback coordinator is not running.");
            runToken = _runCancellation.Token;
        }

        return await _queue
            .EnqueueAsync(ownerTurnId, text, cancellationToken, runToken, queuePosition, ttsOptions)
            .ConfigureAwait(false);
    }

    public void StopCurrentSpeech()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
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

    public bool TryDuck(long ownerTurnId, float targetGain, out float previousGain)
    {
        lock (_gate)
        {
            if (ownerTurnId <= 0 || _stopping || _active is not { StopIssued: false } active
                || active.OwnerTurnId != ownerTurnId || active.Cancellation.IsCancellationRequested)
            {
                previousGain = _currentGain;
                return false;
            }

            if (active.RestoreGain is { } existingRestore)
            {
                previousGain = existingRestore;
                return true;
            }

            if (!float.IsFinite(targetGain) || targetGain < 0f || targetGain >= _currentGain)
            {
                previousGain = _currentGain;
                return false;
            }

            float saved = _currentGain;
            _audioOutput.SetGain(targetGain);
            _currentGain = targetGain;
            active.RestoreGain = saved;
            previousGain = saved;
            return true;
        }
    }

    public bool Restore(long ownerTurnId, float restoreGain)
    {
        lock (_gate)
        {
            if (ownerTurnId <= 0 || _active is not { StopIssued: false } active
                || active.OwnerTurnId != ownerTurnId || active.Cancellation.IsCancellationRequested
                || active.RestoreGain is null)
                return false;

            if (!float.IsFinite(restoreGain) || restoreGain < 0f || restoreGain > 1f)
                return false;

            _audioOutput.SetGain(restoreGain);
            _currentGain = restoreGain;
            active.RestoreGain = null;
            return true;
        }
    }

    /// <summary>
    /// 按归属回合执行停止：在同一门锁下校验归属并占位停止，防止过期回合误杀新回合或宿主播报。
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
            _startupGuard.Clear();
            try { active.Cancellation.Cancel(); }
            catch (ObjectDisposedException) { }
        }
    }

    public Task StopAsync()
    {
        Task? worker;
        CancellationTokenSource? runToCancel;
        TaskCompletionSource stopBarrier;
        lock (_gate)
        {
            if (_activeStopTask is { } inFlight)
                return inFlight;

            if (!_started && _worker is null)
                return Task.CompletedTask;

            _stopping = true;
            _queue.Close();
            runToCancel = _runCancellation;
            worker = _worker;
            stopBarrier = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _activeStopTask = stopBarrier.Task;
        }

        _ = CompleteStopAsync(worker, runToCancel, stopBarrier);
        return stopBarrier.Task;
    }

    private async Task CompleteStopAsync(Task? worker, CancellationTokenSource? runToCancel, TaskCompletionSource stopBarrier)
    {
        Exception? failure = null;
        try
        {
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
                _startupGuard.Clear();
                _queue.CancelPendingRequests();
                CancellationTokenSource? toDispose = null;
                lock (_gate)
                {
                    if (ReferenceEquals(_worker, worker))
                    {
                        _started = false;
                        _stopping = false;
                        _active = null;
                        Volatile.Write(ref _activeUnownedPlayback, 0);
                        _worker = null;
                        toDispose = _runCancellation;
                        _runCancellation = null;
                    }

                    if (ReferenceEquals(_activeStopTask, stopBarrier.Task))
                        _activeStopTask = null;
                }

                toDispose?.Dispose();
            }

            if (cancellationFailure is not null)
                ExceptionDispatchInfo.Throw(cancellationFailure);
        }
        catch (Exception ex)
        {
            failure = ex;
        }
        finally
        {
            if (failure is not null)
                stopBarrier.TrySetException(failure);
            else
                stopBarrier.TrySetResult();
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        try { await StopAsync().ConfigureAwait(false); }
        catch { }

        if (_ownsResampler)
            _resampler.Dispose();
        _queue.Dispose();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        try { StopAsync().GetAwaiter().GetResult(); }
        catch { }

        if (_ownsResampler)
            _resampler.Dispose();
        _queue.Dispose();
    }

    private async Task<string> ExecuteAsync(SpeechPlaybackRequest request, CancellationToken cancellationToken)
    {
        TtsSynthesisOptions? effectiveTtsOptions = request.TtsOptions ?? _config.DefaultTtsOptions;
        string? effectiveVoice = effectiveTtsOptions?.Voice;
        if (_hasObservedTtsVoice && !string.Equals(_lastEffectiveTtsVoice, effectiveVoice, StringComparison.Ordinal))
            _observer?.OnTtsVoiceChanged(effectiveVoice);
        _lastEffectiveTtsVoice = effectiveVoice;
        _hasObservedTtsVoice = true;

        var pump = new TtsPlaybackPump(
            _config,
            _tts,
            effectiveTtsOptions,
            _audioOutput,
            _resampler,
            _timeProvider,
            _logger,
            request.OwnerTurnId,
            _observer,
            _resampleScratch,
            request);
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
                                    try
                                    {
                                        _audioOutput.SetGain(gain);
                                        lock (_gate)
                                            _currentGain = gain;
                                    }
                                    catch (Exception gainEx)
                                    {
                                        _logger.LogWarning(gainEx, "播放结束后恢复播放增益失败 (requestId={RequestId}, gain={Gain})。", request.RequestId, gain);
                                    }
                                }

                                NotifyPlaybackStoppedSafe();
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
                        request.TrySetException(failure ?? exception);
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

            try { run?.Cancel(); }
            catch { }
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
            _startupGuard.Clear();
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

    private void NotifyPlaybackStoppedSafe()
    {
        if (_observer is null)
            return;

        try { _observer.OnPlaybackStopped(); }
        catch (Exception ex) { _logger.LogWarning(ex, "播放停止观测回调执行失败。"); }
    }
}
