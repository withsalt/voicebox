using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;

/// <summary>
/// 分离式录音/播放服务适配器。
/// 每次 <see cref="StartAsync"/> 创建独立隔离的 <c>CaptureEpochSession</c>（单调递增 <c>StreamEpoch</c> 且自带序号/样本游标），
/// 彻底隔离旧 epoch 在途回调与重启后新 epoch 计数，未启动、停机中或已释放时静默丢弃帧，并通过 <see cref="ProcessedCaptureSpanHandler"/> 零拷贝同步递送。
/// </summary>
internal sealed class SplitAssistantAudioFrontend : IAssistantAudioFrontend, IDisposable
{
    private readonly IAudioRecordService _record;
    private readonly IAudioPlayService _play;
    private readonly AudioRecordInputAdapter _input;
    private readonly AudioPlayOutputAdapter _output;
    private readonly TimeProvider _timeProvider;
    private readonly SemaphoreSlim _lifecycleGate = new(1, 1);

    private long _nextEpoch;
    private CaptureEpochSession? _activeSession;
    private bool _started;
    private int _disposed;

    public SplitAssistantAudioFrontend(IAudioRecordService record, IAudioPlayService play, TimeProvider timeProvider)
    {
        _record = record ?? throw new ArgumentNullException(nameof(record));
        _play = play ?? throw new ArgumentNullException(nameof(play));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _input = new AudioRecordInputAdapter(_record);
        _output = new AudioPlayOutputAdapter(_play);
        _record.AudioCaptured += OnRecordDataAvailable;
    }

    public IAssistantAudioInput Input => _input;

    public IAssistantAudioOutput Output => _output;

    public IdentityCaptureDescriptor? IdentityCapture => null;

    public bool SupportsSimultaneousCapturePlayback => false;

    public bool SupportsRenderReference => false;

    public bool SupportsProcessedCaptureTimeline => true;

    public bool SupportsIdentityCaptureTimeline => false;

    public event ProcessedCaptureSpanHandler? OnProcessedCaptureFrame;

    public event DuplexAudioFrameHandler? OnDuplexAudioFrame
    {
        add { }
        remove { }
    }

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        await _lifecycleGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started || Volatile.Read(ref _activeSession) is not null)
                throw new InvalidOperationException("SplitAssistantAudioFrontend is already started.");

            await _play.StartPlayingAsync(-1, cancellationToken).ConfigureAwait(false);
            if (Volatile.Read(ref _disposed) != 0)
            {
                try { await _play.StopPlayingAsync(CancellationToken.None).ConfigureAwait(false); }
                catch { }
                throw new ObjectDisposedException(nameof(SplitAssistantAudioFrontend));
            }

            try
            {
                await _record.StartRecordingAsync(-1, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                try { await _play.StopPlayingAsync(CancellationToken.None).ConfigureAwait(false); }
                catch { }
                throw;
            }

            // 仅在播放与录音均成功启动且未释放后才发布新 epoch 会话，并使用全屏障复核 _disposed 防止与并发 Dispose 交错泄漏。
            if (Volatile.Read(ref _disposed) != 0)
            {
                try { await _record.StopRecordingAsync(CancellationToken.None).ConfigureAwait(false); }
                catch { }
                try { await _play.StopPlayingAsync(CancellationToken.None).ConfigureAwait(false); }
                catch { }
                throw new ObjectDisposedException(nameof(SplitAssistantAudioFrontend));
            }

            long epoch = Interlocked.Increment(ref _nextEpoch);
            var session = new CaptureEpochSession(epoch);
            _started = true;
            Interlocked.Exchange(ref _activeSession, session);
            if (Volatile.Read(ref _disposed) != 0)
            {
                _started = false;
                Interlocked.CompareExchange(ref _activeSession, null, session)?.Close();
                try { await _record.StopRecordingAsync(CancellationToken.None).ConfigureAwait(false); }
                catch { }
                try { await _play.StopPlayingAsync(CancellationToken.None).ConfigureAwait(false); }
                catch { }
                throw new ObjectDisposedException(nameof(SplitAssistantAudioFrontend));
            }
        }
        finally
        {
            _lifecycleGate.Release();
        }
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return;

        await _lifecycleGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            CaptureEpochSession? active = Interlocked.Exchange(ref _activeSession, null);
            active?.Close();
            if (!_started || Volatile.Read(ref _disposed) != 0)
            {
                _started = false;
                return;
            }

            _started = false;
            Exception? captureFailure = null;
            try { await _record.StopRecordingAsync(cancellationToken).ConfigureAwait(false); }
            catch (Exception ex) { captureFailure = ex; }

            try { await _play.StopPlayingAsync(cancellationToken).ConfigureAwait(false); }
            catch when (captureFailure is not null) { }

            if (captureFailure is not null)
                ExceptionDispatchInfo.Throw(captureFailure);
        }
        finally
        {
            _lifecycleGate.Release();
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        Interlocked.Exchange(ref _activeSession, null)?.Close();
        _record.AudioCaptured -= OnRecordDataAvailable;
    }

    private void OnRecordDataAvailable(ReadOnlySpan<float> audio)
    {
        if (Volatile.Read(ref _disposed) != 0)
            return;

        CaptureEpochSession? session = Volatile.Read(ref _activeSession);
        ProcessedCaptureSpanHandler? handler = OnProcessedCaptureFrame;
        if (session is null || handler is null || audio.IsEmpty)
            return;

        if (!session.TryNextRange(audio.Length, _timeProvider.GetTimestamp(), out CaptureRange range))
            return;

        // 递送前二次确认当前活跃会话未切换或关闭，防止旧 epoch 在途回调跨越重启/停机边界送达。
        if (!ReferenceEquals(Volatile.Read(ref _activeSession), session) || session.IsClosed)
            return;

        var header = new ProcessedCaptureHeader(range, _record.Options.SampleRate, _record.Options.ChannelCount, DelaySamples: 0, HasDiscontinuity: false);
        handler.Invoke(in header, audio);
    }

    private sealed class CaptureEpochSession(long epoch)
    {
        private long _sequence;
        private long _sample;
        private int _closed;

        public long Epoch { get; } = epoch;

        public bool IsClosed => Volatile.Read(ref _closed) != 0;

        public void Close() => Interlocked.Exchange(ref _closed, 1);

        public bool TryNextRange(int length, long timestampTicks, out CaptureRange range)
        {
            if (Volatile.Read(ref _closed) != 0)
            {
                range = default;
                return false;
            }

            long sequence = Interlocked.Increment(ref _sequence);
            long endSample = Interlocked.Add(ref _sample, length);
            if (Volatile.Read(ref _closed) != 0)
            {
                range = default;
                return false;
            }

            range = new CaptureRange(Epoch, sequence, sequence, checked(endSample - length), endSample, timestampTicks);
            return true;
        }
    }
}
