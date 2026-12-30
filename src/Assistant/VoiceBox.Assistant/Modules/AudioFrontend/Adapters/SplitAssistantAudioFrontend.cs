using System.Buffers;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Adapters;

/// <summary>
/// Adapts an independent record/play pair. Establishes a monotonic capture sequence for the
/// processed timeline without claiming render reference or simultaneous capture/playback.
/// </summary>
internal sealed class SplitAssistantAudioFrontend : IAssistantAudioFrontend, IDisposable
{
    private readonly IAudioRecordService _record;
    private readonly IAudioPlayService _play;
    private readonly AudioRecordInputAdapter _input;
    private readonly AudioPlayOutputAdapter _output;
    private readonly TimeProvider _timeProvider;
    private long _captureSequence;
    private long _captureSample;
    private int _disposed;

    public SplitAssistantAudioFrontend(IAudioRecordService record, IAudioPlayService play, TimeProvider? timeProvider = null)
    {
        _record = record ?? throw new ArgumentNullException(nameof(record));
        _play = play ?? throw new ArgumentNullException(nameof(play));
        _input = new AudioRecordInputAdapter(_record);
        _output = new AudioPlayOutputAdapter(_play);
        _timeProvider = timeProvider ?? TimeProvider.System;
        _record.OnDataAvailable += OnRecordDataAvailable;
    }

    public IAssistantAudioInput Input => _input;

    public IAssistantAudioOutput Output => _output;

    public SpeakerCaptureDescriptor? SpeakerCapture => null;

    public bool SupportsSimultaneousCapturePlayback => false;

    public bool SupportsRenderReference => false;

    public bool SupportsProcessedCaptureTimeline => true;

    public bool SupportsSpeakerCaptureTimeline => false;

    public event ProcessedCaptureFrameHandler? OnProcessedCaptureFrame;

    public event DuplexAudioFrameHandler? OnDuplexAudioFrame
    {
        add { }
        remove { }
    }

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        await _play.StartPlayingAsync(-1, cancellationToken).ConfigureAwait(false);
        try
        {
            await _record.StartRecordingAsync(-1, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            try { await _play.StopPlayingAsync(CancellationToken.None).ConfigureAwait(false); } catch { }
            throw;
        }
    }

    public async Task StopAsync(CancellationToken cancellationToken = default)
    {
        Exception? captureFailure = null;
        try { await _record.StopRecordingAsync(cancellationToken).ConfigureAwait(false); }
        catch (Exception ex) { captureFailure = ex; }

        try { await _play.StopPlayingAsync(cancellationToken).ConfigureAwait(false); }
        catch when (captureFailure is not null) { }

        if (captureFailure is not null)
            ExceptionDispatchInfo.Throw(captureFailure);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _record.OnDataAvailable -= OnRecordDataAvailable;
    }

    private void OnRecordDataAvailable(ReadOnlySpan<float> audio)
    {
        ProcessedCaptureFrameHandler? handler = OnProcessedCaptureFrame;
        if (handler is null || audio.IsEmpty)
            return;

        long sequence = Interlocked.Increment(ref _captureSequence);
        long endSample = Interlocked.Add(ref _captureSample, audio.Length);
        long startSample = checked(endSample - audio.Length);
        var range = new CaptureRange(
            StreamEpoch: 1,
            StartSequenceNumber: sequence,
            EndSequenceNumber: sequence,
            StartSample: startSample,
            EndSampleExclusive: endSample,
            TimestampTicks: _timeProvider.GetTimestamp());
        float[] buffer = ArrayPool<float>.Shared.Rent(audio.Length);
        try
        {
            audio.CopyTo(buffer);
            var frame = new ProcessedCaptureFrame(
                range,
                _record.Options.SampleRate,
                _record.Options.ChannelCount,
                buffer.AsMemory(0, audio.Length),
                DelaySamples: 0,
                HasDiscontinuity: false);
            handler.Invoke(in frame);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer);
        }
    }
}
