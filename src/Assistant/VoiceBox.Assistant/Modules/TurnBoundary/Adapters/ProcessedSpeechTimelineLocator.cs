using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Realtime.Timeline;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.TurnBoundary.Adapters;

/// <summary>
/// Standalone processed-capture timeline reservoir for compositions that verify single-talk
/// identity without an installed barge-in detector. It is a pure data-plane sink: every final
/// processed frame is retained in capture order, and the turn boundary locates VAD chunks against
/// it. When barge-in is installed the near-end coordinator's own reservoir plays this role.
/// </summary>
internal sealed class ProcessedSpeechTimelineLocator : IProcessedCaptureFrameSink, ISpeechTimelineLocator
{
    private readonly CaptureTimelineReservoir _reservoir;
    private readonly object _lock = new();

    public ProcessedSpeechTimelineLocator(int capacitySamples)
    {
        if (capacitySamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacitySamples));
        _reservoir = new CaptureTimelineReservoir(capacitySamples);
    }

    public void OnProcessedCapture(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> audio = frame.Audio.Span;
        if (audio.IsEmpty)
            return;
        CaptureRange sourceRange = frame.SourceRange;
        lock (_lock)
            _reservoir.Add(audio, in sourceRange, frame.HasDiscontinuity);
    }

    public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
    {
        lock (_lock)
            return _reservoir.TryLocate(audio, out streamEpoch, out startSample, out endSample);
    }

    public bool TryLocateExpected(
        ReadOnlySpan<float> audio,
        long expectedStreamEpoch,
        long expectedStartSample,
        out long streamEpoch,
        out long startSample,
        out long endSample)
    {
        lock (_lock)
            return _reservoir.TryLocateExpected(audio, expectedStreamEpoch, expectedStartSample, out streamEpoch, out startSample, out endSample);
    }
}
