using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Speaker.Streaming.Models;

/// <summary>Configuration options for <see cref="StreamingSpeakerService"/>.</summary>
public sealed class StreamingSpeakerOptions : OnnxExecutionOptions
{
    public StreamingSpeakerOptions()
    {
        ThreadCount = 2;
    }

    /// <summary>Input audio sample rate in Hz (fixed at 16000).</summary>
    public int SampleRate { get; set; } = 16000;

    /// <summary>Input audio channel count (fixed at 1 mono).</summary>
    public int ChannelCount { get; set; } = 1;

    /// <summary>Input audio sample format (fixed at Float32).</summary>
    public SampleFormat SampleFormat { get; set; } = SampleFormat.Float32;

    /// <summary>Directory containing <c>stream_sv_encoder.onnx</c>, <c>stream_sv_head.bin</c>, <c>config.ini</c>, and <c>cohort.bin</c>.</summary>
    public string ModelDirectory { get; set; } = string.Empty;

    /// <summary>Optional standalone cosine threshold (for <see cref="VoiceBox.Core.Services.SpeakerService.ISpeakerService.FeedAudio"/>).</summary>
    public float? Threshold { get; set; }

    /// <summary>Default causal streaming inference chunk in milliseconds (multiple of 20ms, default 80ms = 1280 samples).</summary>
    public int ChunkMs { get; set; } = 80;

    /// <summary>Playback dual-stream causal inference chunk in milliseconds (multiple of 20ms, e.g. 80ms or 120ms).</summary>
    public int PlaybackChunkMs { get; set; } = 80;

    /// <summary>Minimum enrollment duration in milliseconds for standalone <c>Enroll</c>. Default 1000ms.</summary>
    public int MinEnrollMs { get; set; } = 1000;
}
