using VoiceBox.DTD.RenderAware.Models;

namespace VoiceBox.DTD.RenderAware;

/// <summary>
/// Stateful streaming double-talk detector that observes microphone and render audio together.
/// One instance represents one audio stream.
/// </summary>
public interface IRenderAwareDtdService : IDisposable
{
    /// <summary>Required input hop size in samples.</summary>
    int HopLength { get; }

    /// <summary>Model analysis window size in samples.</summary>
    int WindowLength { get; }

    /// <summary>Required audio sample rate.</summary>
    uint SampleRate { get; }

    /// <summary>Required audio channel count.</summary>
    uint ChannelCount { get; }

    /// <summary>Whether the loaded model implements ONNX Contract v2.1 speaker conditioning.</summary>
    bool SupportsSpeakerConditioning => false;

    /// <summary>Whether an enrolled target speaker embedding is currently active for conditioning.</summary>
    bool HasActiveSpeakerProfile => false;

    /// <summary>Expected target speaker embedding dimension (0 when speaker conditioning is unsupported).</summary>
    int SpeakerEmbeddingDimension => 0;

    /// <summary>Expected SHA-256 hex digest of the speaker encoder declared in model metadata, if present.</summary>
    string? ExpectedSpeakerEncoderSha256 => null;

    /// <summary>Expected speaker encoder identifier declared in model metadata, if present.</summary>
    string? ExpectedSpeakerEncoderId => null;

    /// <summary>Expected speaker enrollment window duration in milliseconds declared in model metadata, if present.</summary>
    int? ExpectedEnrollmentWindowMs => null;

    /// <summary>
    /// Adds one synchronized microphone/render hop and returns the resulting observation.
    /// Returns <see langword="null"/> while the overlap window is not ready; this normally occurs
    /// on the first call after construction or reset.
    /// </summary>
    RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate);

    /// <summary>
    /// Adds one synchronized microphone, render, and optional linear-AEC post-residual hop and returns the resulting observation.
    /// Falls back to <see cref="Process(ReadOnlySpan{float}, ReadOnlySpan{float}, uint, uint)"/> on Contract v1 implementations.
    /// </summary>
    RenderAwareDtdObservation? Process(
        ReadOnlySpan<float> microphone,
        ReadOnlySpan<float> render,
        ReadOnlySpan<float> microphoneAfterAec,
        bool hasAfterAec,
        uint channels,
        uint sampleRate)
        => Process(microphone, render, channels, sampleRate);

    /// <summary>Activates speaker conditioning with the given target speaker embedding (L2-normalized internally).</summary>
    void SetSpeakerEmbedding(ReadOnlySpan<float> embedding) { }

    /// <summary>Disables speaker conditioning (<c>has_speaker = 0</c>) and resets speaker-branch recurrent state.</summary>
    void ClearSpeakerEmbedding() { }

    /// <summary>Clears only the speaker-branch recurrent and smoothing state while keeping general DTD state intact.</summary>
    void ResetSpeakerState() { }

    /// <summary>Clears overlap, recurrent, smoothing, and timeline state while preserving any active speaker embedding.</summary>
    void Reset();
}
