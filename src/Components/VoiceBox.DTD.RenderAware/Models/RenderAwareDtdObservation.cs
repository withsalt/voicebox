namespace VoiceBox.DTD.RenderAware.Models;

/// <summary>One render-aware near-end speech observation.</summary>
/// <param name="Probability">Raw general near-end model probability in [0, 1].</param>
/// <param name="SmoothedProbability">Moving-average general near-end probability in [0, 1].</param>
/// <param name="IsNearEndSpeech">Whether <paramref name="SmoothedProbability"/> meets the configured general decision threshold.</param>
/// <param name="FrameIndex">One-based output frame index since construction or reset.</param>
/// <param name="Timestamp">Start time of the newest input hop represented by this observation.</param>
/// <param name="FrameDuration">Duration advanced by each observation.</param>
/// <param name="TargetProbability">Raw target-speaker near-end probability in [0, 1]; 0 when speaker conditioning is inactive.</param>
/// <param name="SmoothedTargetProbability">Moving-average target-speaker near-end probability in [0, 1]; 0 when speaker conditioning is inactive.</param>
/// <param name="IsTargetNearEndSpeech">Whether <paramref name="SmoothedTargetProbability"/> meets the configured target decision threshold.</param>
/// <param name="HasSpeakerConditioning">Whether a speaker-conditioned Contract v2.1 model ran with an active speaker profile.</param>
public readonly record struct RenderAwareDtdObservation(
    float Probability,
    float SmoothedProbability,
    bool IsNearEndSpeech,
    long FrameIndex,
    TimeSpan Timestamp,
    TimeSpan FrameDuration,
    float TargetProbability = 0f,
    float SmoothedTargetProbability = 0f,
    bool IsTargetNearEndSpeech = false,
    bool HasSpeakerConditioning = false);
