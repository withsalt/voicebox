using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class DeterministicDtdService(bool nearEnd = true, float probability = 0.95f, bool supportsSpeakerConditioning = false)
    : IRenderAwareDtdService
{
    private long _frameIndex;
    private bool _hasSpeakerProfile;

    public float NextProbability { get; set; } = probability;
    public bool NextNearEnd { get; set; } = nearEnd;
    public float NextTargetProbability { get; set; }
    public bool SkipFirstFrame { get; set; } = true;
    public bool ThrowOnSetSpeakerEmbedding { get; set; }
    public bool ThrowOnDispose { get; set; }
    public bool IsDisposed { get; private set; }
    public float LastRenderSample { get; private set; }
    public int PostAecActiveCallCount { get; private set; }
    public int SetSpeakerCallCount { get; private set; }
    public int ClearSpeakerCallCount { get; private set; }
    public int ResetSpeakerStateCallCount { get; private set; }
    public List<string> SpeakerCalls { get; } = [];

    public int HopLength => 320;
    public int WindowLength => 640;
    public uint SampleRate => 16000;
    public uint ChannelCount => 1;
    public bool SupportsSpeakerConditioning => supportsSpeakerConditioning;
    public bool HasActiveSpeakerProfile => _hasSpeakerProfile;
    public int SpeakerEmbeddingDimension => supportsSpeakerConditioning ? 256 : 0;

    public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        => Process(microphone, render, ReadOnlySpan<float>.Empty, hasAfterAec: false, channels, sampleRate);

    public RenderAwareDtdObservation? Process(
        ReadOnlySpan<float> microphone,
        ReadOnlySpan<float> render,
        ReadOnlySpan<float> microphoneAfterAec,
        bool hasAfterAec,
        uint channels,
        uint sampleRate)
    {
        if (hasAfterAec)
            PostAecActiveCallCount++;
        LastRenderSample = render.IsEmpty ? 0f : render[0];
        _frameIndex++;
        if (SkipFirstFrame && _frameIndex == 1)
            return null;

        long idx = SkipFirstFrame ? _frameIndex - 1 : _frameIndex;
        bool hasSpk = supportsSpeakerConditioning && _hasSpeakerProfile;
        float targetProb = hasSpk ? NextTargetProbability : 0f;
        return new RenderAwareDtdObservation(
            NextProbability,
            NextProbability,
            NextNearEnd,
            idx,
            TimeSpan.FromMilliseconds(idx * 20),
            TimeSpan.FromMilliseconds(20),
            HasSpeakerConditioning: hasSpk,
            TargetProbability: targetProb,
            SmoothedTargetProbability: targetProb,
            IsTargetNearEndSpeech: hasSpk && targetProb >= RenderAwareDtdOptions.DefaultTargetDecisionThreshold);
    }

    public void SetSpeakerEmbedding(ReadOnlySpan<float> embedding)
    {
        if (ThrowOnSetSpeakerEmbedding)
            throw new ArgumentException("simulated invalid speaker embedding");
        _hasSpeakerProfile = true;
        SetSpeakerCallCount++;
        SpeakerCalls.Add("set");
    }

    public void ClearSpeakerEmbedding()
    {
        _hasSpeakerProfile = false;
        ClearSpeakerCallCount++;
        SpeakerCalls.Add("clear");
    }

    public void ResetSpeakerState()
    {
        ResetSpeakerStateCallCount++;
        SpeakerCalls.Add("reset");
    }

    public void Reset() => _frameIndex = 0;

    public void Dispose()
    {
        IsDisposed = true;
        if (ThrowOnDispose)
            throw new InvalidOperationException("simulated DTD dispose fault");
    }
}
