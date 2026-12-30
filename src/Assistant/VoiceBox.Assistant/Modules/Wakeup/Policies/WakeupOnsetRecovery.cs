using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Modules.Wakeup.Policies;

/// <summary>
/// Recovers the clipped onset of a zero-pause continuous one-shot command when VAD confirms speech
/// immediately at the post-wake replay boundary (<see cref="WakeupFollowUp.ReplayStartSample"/>).
/// Scans backward through <see cref="AudioTrack"/> using wait-free SIMD energy reads (zero PCM copies,
/// zero heap allocations) to locate the closure/silence boundary separating the wake word from the first syllable.
/// </summary>
internal static class WakeupOnsetRecovery
{
    /// <summary>
    /// Maximum distance from <see cref="WakeupFollowUp.ReplayStartSample"/> to VAD speech confirmation
    /// (<c>SpeechSegment.EndSampleExclusive</c>) that still indicates speech was already underway at the replay boundary
    /// (FireRedVAD MinSpeechFrame = 80ms plus smoothing/consonant ramp up to ~120ms).
    /// </summary>
    public const int DefaultImmediateOnsetMaxMs = 130;

    /// <summary>
    /// Maximum backtrack before <see cref="WakeupFollowUp.WakeEndSample"/> when KWS lookahead smears
    /// <c>wakeEnd</c> slightly into a tightly coarticulated first syllable. Only crossed when a clear
    /// acoustic valley/silence boundary is observed; fallback without a valley stays at <c>WakeEndSample</c>.
    /// </summary>
    public const int DefaultPreWakeBacktrackMs = 80;

    private const int AnalysisFrameMs = 10;
    private const int ReferenceWindowMs = 80;
    private const int MaxSearchFrames = 32;
    private const int MaxQuietLeadFrames = 2;
    private const float SilenceLeadMaxRms = 0.008f;
    private const float MinReferenceRms = 1e-4f;
    private const float ValleyRelativeRatio = 0.28f;
    private const float ValleyMaxRelativeRatio = 0.50f;
    private const float ValleyMinFloorRms = 0.006f;
    private const float LocalDipRiseFactor = 1.25f;
    private const float FallbackDipRelativeRatio = 0.65f;
    private const float MaxContinuousFallbackRatio = 1.60f;

    public static long RecoverStartSample(
        AudioTrack? processedTrack,
        in WakeupFollowUp followUp,
        in AudioSegment speechSegment,
        int sampleRate,
        int channels,
        int immediateOnsetMaxMs = DefaultImmediateOnsetMaxMs,
        int preWakeBacktrackMs = DefaultPreWakeBacktrackMs)
    {
        if (processedTrack is null
            || sampleRate <= 0
            || channels <= 0
            || !followUp.IsValid
            || !speechSegment.IsNonEmpty
            || speechSegment.StreamEpoch != followUp.StreamEpoch)
        {
            return speechSegment.StartSample;
        }

        long replayStart = followUp.ReplayStartSample;
        if (replayStart <= 0 || speechSegment.StartSample != replayStart)
            return speechSegment.StartSample;

        long immediateMaxSamples = MsToSamples(Math.Max(0, immediateOnsetMaxMs), sampleRate, channels);
        if (immediateMaxSamples <= 0 || speechSegment.EndSampleExclusive - replayStart > immediateMaxSamples)
            return replayStart;

        AudioTrackBounds bounds = processedTrack.GetBounds();
        if (!bounds.HasData || bounds.StreamEpoch != followUp.StreamEpoch)
            return replayStart;

        long wakeEnd = followUp.WakeEndSample;
        if (wakeEnd <= 0 || wakeEnd > replayStart)
            return replayStart;

        long durationSamples = (long)Math.Max(0.0, followUp.Duration.TotalMilliseconds) * sampleRate * channels / 1000;
        long maxPreWakeSamples = Math.Min(MsToSamples(Math.Max(0, preWakeBacktrackMs), sampleRate, channels), durationSamples / 2);
        long searchMin = Math.Max(bounds.RetainedStartSample, Math.Max(0L, wakeEnd - maxPreWakeSamples));
        if (searchMin >= replayStart)
            return replayStart;

        int frameSamples = Math.Max(1, (int)MsToSamples(AnalysisFrameMs, sampleRate, channels));
        int frameCount = (int)Math.Min(MaxSearchFrames, (replayStart - searchMin) / frameSamples);
        if (frameCount <= 0)
            return replayStart;

        // Align searchMin so the last analysis frame ends strictly at replayStart.
        searchMin = replayStart - (long)frameCount * frameSamples;

        long refWindowSamples = MsToSamples(ReferenceWindowMs, sampleRate, channels);
        long refEnd = Math.Min(bounds.EndSampleExclusive, Math.Min(speechSegment.EndSampleExclusive, checked(replayStart + refWindowSamples)));
        if (refEnd <= replayStart)
            return replayStart;

        var refSegment = new AudioSegment(followUp.StreamEpoch, replayStart, refEnd);
        if (!processedTrack.TryComputeEnergy(in refSegment, bounds.TimelineGeneration, out double refEnergy, out AudioReadStatus refStatus)
            || refStatus != AudioReadStatus.Ok)
        {
            return replayStart;
        }

        float refRms = MathF.Sqrt((float)(Math.Max(0.0, refEnergy) / refSegment.Length));
        if (!float.IsFinite(refRms) || refRms < MinReferenceRms)
            return replayStart;

        Span<float> frameRms = stackalloc float[frameCount];
        for (int f = 0; f < frameCount; f++)
        {
            long frameStart = searchMin + (long)f * frameSamples;
            var frameSegment = new AudioSegment(followUp.StreamEpoch, frameStart, frameStart + frameSamples);
            if (!processedTrack.TryComputeEnergy(in frameSegment, bounds.TimelineGeneration, out double energy, out AudioReadStatus status)
                || status != AudioReadStatus.Ok)
            {
                return replayStart;
            }

            frameRms[f] = MathF.Sqrt((float)(Math.Max(0.0, energy) / frameSamples));
        }

        float valleyThreshold = Math.Min(refRms * ValleyMaxRelativeRatio, Math.Max(ValleyMinFloorRms, refRms * ValleyRelativeRatio));
        for (int f = frameCount - 1; f >= 0; f--)
        {
            if (frameRms[f] > valleyThreshold)
                continue;

            if (frameRms[f] <= SilenceLeadMaxRms)
            {
                int chosen = f;
                int quietSteps = 0;
                while (chosen > 0
                    && quietSteps < MaxQuietLeadFrames
                    && frameRms[chosen - 1] <= SilenceLeadMaxRms
                    && frameRms[chosen - 1] <= frameRms[chosen] * LocalDipRiseFactor)
                {
                    chosen--;
                    quietSteps++;
                }
                return searchMin + (long)chosen * frameSamples;
            }

            bool isLocalDip = f > 0 && frameRms[f - 1] > frameRms[f] * LocalDipRiseFactor;
            if (isLocalDip)
                return searchMin + (long)f * frameSamples;

            // Softer flat plateau (e.g., quieter wake word before louder command): start at the step onset.
            int stepIndex = Math.Min(frameCount, f + 1);
            return searchMin + (long)stepIndex * frameSamples;
        }

        // No deep valley: distinguish continuous vowel-to-vowel coarticulation (comparable energy) from a
        // louder decaying wake-word tail fading into a weak breath/exhale. Never pull a louder tail back in,
        // or its energy can inflate a discarded breath past ListeningMinRms and false-trigger ASR.
        long clampedWakeEnd = Math.Max(searchMin, wakeEnd);
        int wakeEndFrame = (int)Math.Clamp((clampedWakeEnd - searchMin) / frameSamples, 0, frameCount - 1);
        int minIdx = wakeEndFrame;
        float maxPostWakeRms = frameRms[wakeEndFrame];
        for (int f = wakeEndFrame + 1; f < frameCount; f++)
        {
            if (frameRms[f] < frameRms[minIdx])
                minIdx = f;
            if (frameRms[f] > maxPostWakeRms)
                maxPostWakeRms = frameRms[f];
        }

        if (maxPostWakeRms > refRms * MaxContinuousFallbackRatio)
            return replayStart;

        if (frameRms[minIdx] < refRms * FallbackDipRelativeRatio)
            return searchMin + (long)minIdx * frameSamples;

        return clampedWakeEnd;
    }

    private static long MsToSamples(int milliseconds, int sampleRate, int channels)
        => (long)milliseconds * sampleRate * channels / 1000;
}
