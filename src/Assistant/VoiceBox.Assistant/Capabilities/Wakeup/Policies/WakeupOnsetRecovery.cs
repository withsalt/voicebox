using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Policies;

/// <summary>
/// 当 VAD 在唤醒后重放边界立即确认人声时，基于 <see cref="AudioTrack"/> 无锁 SIMD 能量读取（零 PCM 拷贝、零堆分配）向前回溯，
/// 定位唤醒词尾音与连说指令首音节之间的静音/能量谷底边界，避免一气呵成指令吞掉首字。
/// </summary>
internal static class WakeupOnsetRecovery
{
    public const int DefaultImmediateOnsetMaxMs = 130;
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

        searchMin = replayStart - (long)frameCount * frameSamples;

        long refWindowSamples = MsToSamples(ReferenceWindowMs, sampleRate, channels);
        long refEndCandidate = refWindowSamples > long.MaxValue - replayStart ? long.MaxValue : replayStart + refWindowSamples;
        long refEnd = Math.Min(bounds.EndSampleExclusive, Math.Min(speechSegment.EndSampleExclusive, refEndCandidate));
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

            int stepIndex = Math.Min(frameCount, f + 1);
            return searchMin + (long)stepIndex * frameSamples;
        }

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

    private static long MsToSamples(int milliseconds, int sampleRate, int channels) => (long)milliseconds * sampleRate * channels / 1000;
}
