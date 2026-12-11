using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.Buffering;

/// <summary>
/// Stateless speech/near-end frame classifier and post-lock quality evaluator used by
/// <see cref="SpeakerAudioTimelineBuffer"/> to compact active speech glimpses without allocating.
/// </summary>
internal static class SpeakerSpeechCompactor
{
    public const int StackFrameFlagLimit = 1024;
    public const byte FrameFlagActive = 1;
    public const byte FrameFlagEchoMasked = 2;
    public const byte FrameFlagKeep = 4;

    public static SpeakerCompactedSpeechMetrics ClassifyFrames(
        float[] ring,
        NearEndQualityRing qualityRing,
        int frameSamples,
        long start,
        long end,
        float minFrameRms,
        bool useNearEndMask,
        float minNearEndProbability,
        float renderActiveRms,
        Span<byte> flags,
        out int totalUnmaskedActiveSamples)
    {
        double minEnergy = (double)minFrameRms * minFrameRms;
        int totalFrames = flags.Length;
        bool hasDtdMask = false;

        for (int f = 0; f < totalFrames; f++)
        {
            long frameStart = start + (long)f * frameSamples;
            int frameLen = (int)Math.Min(frameSamples, end - frameStart);
            byte flag = 0;
            if (CountRingFrameSpeechSamples(ring, frameStart, frameLen, minEnergy) > 0)
                flag |= FrameFlagActive;
            if (useNearEndMask &&
                qualityRing.TryGetFrameMeta(frameStart + frameLen / 2, out NearEndQualityRing.FrameMeta meta) &&
                NearEndQualityRing.HasDtd(in meta))
            {
                hasDtdMask = true;
                if (NearEndQualityRing.IsEchoMasked(in meta, minNearEndProbability, renderActiveRms))
                    flag |= FrameFlagEchoMasked;
            }
            flags[f] = flag;
        }

        int compactedSamples = 0;
        int rawSpeechSamples = 0;
        int echoMaskedSamples = 0;
        int silenceSamples = 0;
        totalUnmaskedActiveSamples = 0;

        const byte keptActiveMask = FrameFlagActive | FrameFlagEchoMasked;
        for (int f = 0; f < totalFrames; f++)
        {
            long frameStart = start + (long)f * frameSamples;
            int frameLen = (int)Math.Min(frameSamples, end - frameStart);
            bool active = (flags[f] & FrameFlagActive) != 0;
            bool echoMasked = (flags[f] & FrameFlagEchoMasked) != 0;
            bool bridge = !active
                && f > 0
                && f + 1 < totalFrames
                && (flags[f - 1] & keptActiveMask) == FrameFlagActive
                && (flags[f + 1] & keptActiveMask) == FrameFlagActive;

            if (active)
            {
                rawSpeechSamples += frameLen;
                if (echoMasked)
                {
                    echoMaskedSamples += frameLen;
                }
                else
                {
                    totalUnmaskedActiveSamples += frameLen;
                    compactedSamples += frameLen;
                    flags[f] |= FrameFlagKeep;
                }
            }
            else if (bridge && !echoMasked)
            {
                compactedSamples += frameLen;
                flags[f] |= FrameFlagKeep;
            }
            else
            {
                silenceSamples += frameLen;
            }
        }

        return new SpeakerCompactedSpeechMetrics(compactedSamples, rawSpeechSamples, echoMaskedSamples, silenceSamples, hasDtdMask);
    }

    public static SpeakerWindowQuality ComputeCompactedQuality(ReadOnlySpan<float> compacted)
    {
        if (compacted.IsEmpty)
            return SpeakerWindowQuality.Invalid;

        SpeakerWindowQuality raw = SpeakerWindowQualityEvaluator.EvaluateBasic(compacted);
        return raw.AllFinite
            ? raw with
            {
                SpeechRatio = 1.0,
                SpeechSamples = compacted.Length,
            }
            : SpeakerWindowQuality.Invalid;
    }

    public static int CountRingFrameSpeechSamples(float[] ring, long start, int length, double minEnergy)
    {
        int capacity = ring.Length;
        int offset = (int)(((start % capacity) + capacity) % capacity);
        int firstLength = Math.Min(length, capacity - offset);
        (double energy, int count) = MeasureEnergy(ring.AsSpan(offset, firstLength), 0);
        (double totalEnergy, int remainingCount) = MeasureEnergy(ring.AsSpan(0, length - firstLength), energy);
        int totalCount = count + remainingCount;
        return totalCount > 0 && totalEnergy / totalCount >= minEnergy ? totalCount : 0;
    }

    private static (double Energy, int Count) MeasureEnergy(ReadOnlySpan<float> samples, double energy)
    {
        int count = 0;
        foreach (float value in samples)
        {
            if (float.IsFinite(value))
            {
                energy += (double)value * value;
                count++;
            }
        }

        return (energy, count);
    }
}
