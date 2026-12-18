using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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
        int capacity = ring.Length;
        int frameOffset = (int)(start % capacity);
        if (frameOffset < 0)
            frameOffset += capacity;

        for (int f = 0; f < totalFrames; f++)
        {
            long frameStart = start + (long)f * frameSamples;
            int frameLen = (int)Math.Min(frameSamples, end - frameStart);
            byte flag = 0;
            bool dtdNearEnd = false;
            if (useNearEndMask &&
                qualityRing.TryGetFrameMeta(frameStart + frameLen / 2, out NearEndQualityRing.FrameMeta meta) &&
                NearEndQualityRing.HasDtd(in meta))
            {
                hasDtdMask = true;
                if (NearEndQualityRing.IsEchoMasked(in meta, minNearEndProbability, renderActiveRms))
                    flag |= FrameFlagEchoMasked;
                else if (NearEndQualityRing.IsNearEndSpeech(in meta))
                    dtdNearEnd = true;
            }
            double frameEnergyFloor = dtdNearEnd ? minEnergy * 0.25 : minEnergy;
            if (CountRingFrameSpeechSamplesAtOffset(ring, frameOffset, frameLen, frameEnergyFloor) > 0)
                flag |= FrameFlagActive;
            frameOffset += frameLen;
            if (frameOffset >= capacity)
                frameOffset -= capacity;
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

    /// <summary>
    /// Applies a short linear edge taper across a non-contiguous splice boundary to suppress
    /// step discontinuities (broadband clicks) without altering the compacted sample length.
    /// </summary>
    public static void ApplySpliceTaper(Span<float> compacted, int seamOffset, int taperSamples)
    {
        if (taperSamples <= 1 || seamOffset <= 0 || seamOffset >= compacted.Length)
            return;

        int leftLen = Math.Min(taperSamples, seamOffset);
        int rightLen = Math.Min(taperSamples, compacted.Length - seamOffset);
        float invLeft = 1f / leftLen;
        for (int i = 0; i < leftLen; i++)
            compacted[seamOffset - 1 - i] *= i * invLeft;

        float invRight = 1f / rightLen;
        for (int i = 0; i < rightLen; i++)
            compacted[seamOffset + i] *= i * invRight;
    }

    public static int CountRingFrameSpeechSamples(float[] ring, long start, int length, double minEnergy)
    {
        int capacity = ring.Length;
        int offset = (int)(start % capacity);
        if (offset < 0)
            offset += capacity;
        return CountRingFrameSpeechSamplesAtOffset(ring, offset, length, minEnergy);
    }

    private static int CountRingFrameSpeechSamplesAtOffset(float[] ring, int offset, int length, double minEnergy)
    {
        int capacity = ring.Length;
        int firstLength = Math.Min(length, capacity - offset);
        (double energy, int count) = MeasureEnergy(ring.AsSpan(offset, firstLength), 0);
        if (firstLength < length)
        {
            (double secondEnergy, int remainingCount) = MeasureEnergy(ring.AsSpan(0, length - firstLength), energy);
            energy = secondEnergy;
            count += remainingCount;
        }
        return count > 0 && energy / count >= minEnergy ? count : 0;
    }

    private static (double Energy, int Count) MeasureEnergy(ReadOnlySpan<float> samples, double initialEnergy)
    {
        if (samples.IsEmpty)
            return (initialEnergy, 0);

        double sum = 0;
        int i = 0;
        int len = samples.Length;
        ref float srcRef = ref MemoryMarshal.GetReference(samples);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<double> accLo = Vector<double>.Zero;
            Vector<double> accHi = Vector<double>.Zero;
            int step = Vector<float>.Count;
            int limit = len - step;
            for (; i <= limit; i += step)
            {
                Vector<float> v = Vector.LoadUnsafe(ref srcRef, (nuint)i);
                Vector.Widen(v, out Vector<double> lo, out Vector<double> hi);
                accLo += lo * lo;
                accHi += hi * hi;
            }
            sum = Vector.Sum(accLo + accHi);
        }

        for (; i < len; i++)
        {
            double value = Unsafe.Add(ref srcRef, i);
            sum += value * value;
        }

        if (double.IsFinite(sum))
            return (initialEnergy + sum, len);

        return MeasureEnergySkippingNonFinite(samples, initialEnergy);
    }

    private static (double Energy, int Count) MeasureEnergySkippingNonFinite(ReadOnlySpan<float> samples, double energy)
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
