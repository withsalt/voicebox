using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Streaming;

/// <summary>
/// Query-side interval pooler for the streaming speaker engine: filters causal 20ms steps from
/// primary or linear-AEC frame rings using DTD/render metadata, computes strict 0%-overlap H1/H2
/// half-splits, pools pure-echo competitor embeddings directly from cached <c>(h_t, w_t)</c> steps
/// without extra ONNX inference, and runs double-precision two-pass centered ASTP + head projection.
/// </summary>
internal static class SpeakerIntervalPooler
{
    private const double VarianceEps = 1e-6;
    private const double WeightFloor = 1e-6;

    /// <summary>
    /// Pools <paramref name="stepCount"/> packed 20ms steps (<c>[stepCount * FrameEmbeddingDimension]</c>)
    /// into a unit-norm speaker embedding using the exact training-time masked ASTP formula.
    /// </summary>
    public static bool PoolAndProject(
        IStreamingSpeakerService encoder,
        ReadOnlySpan<float> packedH,
        ReadOnlySpan<float> packedW,
        int stepCount,
        Span<float> dstEmbedding)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        int dim = encoder.FrameEmbeddingDimension;
        if (stepCount <= 0 || dim <= 0 || packedH.Length < stepCount * dim || packedW.Length < stepCount * dim || dstEmbedding.Length < encoder.EmbeddingDimension)
            return false;

        double uniformFloor = Math.Clamp(encoder.AttentionUniformFloor, 0f, 1f);
        double attScale = 1.0 - uniformFloor;

        double[]? rentedMean = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        double[]? rentedStd = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        double[]? rentedWMean = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        double[]? rentedUSum = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        try
        {
            Span<double> mean = rentedMean is not null ? rentedMean.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> std = rentedStd is not null ? rentedStd.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> wMean = rentedWMean is not null ? rentedWMean.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> uSum = rentedUSum is not null ? rentedUSum.AsSpan(0, dim) : stackalloc double[dim];

            wMean.Clear();
            for (int t = 0; t < stepCount; t++)
            {
                int row = t * dim;
                for (int d = 0; d < dim; d++)
                    wMean[d] += packedW[row + d];
            }
            for (int d = 0; d < dim; d++)
                wMean[d] = Math.Max(WeightFloor, wMean[d] / stepCount);

            uSum.Clear();
            mean.Clear();
            for (int t = 0; t < stepCount; t++)
            {
                int row = t * dim;
                for (int d = 0; d < dim; d++)
                {
                    double u = attScale * (packedW[row + d] / wMean[d]) + uniformFloor;
                    uSum[d] += u;
                    mean[d] += u * packedH[row + d];
                }
            }
            for (int d = 0; d < dim; d++)
            {
                uSum[d] = Math.Max(WeightFloor, uSum[d]);
                mean[d] /= uSum[d];
            }

            std.Clear();
            for (int t = 0; t < stepCount; t++)
            {
                int row = t * dim;
                for (int d = 0; d < dim; d++)
                {
                    double u = attScale * (packedW[row + d] / wMean[d]) + uniformFloor;
                    double diff = packedH[row + d] - mean[d];
                    std[d] += u * diff * diff;
                }
            }

            for (int d = 0; d < dim; d++)
                std[d] = Math.Sqrt(Math.Max(0.0, std[d] / uSum[d]) + VarianceEps);

            return encoder.ProjectPooledStats(mean, std, dstEmbedding);
        }
        finally
        {
            if (rentedUSum is not null)
                ArrayPool<double>.Shared.Return(rentedUSum);
            if (rentedWMean is not null)
                ArrayPool<double>.Shared.Return(rentedWMean);
            if (rentedStd is not null)
                ArrayPool<double>.Shared.Return(rentedStd);
            if (rentedMean is not null)
                ArrayPool<double>.Shared.Return(rentedMean);
        }
    }

    /// <summary>
    /// Captures eligible <c>(h_t, w_t)</c> steps and metadata under caller's state lock into rented
    /// buffers so <see cref="ProjectSnapshot"/> can run ASTP + head projection completely lock-free.
    /// </summary>
    public static IntervalSnapshot CaptureSnapshotLocked(
        IStreamingSpeakerService encoder,
        SpeakerDecisionPolicy policy,
        StreamingFrameRing primaryRing,
        StreamingFrameRing linearRing,
        NearEndQualityRing qualityRing,
        long streamEpoch,
        long poolStart,
        long poolEnd,
        bool hasPrimaryStream,
        long primaryEpoch,
        int ingressPrimaryGen,
        bool hasLinearStream,
        long linearEpoch,
        int ingressLinearGen,
        int encodedLinearGen,
        long encodedLinearWatermark,
        bool useNearEndMask,
        bool preferLinearAec,
        int minPooledSteps,
        int halfSplitMinSteps)
    {
        int maxSteps = primaryRing.CapacitySteps;
        int[] primarySlots = ArrayPool<int>.Shared.Rent(maxSteps);
        int[] linearSlots = ArrayPool<int>.Shared.Rent(maxSteps);
        int[] keptSlots = ArrayPool<int>.Shared.Rent(maxSteps);
        try
        {
            int primaryCount = primaryRing.CollectMatchingSlots(streamEpoch, poolStart, poolEnd, primarySlots.AsSpan(0, maxSteps), out int primaryGen, out _);
            if (primaryCount > 0 && (!hasPrimaryStream || primaryEpoch != streamEpoch || primaryGen != ingressPrimaryGen))
                primaryCount = 0;

            bool tryLinear = preferLinearAec && primaryCount > 0 && hasLinearStream && linearEpoch == streamEpoch;
            int linearCount = 0;
            if (tryLinear)
            {
                linearCount = linearRing.CollectMatchingSlots(streamEpoch, poolStart, poolEnd, linearSlots.AsSpan(0, maxSteps), out int linearGen, out _);
                bool linearFresh = linearGen == ingressLinearGen
                    && encodedLinearGen == ingressLinearGen
                    && encodedLinearWatermark >= poolEnd - policy.PlaybackChunkSamples;
                float coverage = linearCount / (float)primaryCount;
                tryLinear = linearFresh && linearCount >= minPooledSteps && coverage >= policy.Scoring.LinearAecMinCoverageRatio;
            }

            bool useLinear = false;
            int keptCount = 0, totalActiveSteps = 0, echoMaskedSteps = 0, renderActiveKept = 0, nearEndProbCount = 0;
            double nearEndProbSum = 0, qualityQSum = 0;
            long firstKeptStart = long.MaxValue, lastKeptEnd = long.MinValue;
            StreamingFrameRing chosenRing = primaryRing;

            if (tryLinear)
            {
                FilterStepsLocked(
                    linearRing,
                    qualityRing,
                    policy,
                    streamEpoch,
                    linearSlots.AsSpan(0, linearCount),
                    useNearEndMask,
                    requireLinearConverged: true,
                    keptSlots,
                    out keptCount,
                    out totalActiveSteps,
                    out echoMaskedSteps,
                    out renderActiveKept,
                    out nearEndProbSum,
                    out nearEndProbCount,
                    out qualityQSum,
                    out firstKeptStart,
                    out lastKeptEnd);
                if (keptCount >= minPooledSteps)
                {
                    useLinear = true;
                    chosenRing = linearRing;
                }
            }

            if (!useLinear)
            {
                FilterStepsLocked(
                    primaryRing,
                    qualityRing,
                    policy,
                    streamEpoch,
                    primarySlots.AsSpan(0, primaryCount),
                    useNearEndMask,
                    requireLinearConverged: false,
                    keptSlots,
                    out keptCount,
                    out totalActiveSteps,
                    out echoMaskedSteps,
                    out renderActiveKept,
                    out nearEndProbSum,
                    out nearEndProbCount,
                    out qualityQSum,
                    out firstKeptStart,
                    out lastKeptEnd);
                chosenRing = primaryRing;
            }

            int dim = encoder.FrameEmbeddingDimension;
            float[]? keptH = null;
            float[]? keptW = null;
            int h1Count = 0, h2Start = 0, h2Count = 0;
            if (keptCount >= minPooledSteps)
            {
                int hwLen = checked(keptCount * dim);
                keptH = ArrayPool<float>.Shared.Rent(hwLen);
                keptW = ArrayPool<float>.Shared.Rent(hwLen);
                for (int i = 0; i < keptCount; i++)
                {
                    int slot = keptSlots[i];
                    chosenRing.GetStepH(slot).CopyTo(keptH.AsSpan(i * dim, dim));
                    chosenRing.GetStepW(slot).CopyTo(keptW.AsSpan(i * dim, dim));
                }

                if (keptCount >= halfSplitMinSteps)
                    ComputeZeroOverlapHalfSplitLocked(chosenRing, policy.StepSupportSamples, keptSlots.AsSpan(0, keptCount), out h1Count, out h2Start, out h2Count);
            }

            float meanQ = keptCount > 0 ? (float)(qualityQSum / keptCount) : 0f;
            float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
            float renderRatio = keptCount > 0 ? renderActiveKept / (float)keptCount : 0f;
            bool hasRange = keptCount > 0 && lastKeptEnd > firstKeptStart;
            return new IntervalSnapshot(
                keptH,
                keptW,
                keptCount,
                totalActiveSteps,
                echoMaskedSteps,
                meanQ,
                meanNearEnd,
                renderRatio,
                useLinear,
                hasRange ? firstKeptStart : 0,
                hasRange ? lastKeptEnd : 0,
                h1Count,
                h2Start,
                h2Count);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(keptSlots);
            ArrayPool<int>.Shared.Return(linearSlots);
            ArrayPool<int>.Shared.Return(primarySlots);
        }
    }

    public static PoolResult ProjectSnapshot(
        IStreamingSpeakerService encoder,
        IntervalSnapshot snapshot,
        Span<float> dstFullEmbedding,
        Span<float> dstHalf1Embedding,
        Span<float> dstHalf2Embedding)
    {
        try
        {
            int dim = encoder.FrameEmbeddingDimension;
            if (snapshot.PackedH is null || snapshot.PackedW is null || snapshot.KeptCount <= 0)
            {
                return new PoolResult(
                    HasEmbedding: false,
                    HasHalfSplit: false,
                    snapshot.KeptCount,
                    snapshot.TotalActiveSteps,
                    snapshot.EchoMaskedSteps,
                    snapshot.MeanQualityQ,
                    snapshot.MeanNearEndProbability,
                    snapshot.RenderActiveRatio,
                    snapshot.UsedLinearAec,
                    snapshot.EvidenceStartSample,
                    snapshot.EvidenceEndSampleExclusive);
            }

            bool hasFull = PoolAndProject(encoder, snapshot.PackedH.AsSpan(0, snapshot.KeptCount * dim), snapshot.PackedW.AsSpan(0, snapshot.KeptCount * dim), snapshot.KeptCount, dstFullEmbedding);
            bool hasHalves = false;
            if (hasFull && snapshot.H1Count > 0 && snapshot.H2Count > 0 && !dstHalf1Embedding.IsEmpty && !dstHalf2Embedding.IsEmpty)
            {
                bool ok1 = PoolAndProject(encoder, snapshot.PackedH.AsSpan(0, snapshot.H1Count * dim), snapshot.PackedW.AsSpan(0, snapshot.H1Count * dim), snapshot.H1Count, dstHalf1Embedding);
                bool ok2 = ok1 && PoolAndProject(encoder, snapshot.PackedH.AsSpan(snapshot.H2Start * dim, snapshot.H2Count * dim), snapshot.PackedW.AsSpan(snapshot.H2Start * dim, snapshot.H2Count * dim), snapshot.H2Count, dstHalf2Embedding);
                hasHalves = ok2;
            }

            return new PoolResult(
                HasEmbedding: hasFull,
                HasHalfSplit: hasHalves,
                snapshot.KeptCount,
                snapshot.TotalActiveSteps,
                snapshot.EchoMaskedSteps,
                snapshot.MeanQualityQ,
                snapshot.MeanNearEndProbability,
                snapshot.RenderActiveRatio,
                snapshot.UsedLinearAec,
                snapshot.EvidenceStartSample,
                snapshot.EvidenceEndSampleExclusive);
        }
        finally
        {
            snapshot.ReturnBuffers();
        }
    }

    /// <summary>
    /// Pools a pure-echo competitor embedding directly from already-encoded primary frame ring steps
    /// without invoking ONNX again.
    /// </summary>
    public static bool TryPoolEchoEmbedding(
        object stateLock,
        IStreamingSpeakerService encoder,
        SpeakerDecisionPolicy policy,
        StreamingFrameRing primaryRing,
        long streamEpoch,
        long startSample,
        long endSampleExclusive,
        int minSteps,
        Span<float> dstEmbedding)
    {
        int maxSteps = primaryRing.CapacitySteps;
        int dim = encoder.FrameEmbeddingDimension;
        int[] slots = ArrayPool<int>.Shared.Rent(maxSteps);
        float[]? packedH = null;
        float[]? packedW = null;
        try
        {
            int count = 0;
            lock (stateLock)
            {
                int rawCount = primaryRing.CollectMatchingSlots(streamEpoch, startSample, endSampleExclusive, slots.AsSpan(0, maxSteps), out _, out _);
                for (int i = 0; i < rawCount; i++)
                {
                    float rms = primaryRing.GetStepRms(slots[i]);
                    if (float.IsFinite(rms) && rms >= policy.MinFrameRms)
                        slots[count++] = slots[i];
                }

                if (count < minSteps)
                    return false;

                int hwLen = checked(count * dim);
                packedH = ArrayPool<float>.Shared.Rent(hwLen);
                packedW = ArrayPool<float>.Shared.Rent(hwLen);
                for (int i = 0; i < count; i++)
                {
                    int slot = slots[i];
                    primaryRing.GetStepH(slot).CopyTo(packedH.AsSpan(i * dim, dim));
                    primaryRing.GetStepW(slot).CopyTo(packedW.AsSpan(i * dim, dim));
                }
            }

            return PoolAndProject(encoder, packedH.AsSpan(0, count * dim), packedW.AsSpan(0, count * dim), count, dstEmbedding);
        }
        finally
        {
            if (packedW is not null)
                ArrayPool<float>.Shared.Return(packedW);
            if (packedH is not null)
                ArrayPool<float>.Shared.Return(packedH);
            ArrayPool<int>.Shared.Return(slots);
        }
    }

    private static void FilterStepsLocked(
        StreamingFrameRing ring,
        NearEndQualityRing qualityRing,
        SpeakerDecisionPolicy policy,
        long streamEpoch,
        ReadOnlySpan<int> slots,
        bool useNearEndMask,
        bool requireLinearConverged,
        int[] keptSlots,
        out int keptCount,
        out int totalActiveSteps,
        out int echoMaskedSteps,
        out int renderActiveKept,
        out double nearEndProbSum,
        out int nearEndProbCount,
        out double qualityQSum,
        out long firstKeptStart,
        out long lastKeptEnd)
    {
        keptCount = 0;
        totalActiveSteps = 0;
        echoMaskedSteps = 0;
        renderActiveKept = 0;
        nearEndProbSum = 0;
        nearEndProbCount = 0;
        qualityQSum = 0;
        firstKeptStart = long.MaxValue;
        lastKeptEnd = long.MinValue;

        for (int i = 0; i < slots.Length; i++)
        {
            int slot = slots[i];
            long stepStart = ring.GetStepStartSample(slot);
            float stepRms = ring.GetStepRms(slot);
            if (!float.IsFinite(stepRms) || stepRms < policy.MinFrameRms)
                continue;

            totalActiveSteps++;
            bool hasMeta = TryGetStepMetaLocked(
                qualityRing,
                policy,
                streamEpoch,
                stepStart,
                out bool isEchoMasked,
                out bool renderActive,
                out float nearEndProb,
                out bool linearConverged);
            if (requireLinearConverged && !linearConverged)
                continue;
            if (useNearEndMask && hasMeta && isEchoMasked)
            {
                echoMaskedSteps++;
                continue;
            }

            keptSlots[keptCount++] = slot;
            qualityQSum += ring.GetStepQualityQ(slot);
            if (stepStart < firstKeptStart)
                firstKeptStart = stepStart;
            long stepEnd = stepStart + policy.StepSupportSamples;
            if (stepEnd > lastKeptEnd)
                lastKeptEnd = stepEnd;

            if (hasMeta)
            {
                if (renderActive)
                    renderActiveKept++;
                if (nearEndProb >= 0f)
                {
                    nearEndProbSum += nearEndProb;
                    nearEndProbCount++;
                }
            }
        }
    }

    private static bool TryGetStepMetaLocked(
        NearEndQualityRing qualityRing,
        SpeakerDecisionPolicy policy,
        long streamEpoch,
        long stepStart,
        out bool isEchoMasked,
        out bool renderActive,
        out float nearEndProbability,
        out bool linearConverged)
    {
        int shift = policy.FrameShiftSamples;
        int halfShift = shift / 2;
        long supportEnd = stepStart + policy.StepSupportSamples;
        float minProb = policy.Scoring.NearEndMaskMinProbability;
        float renderTh = policy.Scoring.RenderActiveRms;

        int found = 0, maskedCount = 0, linearMetaCount = 0, pCount = 0;
        bool anyEchoLike = false, anyNearEnd = false, anyRender = false;
        float pSum = 0f;

        for (long sample = stepStart + halfShift; sample < supportEnd; sample += shift)
        {
            if (!qualityRing.TryGetFrameMeta(streamEpoch, sample, out NearEndQualityRing.FrameMeta m))
                continue;

            found++;
            if (NearEndQualityRing.IsEchoMasked(in m, minProb, renderTh))
                maskedCount++;
            if (NearEndQualityRing.IsEchoLike(in m))
                anyEchoLike = true;
            if (NearEndQualityRing.IsNearEndSpeech(in m))
                anyNearEnd = true;
            if (m.RenderRms >= renderTh)
                anyRender = true;
            if (NearEndQualityRing.HasLinearAec(in m))
                linearMetaCount++;
            if (NearEndQualityRing.HasDtd(in m) && m.NearEndProbability >= 0f)
            {
                pSum += m.NearEndProbability;
                pCount++;
            }
        }

        if (found == 0)
        {
            isEchoMasked = false;
            renderActive = false;
            nearEndProbability = -1f;
            linearConverged = false;
            return false;
        }

        isEchoMasked = maskedCount == found || (anyEchoLike && !anyNearEnd);
        renderActive = anyRender;
        nearEndProbability = pCount > 0 ? pSum / pCount : -1f;
        linearConverged = linearMetaCount == found;
        return true;
    }

    private static void ComputeZeroOverlapHalfSplitLocked(StreamingFrameRing ring, int stepSupportSamples, ReadOnlySpan<int> keptSlots, out int h1Count, out int h2Start, out int h2Count)
    {
        int count = keptSlots.Length;
        int mid = count / 2;
        if (mid <= 0 || count < 3)
        {
            h1Count = 0;
            h2Start = 0;
            h2Count = 0;
            return;
        }

        long h1SupportEnd = ring.GetStepStartSample(keptSlots[mid - 1]) + stepSupportSamples;
        int s2 = mid;
        while (s2 < count && ring.GetStepStartSample(keptSlots[s2]) < h1SupportEnd)
            s2++;

        int c2 = count - s2;
        if (c2 <= 0)
        {
            h1Count = 0;
            h2Start = 0;
            h2Count = 0;
            return;
        }

        h1Count = mid;
        h2Start = s2;
        h2Count = c2;
    }

    internal readonly record struct IntervalSnapshot(
        float[]? PackedH,
        float[]? PackedW,
        int KeptCount,
        int TotalActiveSteps,
        int EchoMaskedSteps,
        float MeanQualityQ,
        float MeanNearEndProbability,
        float RenderActiveRatio,
        bool UsedLinearAec,
        long EvidenceStartSample,
        long EvidenceEndSampleExclusive,
        int H1Count,
        int H2Start,
        int H2Count)
    {
        public void ReturnBuffers()
        {
            if (PackedW is not null)
                ArrayPool<float>.Shared.Return(PackedW);
            if (PackedH is not null)
                ArrayPool<float>.Shared.Return(PackedH);
        }
    }

    internal readonly record struct PoolResult(
        bool HasEmbedding,
        bool HasHalfSplit,
        int EffectiveSteps,
        int TotalActiveSteps,
        int EchoMaskedSteps,
        float MeanQualityQ,
        float MeanNearEndProbability,
        float RenderActiveRatio,
        bool UsedLinearAec,
        long EvidenceStartSample,
        long EvidenceEndSampleExclusive)
    {
        public bool HasEvidenceRange => EvidenceEndSampleExclusive > EvidenceStartSample;
    }
}
