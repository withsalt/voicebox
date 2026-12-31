using System.Buffers;
using VoiceBox.Assistant.Capabilities.Speaker.Buffering;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Capabilities.Speaker.Streaming;

/// <summary>
/// 查询侧声纹区间池化器（比特级保真）：按 DTD/播放元数据过滤因果 20ms 步长，计算严格 0% 重叠 H1/H2 半切分，
/// 从缓存步长零 ONNX 池化纯回声竞争原型，并执行双精度两趟居中 ASTP + 头投影。
/// </summary>
internal static class SpeakerIntervalPooler
{
    private const double VarianceEps = 1e-6;
    private const double WeightFloor = 1e-6;

    public static bool PoolAndProject(
        IStreamingSpeakerService encoder,
        ReadOnlySpan<float> packedH,
        ReadOnlySpan<float> packedW,
        int stepCount,
        Span<float> dstEmbedding)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        int dim = encoder.FrameEmbeddingDimension;
        if (stepCount <= 0
            || dim <= 0
            || packedH.Length < stepCount * dim
            || packedW.Length < stepCount * dim
            || dstEmbedding.Length < encoder.EmbeddingDimension)
        {
            return false;
        }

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
    /// 在 <c>_stateLock</c> 内仅执行步长元数据筛选与半切分规划（零 <c>H/W</c> 浮点大块拷贝），
    /// 返回槽位索引与环版本栅栏供锁外无撕裂拷贝。
    /// </summary>
    public static IntervalSelection CaptureSelectionLocked(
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
        bool transferKeptSlots = false;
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

            int h1Count = 0, h2Start = 0, h2Count = 0;
            long clearVersion = chosenRing.ClearVersion;
            long oldestKeptOrd = -1;
            int[]? transferredSlots = null;
            if (keptCount >= minPooledSteps)
            {
                oldestKeptOrd = chosenRing.GetStepOrdinal(keptSlots[0]);
                if (keptCount >= halfSplitMinSteps)
                {
                    ComputeZeroOverlapHalfSplitLocked(
                        chosenRing,
                        policy.StepSupportSamples,
                        keptSlots.AsSpan(0, keptCount),
                        out h1Count,
                        out h2Start,
                        out h2Count);
                }

                transferredSlots = keptSlots;
                transferKeptSlots = true;
            }

            float meanQ = keptCount > 0 ? (float)(qualityQSum / keptCount) : 0f;
            float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
            float renderRatio = keptCount > 0 ? renderActiveKept / (float)keptCount : 0f;
            bool hasRange = keptCount > 0 && lastKeptEnd > firstKeptStart;
            return new IntervalSelection(
                chosenRing,
                transferredSlots,
                keptCount,
                clearVersion,
                oldestKeptOrd,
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
            if (!transferKeptSlots)
                ArrayPool<int>.Shared.Return(keptSlots);
            ArrayPool<int>.Shared.Return(linearSlots);
            ArrayPool<int>.Shared.Return(primarySlots);
        }
    }

    /// <summary>
    /// 在 <c>_stateLock</c> 外拷贝选定槽位的 <c>H/W</c> 帧特征，并通过环序列屏障校验未发生清空或回绕覆盖。
    /// 若校验失败（极罕见竞态），自动归还池数组并返回 <c>false</c> 交由调用方回退至锁内拷贝。
    /// </summary>
    public static bool TryMaterializeSnapshotLockFree(
        IStreamingSpeakerService encoder,
        in IntervalSelection selection,
        out IntervalSnapshot snapshot)
    {
        if (selection.KeptSlots is null || selection.KeptCount <= 0)
        {
            snapshot = new IntervalSnapshot(
                PackedH: null,
                PackedW: null,
                selection.KeptCount,
                selection.TotalActiveSteps,
                selection.EchoMaskedSteps,
                selection.MeanQualityQ,
                selection.MeanNearEndProbability,
                selection.RenderActiveRatio,
                selection.UsedLinearAec,
                selection.EvidenceStartSample,
                selection.EvidenceEndSampleExclusive,
                selection.H1Count,
                selection.H2Start,
                selection.H2Count);
            return true;
        }

        int dim = encoder.FrameEmbeddingDimension;
        int hwLen = checked(selection.KeptCount * dim);
        float[]? keptH = null;
        float[]? keptW = null;
        bool transferred = false;
        try
        {
            keptH = ArrayPool<float>.Shared.Rent(hwLen);
            keptW = ArrayPool<float>.Shared.Rent(hwLen);
            StreamingFrameRing ring = selection.ChosenRing;
            int[] slots = selection.KeptSlots;
            for (int i = 0; i < selection.KeptCount; i++)
            {
                int slot = slots[i];
                ring.GetStepH(slot).CopyTo(keptH.AsSpan(i * dim, dim));
                ring.GetStepW(slot).CopyTo(keptW.AsSpan(i * dim, dim));
            }

            if (!ring.AreSlotsIntact(selection.ClearVersion, selection.OldestKeptOrd))
            {
                snapshot = default;
                return false;
            }

            snapshot = new IntervalSnapshot(
                keptH,
                keptW,
                selection.KeptCount,
                selection.TotalActiveSteps,
                selection.EchoMaskedSteps,
                selection.MeanQualityQ,
                selection.MeanNearEndProbability,
                selection.RenderActiveRatio,
                selection.UsedLinearAec,
                selection.EvidenceStartSample,
                selection.EvidenceEndSampleExclusive,
                selection.H1Count,
                selection.H2Start,
                selection.H2Count);
            transferred = true;
            return true;
        }
        finally
        {
            if (!transferred)
            {
                if (keptW is not null)
                    ArrayPool<float>.Shared.Return(keptW);
                if (keptH is not null)
                    ArrayPool<float>.Shared.Return(keptH);
            }
        }
    }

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
        IntervalSelection selection = CaptureSelectionLocked(
            policy,
            primaryRing,
            linearRing,
            qualityRing,
            streamEpoch,
            poolStart,
            poolEnd,
            hasPrimaryStream,
            primaryEpoch,
            ingressPrimaryGen,
            hasLinearStream,
            linearEpoch,
            ingressLinearGen,
            encodedLinearGen,
            encodedLinearWatermark,
            useNearEndMask,
            preferLinearAec,
            minPooledSteps,
            halfSplitMinSteps);
        try
        {
            if (selection.KeptSlots is null || selection.KeptCount <= 0)
            {
                return new IntervalSnapshot(
                    PackedH: null,
                    PackedW: null,
                    selection.KeptCount,
                    selection.TotalActiveSteps,
                    selection.EchoMaskedSteps,
                    selection.MeanQualityQ,
                    selection.MeanNearEndProbability,
                    selection.RenderActiveRatio,
                    selection.UsedLinearAec,
                    selection.EvidenceStartSample,
                    selection.EvidenceEndSampleExclusive,
                    selection.H1Count,
                    selection.H2Start,
                    selection.H2Count);
            }

            int dim = encoder.FrameEmbeddingDimension;
            int hwLen = checked(selection.KeptCount * dim);
            float[]? keptH = null;
            float[]? keptW = null;
            bool transferred = false;
            try
            {
                keptH = ArrayPool<float>.Shared.Rent(hwLen);
                keptW = ArrayPool<float>.Shared.Rent(hwLen);
                for (int i = 0; i < selection.KeptCount; i++)
                {
                    int slot = selection.KeptSlots[i];
                    selection.ChosenRing.GetStepH(slot).CopyTo(keptH.AsSpan(i * dim, dim));
                    selection.ChosenRing.GetStepW(slot).CopyTo(keptW.AsSpan(i * dim, dim));
                }

                transferred = true;
                return new IntervalSnapshot(
                    keptH,
                    keptW,
                    selection.KeptCount,
                    selection.TotalActiveSteps,
                    selection.EchoMaskedSteps,
                    selection.MeanQualityQ,
                    selection.MeanNearEndProbability,
                    selection.RenderActiveRatio,
                    selection.UsedLinearAec,
                    selection.EvidenceStartSample,
                    selection.EvidenceEndSampleExclusive,
                    selection.H1Count,
                    selection.H2Start,
                    selection.H2Count);
            }
            finally
            {
                if (!transferred)
                {
                    if (keptW is not null)
                        ArrayPool<float>.Shared.Return(keptW);
                    if (keptH is not null)
                        ArrayPool<float>.Shared.Return(keptH);
                }
            }
        }
        finally
        {
            selection.ReturnSlots();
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

            int fullLen = snapshot.KeptCount * dim;
            bool hasFull = PoolAndProject(
                encoder,
                snapshot.PackedH.AsSpan(0, fullLen),
                snapshot.PackedW.AsSpan(0, fullLen),
                snapshot.KeptCount,
                dstFullEmbedding);
            bool hasHalves = false;
            if (hasFull && snapshot.H1Count > 0 && snapshot.H2Count > 0 && !dstHalf1Embedding.IsEmpty && !dstHalf2Embedding.IsEmpty)
            {
                int h1Len = snapshot.H1Count * dim;
                int h2Off = snapshot.H2Start * dim;
                int h2Len = snapshot.H2Count * dim;
                bool ok1 = PoolAndProject(encoder, snapshot.PackedH.AsSpan(0, h1Len), snapshot.PackedW.AsSpan(0, h1Len), snapshot.H1Count, dstHalf1Embedding);
                bool ok2 = ok1 && PoolAndProject(
                    encoder,
                    snapshot.PackedH.AsSpan(h2Off, h2Len),
                    snapshot.PackedW.AsSpan(h2Off, h2Len),
                    snapshot.H2Count,
                    dstHalf2Embedding);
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

    public static bool TryPoolEchoEmbedding(
        Lock stateLock,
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
            long clearVersion;
            long oldestKeptOrd;
            lock (stateLock)
            {
                clearVersion = primaryRing.ClearVersion;
                int rawCount = primaryRing.CollectMatchingSlots(streamEpoch, startSample, endSampleExclusive, slots.AsSpan(0, maxSteps), out _, out _);
                for (int i = 0; i < rawCount; i++)
                {
                    float rms = primaryRing.GetStepRms(slots[i]);
                    if (float.IsFinite(rms) && rms >= policy.MinFrameRms)
                        slots[count++] = slots[i];
                }

                if (count < minSteps)
                    return false;

                oldestKeptOrd = primaryRing.GetStepOrdinal(slots[0]);
            }

            int hwLen = checked(count * dim);
            packedH = ArrayPool<float>.Shared.Rent(hwLen);
            packedW = ArrayPool<float>.Shared.Rent(hwLen);
            for (int i = 0; i < count; i++)
            {
                int slot = slots[i];
                primaryRing.GetStepH(slot).CopyTo(packedH.AsSpan(i * dim, dim));
                primaryRing.GetStepW(slot).CopyTo(packedW.AsSpan(i * dim, dim));
            }

            if (!primaryRing.AreSlotsIntact(clearVersion, oldestKeptOrd))
            {
                lock (stateLock)
                {
                    count = 0;
                    int rawCount = primaryRing.CollectMatchingSlots(streamEpoch, startSample, endSampleExclusive, slots.AsSpan(0, maxSteps), out _, out _);
                    for (int i = 0; i < rawCount; i++)
                    {
                        float rms = primaryRing.GetStepRms(slots[i]);
                        if (float.IsFinite(rms) && rms >= policy.MinFrameRms)
                            slots[count++] = slots[i];
                    }

                    if (count < minSteps)
                        return false;

                    int retryLen = checked(count * dim);
                    if (packedH.Length < retryLen)
                    {
                        ArrayPool<float>.Shared.Return(packedH);
                        packedH = null;
                        packedH = ArrayPool<float>.Shared.Rent(retryLen);
                    }

                    if (packedW.Length < retryLen)
                    {
                        ArrayPool<float>.Shared.Return(packedW);
                        packedW = null;
                        packedW = ArrayPool<float>.Shared.Rent(retryLen);
                    }

                    for (int i = 0; i < count; i++)
                    {
                        int slot = slots[i];
                        primaryRing.GetStepH(slot).CopyTo(packedH.AsSpan(i * dim, dim));
                        primaryRing.GetStepW(slot).CopyTo(packedW.AsSpan(i * dim, dim));
                    }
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

    private static void ComputeZeroOverlapHalfSplitLocked(
        StreamingFrameRing ring,
        int stepSupportSamples,
        ReadOnlySpan<int> keptSlots,
        out int h1Count,
        out int h2Start,
        out int h2Count)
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

    internal readonly record struct IntervalSelection(
        StreamingFrameRing ChosenRing,
        int[]? KeptSlots,
        int KeptCount,
        long ClearVersion,
        long OldestKeptOrd,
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
        public void ReturnSlots()
        {
            if (KeptSlots is not null)
                ArrayPool<int>.Shared.Return(KeptSlots);
        }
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