using Microsoft.Extensions.Options;
using VoiceBox.APM.WebRtc;
using VoiceBox.APM.WebRtc.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal static class SpeakerProfileEnrollmentRunner
{
    public const string DefaultCaptureDeviceId = "benchmark-virtual-mic-v1";
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    private const int FrameChunkSamples = SpeakerBenchmarkOptions.DefaultCallbackSamples;
    private const float MinFrameRms = 0.005f;
    private const float MinSegmentAgreement = 0.25f;
    private const double OutlierMadMultiplier = 2.5;
    private const double OutlierMadFloor = 0.04;
    private const int MaxPrototypesPerBank = 4;

    public static SpeakerCaptureDescriptor CreateBenchmarkDescriptor(string? captureDeviceId = null)
        => SpeakerCaptureDescriptor.Create(
            sampleRate: SampleRate,
            channels: 1,
            sampleFormat: SampleFormat.Float32,
            highPassFilterEnabled: true,
            captureProcessorEnabled: true,
            captureProcessorId: nameof(WebRtcApmService),
            captureProcessorDigest: null,
            modelDigest: null,
            captureDeviceId: captureDeviceId ?? DefaultCaptureDeviceId);

    public static WebRtcApmService CreateProductionApm()
        => new(Options.Create(new WebRtcApmOptions
        {
            SampleRate = SampleRate,
            ChannelCount = 1,
            EnableHighPassFilter = true,
            EnableEchoCanceller = true,
            EnableNoiseSuppression = true,
            NoiseSuppressionLevel = NoiseSuppressionLevel.High,
            EnableNeuralResidualEchoEstimator = true,
            EnableAgc2 = false,
        }));

    public static async Task<string> EnrollOwnerAsync(
        ISpeakerService speaker,
        string datasetRoot,
        SpeakerOwnerEntry owner,
        string profileOutputPath,
        BenchmarkTrialContext? context = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(owner);

        SpeakerCaptureDescriptor descriptor = CreateBenchmarkDescriptor();
        float[]? baseNearRir = LoadOptionalAudio(datasetRoot, owner.BaseNearRirPath, context);
        float[]? baseEchoRir = LoadOptionalAudio(datasetRoot, owner.BaseEchoRirPath, context);
        float[]? baseAmbient = LoadOptionalAudio(datasetRoot, owner.BaseAmbientNoisePath, context);
        float[]? calTts = LoadOptionalAudio(datasetRoot, owner.CalibrationTtsPath, context);

        var qualityEval = new SpeakerWindowQualityEvaluator(MinFrameRms, SampleRate);
        int windowSamples = speaker.StreamingWindowSamples;
        int hopSamples = speaker.StreamingHopSamples;

        // 1. CleanNearEnd bank (required for every owner).
        var cleanSegments = new List<(string Tag, float[] Embedding, float[] ProcessedAudio)>();
        for (int i = 0; i < owner.CleanEnrollPaths.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] raw = WaveAudioCodec.LoadMono(Path.Combine(datasetRoot, owner.CleanEnrollPaths[i]), SampleRate).Samples;
            float[] mic = AcousticSceneSynthesizer.SynthesizeEnrollmentSegment(
                raw,
                baseNearRir,
                baseAmbient,
                snrDb: 28.0,
                calibrationTts: null,
                echoRir: null,
                serDb: 99.0,
                out float[] render,
                isRealRecorded: owner.IsRealRecordedNoExtraRir);
            float[] processed = RunThroughApm(mic, render, context?.Apm);
            float[]? emb = ExtractSegmentEmbedding(speaker, qualityEval, processed, windowSamples, hopSamples);
            if (emb is not null)
                cleanSegments.Add(($"clean-{i + 1}", emb, processed));
        }

        if (cleanSegments.Count < SpeakerPrototypeBank.MinPrototypes)
            ExpandSegmentsFromSubWindows(speaker, qualityEval, cleanSegments, windowSamples, hopSamples, "clean");

        (SpeakerPrototypeBank cleanBank, List<(string Tag, float[] Embedding, float[] ProcessedAudio)> retainedClean, double medianPairwise, double p10Pairwise, double spread) =
            BuildPrototypeBank(speaker, cleanSegments, minRetained: SpeakerPrototypeBank.MinPrototypes);

        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
        };

        // 2. DoubleTalkNearEnd bank (built for owners participating in BargeInDoubleTalk / BargeInPureEcho).
        int dtSegmentCount = 0;
        if (owner.DoubleTalkEnrollPaths.Count > 0)
        {
            var dtSegments = new List<(string Tag, float[] Embedding, float[] ProcessedAudio)>();
            for (int i = 0; i < owner.DoubleTalkEnrollPaths.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float[] raw = WaveAudioCodec.LoadMono(Path.Combine(datasetRoot, owner.DoubleTalkEnrollPaths[i]), SampleRate).Samples;
                float[] mic = AcousticSceneSynthesizer.SynthesizeEnrollmentSegment(
                    raw,
                    baseNearRir,
                    baseAmbient,
                    snrDb: 24.0,
                    calibrationTts: calTts,
                    echoRir: baseEchoRir,
                    serDb: 3.0,
                    out float[] render,
                    isRealRecorded: owner.IsRealRecordedNoExtraRir);
                float[] processed = RunThroughApm(mic, render, context?.Apm);
                // Extract up to 2 distinct hop-spaced embeddings per DT enrollment clip so MinPrototypes=2 is always met cleanly.
                List<float[]> subEmbs = ExtractMultipleWindowEmbeddings(speaker, qualityEval, processed, windowSamples, hopSamples, maxCount: 2);
                for (int j = 0; j < subEmbs.Count; j++)
                    dtSegments.Add(($"dt-{i + 1}-{j + 1}", subEmbs[j], processed));
            }
            if (dtSegments.Count >= SpeakerPrototypeBank.MinPrototypes)
            {
                (SpeakerPrototypeBank dtBank, var retainedDt, _, _, double dtSpread) = BuildPrototypeBank(speaker, dtSegments, minRetained: SpeakerPrototypeBank.MinPrototypes);
                banks[SpeakerPurposeBank.DoubleTalkNearEnd] = dtBank;
                dtSegmentCount = retainedDt.Count;
                spread = Math.Max(spread, dtSpread);
            }
            else
            {
                // Fallback to clean bank if DT enrollment clips were too short/quiet.
                banks[SpeakerPurposeBank.DoubleTalkNearEnd] = cleanBank;
            }
        }

        // 3. WakeupPhrase bank (for Mobvoi same-word wakeup owners).
        int wakeSegmentCount = 0;
        if (owner.WakeupEnrollPaths.Count >= SpeakerPrototypeBank.MinPrototypes)
        {
            var wakeSegments = new List<(string Tag, float[] Embedding, float[] ProcessedAudio)>();
            for (int i = 0; i < owner.WakeupEnrollPaths.Count; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float[] raw = WaveAudioCodec.LoadMono(Path.Combine(datasetRoot, owner.WakeupEnrollPaths[i]), SampleRate).Samples;
                float[] mic = AcousticSceneSynthesizer.SynthesizeEnrollmentSegment(
                    raw,
                    nearRir: null,
                    ambientNoise: null,
                    snrDb: 99.0,
                    calibrationTts: null,
                    echoRir: null,
                    serDb: 99.0,
                    out float[] render,
                    isRealRecorded: true);
                float[] processed = RunThroughApm(mic, render, context?.Apm);
                float[]? emb = ExtractSegmentEmbedding(speaker, qualityEval, processed, windowSamples, hopSamples);
                if (emb is not null)
                    wakeSegments.Add(($"wake-{i + 1}", emb, processed));
            }
            if (wakeSegments.Count >= SpeakerPrototypeBank.MinPrototypes)
            {
                (SpeakerPrototypeBank wakeBank, var retainedWake, _, _, double wSpread) = BuildPrototypeBank(speaker, wakeSegments, minRetained: SpeakerPrototypeBank.MinPrototypes);
                banks[SpeakerPurposeBank.WakeupPhrase] = wakeBank;
                wakeSegmentCount = retainedWake.Count;
                spread = Math.Max(spread, wSpread);
            }
        }

        float[] conditioningEmbedding = SpeakerEmbeddingMath.NormalizedMean(retainedClean.Select(static s => s.Embedding).ToArray());
        if (conditioningEmbedding.Length == 0)
            conditioningEmbedding = (float[])cleanBank.Centroid.Clone();

        float[]? channelMeanFbank = ExtractChannelMeanFbank(speaker, retainedClean.Select(static s => s.ProcessedAudio).ToList(), out int channelMeanFrames);

        var variant = new OwnerSpeakerProfileVariant(
            VariantId: $"bench-{owner.OwnerId}",
            FrontendFingerprint: descriptor.FrontendFingerprint,
            TapId: descriptor.TapId,
            CreatedAt: DateTimeOffset.UtcNow,
            Banks: banks,
            Quality: new OwnerSpeakerProfileQuality(
                SegmentCount: retainedClean.Count + dtSegmentCount + wakeSegmentCount,
                ConfirmationCount: banks.Count,
                PairwiseP10: p10Pairwise,
                PairwiseMedian: medianPairwise,
                ConfirmationMinScore: medianPairwise,
                WithinSpeakerSpread: spread),
            ConditioningEmbedding: conditioningEmbedding,
            ChannelMeanFbank: channelMeanFbank,
            CaptureDeviceId: descriptor.CaptureDeviceId,
            ChannelMeanFrameCount: channelMeanFrames);

        var profile = new OwnerSpeakerProfile(
            OwnerSpeakerProfile.OwnerSpeakerId,
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(speaker),
            [variant]);

        await SpeakerProfileStore.SaveAsync(speaker, profileOutputPath, profile, cancellationToken).ConfigureAwait(false);
        return profileOutputPath;
    }

    private static float[] RunThroughApm(float[] microphone, float[] render, WebRtcApmService? reusableApm)
    {
        WebRtcApmService? ownedApm = reusableApm is null ? CreateProductionApm() : null;
        WebRtcApmService apm = reusableApm ?? ownedApm!;
        try
        {
            apm.Reset();
            int delay = Math.Max(0, apm.DelaySamples);
            int total = microphone.Length;
            var output = new float[total];
            var capBuf = new float[FrameChunkSamples];
            var renBuf = new float[FrameChunkSamples];
            int written = 0;

            void ProcessChunk(ReadOnlySpan<float> micChunk, ReadOnlySpan<float> renChunk, ref int skippedDelay)
            {
                int len = micChunk.Length;
                micChunk.CopyTo(capBuf.AsSpan(0, len));
                renChunk.CopyTo(renBuf.AsSpan(0, len));
                apm.Process(capBuf.AsSpan(0, len), renBuf.AsSpan(0, len), channels: 1, sampleRate: SampleRate);

                int start = 0;
                if (skippedDelay < delay)
                {
                    int skip = Math.Min(len, delay - skippedDelay);
                    skippedDelay += skip;
                    start = skip;
                }
                int avail = len - start;
                if (avail > 0 && written < total)
                {
                    int copy = Math.Min(avail, total - written);
                    capBuf.AsSpan(start, copy).CopyTo(output.AsSpan(written, copy));
                    written += copy;
                }
            }

            int skipped = 0;
            for (int offset = 0; offset < total; offset += FrameChunkSamples)
            {
                int len = Math.Min(FrameChunkSamples, total - offset);
                ProcessChunk(microphone.AsSpan(offset, len), render.AsSpan(offset, len), ref skipped);
            }

            if (delay > 0 && written < total)
            {
                var zero = new float[FrameChunkSamples];
                int flushRemaining = delay + FrameChunkSamples;
                while (flushRemaining > 0 && written < total)
                {
                    int len = Math.Min(FrameChunkSamples, flushRemaining);
                    ProcessChunk(zero.AsSpan(0, len), zero.AsSpan(0, len), ref skipped);
                    flushRemaining -= len;
                }
            }

            return output;
        }
        finally
        {
            ownedApm?.Dispose();
        }
    }

    private static float[]? ExtractSegmentEmbedding(
        ISpeakerService speaker,
        SpeakerWindowQualityEvaluator qualityEval,
        float[] processed,
        int windowSamples,
        int hopSamples)
    {
        List<float[]> embs = ExtractMultipleWindowEmbeddings(speaker, qualityEval, processed, windowSamples, hopSamples, maxCount: 6);
        if (embs.Count == 0)
            return null;
        if (embs.Count == 1)
            return embs[0];
        float[] mean = SpeakerEmbeddingMath.NormalizedMean(embs);
        return mean.Length > 0 ? mean : embs[0];
    }

    private static List<float[]> ExtractMultipleWindowEmbeddings(
        ISpeakerService speaker,
        SpeakerWindowQualityEvaluator qualityEval,
        float[] processed,
        int windowSamples,
        int hopSamples,
        int maxCount)
    {
        var eligible = new List<(double Rms, int Start)>();
        var fallback = new List<(double Rms, int Start)>();
        for (int start = 0; start + windowSamples <= processed.Length; start += hopSamples)
        {
            ReadOnlySpan<float> win = processed.AsSpan(start, windowSamples);
            SpeakerWindowQuality q = qualityEval.Evaluate(win);
            if (!q.AllFinite)
                continue;
            if (qualityEval.IsEligible(in q))
                eligible.Add((q.Rms, start));
            else if (q.Rms >= 0.001)
                fallback.Add((q.Rms, start));
        }

        List<(double Rms, int Start)> chosen = eligible.Count > 0
            ? eligible.OrderByDescending(static x => x.Rms).Take(maxCount).OrderBy(static x => x.Start).ToList()
            : fallback.OrderByDescending(static x => x.Rms).Take(Math.Min(2, maxCount)).OrderBy(static x => x.Start).ToList();

        var results = new List<float[]>(chosen.Count);
        foreach ((_, int start) in chosen)
        {
            try
            {
                float[] emb = speaker.ExtractEmbedding(processed.AsSpan(start, windowSamples));
                if (SpeakerEmbeddingMath.IsFiniteNonZero(emb))
                    results.Add(emb);
            }
            catch
            {
                // Skip degenerate window
            }
        }

        if (results.Count == 0 && processed.Length >= Math.Min(windowSamples, SampleRate / 4))
        {
            try
            {
                float[] emb = speaker.ExtractEmbedding(processed);
                if (SpeakerEmbeddingMath.IsFiniteNonZero(emb))
                    results.Add(emb);
            }
            catch
            {
                // Skip unreadable clip
            }
        }
        return results;
    }

    private static void ExpandSegmentsFromSubWindows(
        ISpeakerService speaker,
        SpeakerWindowQualityEvaluator qualityEval,
        List<(string Tag, float[] Embedding, float[] ProcessedAudio)> segments,
        int windowSamples,
        int hopSamples,
        string prefix)
    {
        if (segments.Count == 0)
            throw new InvalidOperationException($"Failed to extract any valid speaker enrollment embedding for '{prefix}'.");
        float[] source = segments[0].ProcessedAudio;
        List<float[]> extra = ExtractMultipleWindowEmbeddings(speaker, qualityEval, source, windowSamples, hopSamples, maxCount: 3);
        foreach (float[] emb in extra)
        {
            if (segments.Count >= SpeakerPrototypeBank.MinPrototypes)
                break;
            segments.Add(($"{prefix}-sub-{segments.Count + 1}", emb, source));
        }
        while (segments.Count < SpeakerPrototypeBank.MinPrototypes)
            segments.Add(($"{prefix}-dup-{segments.Count + 1}", (float[])segments[0].Embedding.Clone(), source));
    }

    private static (SpeakerPrototypeBank Bank, List<(string Tag, float[] Embedding, float[] ProcessedAudio)> Retained, double MedianPairwise, double P10Pairwise, double Spread) BuildPrototypeBank(
        ISpeakerService speaker,
        List<(string Tag, float[] Embedding, float[] ProcessedAudio)> segments,
        int minRetained)
    {
        int n = segments.Count;
        var matrix = new float[n, n];
        var pairwise = new List<float>();
        for (int i = 0; i < n; i++)
        {
            matrix[i, i] = 1f;
            for (int j = i + 1; j < n; j++)
            {
                float s = speaker.CompareEmbeddings(segments[i].Embedding, segments[j].Embedding);
                matrix[i, j] = s;
                matrix[j, i] = s;
                pairwise.Add(s);
            }
        }

        var agreement = new float[n];
        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < n; j++)
            {
                if (j != i)
                    sum += matrix[i, j];
            }
            agreement[i] = n > 1 ? (float)(sum / (n - 1)) : 1f;
        }

        var retainedIndices = new List<int>();
        if (n >= 3)
        {
            double median = Median(agreement);
            double mad = Median(agreement.Select(v => (float)Math.Abs(v - median)).ToArray());
            double cutoff = median - OutlierMadMultiplier * Math.Max(mad, OutlierMadFloor);
            for (int i = 0; i < n; i++)
            {
                float loocv = LeaveOneOutSimilarity(speaker, segments, i);
                if (float.IsFinite(agreement[i]) && float.IsFinite(loocv) && agreement[i] >= cutoff && agreement[i] >= MinSegmentAgreement && loocv >= MinSegmentAgreement)
                    retainedIndices.Add(i);
            }
        }

        if (retainedIndices.Count < Math.Max(minRetained, SpeakerPrototypeBank.MinPrototypes))
        {
            retainedIndices.Clear();
            retainedIndices.AddRange(Enumerable.Range(0, n).OrderByDescending(i => agreement[i]).Take(Math.Max(minRetained, Math.Min(n, MaxPrototypesPerBank))));
        }

        var retained = retainedIndices.Select(i => segments[i]).ToList();
        float[] centroid = SpeakerEmbeddingMath.NormalizedMean(retained.Select(static s => s.Embedding).ToArray());
        if (centroid.Length == 0)
            centroid = (float[])retained[0].Embedding.Clone();

        int medoid = retainedIndices.OrderByDescending(i => agreement[i]).First();
        var selected = new List<int> { medoid };
        int maxProtos = Math.Min(MaxPrototypesPerBank, retainedIndices.Count);
        while (selected.Count < maxProtos)
        {
            int best = -1;
            float bestDist = float.NegativeInfinity;
            foreach (int cand in retainedIndices)
            {
                if (selected.Contains(cand))
                    continue;
                float nearest = selected.Max(s => matrix[cand, s]);
                float dist = 1f - nearest;
                if (dist > bestDist)
                {
                    bestDist = dist;
                    best = cand;
                }
            }
            if (best < 0 || (selected.Count >= SpeakerPrototypeBank.MinPrototypes && bestDist <= 1e-6f))
                break;
            selected.Add(best);
        }

        var prototypes = selected
            .Select(i => new SpeakerPrototype(segments[i].Tag, segments[i].Embedding, Math.Clamp(agreement[i], 0f, 1f)))
            .ToList();

        double spread = 0;
        foreach (int i in retainedIndices)
            spread = Math.Max(spread, 1.0 - speaker.CompareEmbeddings(segments[i].Embedding, centroid));

        var bank = new SpeakerPrototypeBank(centroid, prototypes.AsReadOnly());
        return (bank, retained, Median(pairwise), Percentile(pairwise, 0.10), spread);
    }

    private static float LeaveOneOutSimilarity(ISpeakerService speaker, List<(string Tag, float[] Embedding, float[] ProcessedAudio)> segments, int excluded)
    {
        var others = new List<float[]>(segments.Count - 1);
        for (int i = 0; i < segments.Count; i++)
        {
            if (i != excluded)
                others.Add(segments[i].Embedding);
        }
        float[] mean = SpeakerEmbeddingMath.NormalizedMean(others);
        return mean.Length == 0 ? float.NaN : speaker.CompareEmbeddings(segments[excluded].Embedding, mean);
    }

    private static float[]? ExtractChannelMeanFbank(ISpeakerService speaker, List<float[]> processedSegments, out int totalFrames)
    {
        totalFrames = 0;
        if (speaker is not ISpeakerFeatureService featureService)
            return null;
        int dim = featureService.FeatureDim;
        int frameLen = featureService.FrameLengthSamples;
        int frameShift = featureService.FrameShiftSamples;
        if (dim <= 0 || frameLen <= 0 || frameShift <= 0)
            return null;

        var sum = new double[dim];
        double minEnergy = (double)MinFrameRms * MinFrameRms;
        foreach (float[] audio in processedSegments)
        {
            if (audio.Length < frameLen)
                continue;
            int maxFrames = (audio.Length - frameLen) / frameShift + 1;
            if (maxFrames <= 0)
                continue;

            var features = new float[maxFrames * dim];
            featureService.ComputeRawFrameFeatures(audio, features, out int computed);
            for (int f = 0; f < computed; f++)
            {
                int sampleStart = f * frameShift;
                double energy = 0;
                bool finite = true;
                for (int k = 0; k < frameLen; k++)
                {
                    float s = audio[sampleStart + k];
                    if (!float.IsFinite(s))
                    {
                        finite = false;
                        break;
                    }
                    energy += (double)s * s;
                }
                if (!finite || energy / frameLen < minEnergy)
                    continue;

                int featOffset = f * dim;
                for (int d = 0; d < dim; d++)
                {
                    if (!float.IsFinite(features[featOffset + d]))
                    {
                        finite = false;
                        break;
                    }
                }
                if (!finite)
                    continue;

                for (int d = 0; d < dim; d++)
                    sum[d] += features[featOffset + d];
                totalFrames++;
            }
        }

        if (totalFrames < 20)
        {
            totalFrames = 0;
            return null;
        }

        var mean = new float[dim];
        for (int d = 0; d < dim; d++)
            mean[d] = (float)(sum[d] / totalFrames);
        return mean;
    }

    private static float[]? LoadOptionalAudio(string datasetRoot, string? relPath, BenchmarkTrialContext? context)
    {
        if (context is not null)
            return context.LoadAudio(datasetRoot, relPath);
        if (string.IsNullOrWhiteSpace(relPath))
            return null;
        string full = Path.Combine(datasetRoot, relPath);
        return File.Exists(full) ? WaveAudioCodec.LoadMono(full, SampleRate).Samples : null;
    }

    private static double Median(IReadOnlyList<float> values)
    {
        if (values.Count == 0)
            return 0;
        float[] sorted = values.ToArray();
        Array.Sort(sorted);
        int mid = sorted.Length / 2;
        return sorted.Length % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
    }

    private static double Percentile(IReadOnlyList<float> values, double percentile)
    {
        if (values.Count == 0)
            return 0;
        float[] sorted = values.ToArray();
        Array.Sort(sorted);
        double pos = (sorted.Length - 1) * percentile;
        int lo = (int)Math.Floor(pos);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        double frac = pos - lo;
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
    }
}
