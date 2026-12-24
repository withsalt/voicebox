using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Per-segment quality gate for enrollment and confirmation. It evaluates each contiguous speech
/// run independently without splicing across silence gaps, excludes pre-speech wait from quality
/// ratios, and reuses the online window quality evaluator before reducing accepted windows to one
/// normalized segment embedding.
/// </summary>
internal sealed class SpeakerEnrollmentQualityEvaluator
{
    private const double MinNoiseFloorRmsForSnr = 1e-5;

    private readonly ISpeakerService _speaker;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly SpeakerWindowQualityEvaluator _windows;

    public SpeakerEnrollmentQualityEvaluator(ISpeakerService speaker, SpeakerEnrollmentOptions options)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _windows = new SpeakerWindowQualityEvaluator(options.MinimumRms, speaker.SampleRate, minSpeechRatio: 0.5, options.MaxClippingRatio, options.MaxDcOffset);
    }

    public SpeakerEnrollmentSegmentQuality SummarizeQuality(SpeakerEnrollmentSegmentCapture capture)
    {
        ArgumentNullException.ThrowIfNull(capture);
        EvaluateRuns(capture, out SpeakerEnrollmentSegmentQuality quality, out _);
        return quality;
    }

    public SpeakerEnrollmentSegmentEvaluation Evaluate(
        SpeakerEnrollmentSegmentCapture capture,
        SpeakerEnrollmentCondition condition,
        int segmentIndex,
        int requiredSpeechSamples)
    {
        ArgumentNullException.ThrowIfNull(capture);
        EvaluateRuns(capture, out SpeakerEnrollmentSegmentQuality quality, out bool allFinite);

        if (capture.VadSpeechSamples <= 0 || capture.TotalRunSamples <= 0)
            return new(SpeakerEnrollmentReasonCode.NoSpeechDetected, quality, null);
        if (!allFinite)
            return new(SpeakerEnrollmentReasonCode.InvalidEmbedding, quality, null);
        if (quality.ClippingRatio > _options.MaxClippingRatio)
            return new(SpeakerEnrollmentReasonCode.Clipping, quality, null);
        if (quality.DcOffset > _options.MaxDcOffset)
            return new(SpeakerEnrollmentReasonCode.DcOffset, quality, null);
        if (quality.Rms < _options.MinimumRms)
            return new(SpeakerEnrollmentReasonCode.LowEnergy, quality, null);
        if (condition != SpeakerEnrollmentCondition.DoubleTalk && IsTooNoisy(capture, quality.Rms))
            return new(SpeakerEnrollmentReasonCode.TooNoisy, quality, null);
        if (capture.VadSpeechSamples < requiredSpeechSamples || quality.SpeechRatio < _options.MinSpeechRatio)
            return new(SpeakerEnrollmentReasonCode.InsufficientSpeech, quality, null);
        if (condition == SpeakerEnrollmentCondition.DoubleTalk && quality.RenderActiveRatio < _options.MinRenderActiveRatio)
            return new(SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk, quality, null);

        bool allowShortRunFallback = requiredSpeechSamples < _speaker.StreamingWindowSamples;
        List<float[]> windowEmbeddings = ExtractWindowEmbeddings(capture.SpeechRuns, allowShortRunFallback, out int eligibleWindowCount);
        if (eligibleWindowCount == 0)
            return new(SpeakerEnrollmentReasonCode.InsufficientSpeech, quality, null);
        if (windowEmbeddings.Count == 0)
            return new(SpeakerEnrollmentReasonCode.InvalidEmbedding, quality, null);

        double withinMedian = windowEmbeddings.Count < 2 ? 1.0 : Median(PairwiseScores(windowEmbeddings));
        quality = quality with
        {
            EmbeddingWindowCount = windowEmbeddings.Count,
            WithinSegmentSimilarityMedian = withinMedian,
        };
        if (windowEmbeddings.Count >= 2 && (!double.IsFinite(withinMedian) || withinMedian < _options.MinWithinSegmentSimilarity))
            return new(SpeakerEnrollmentReasonCode.LowWithinSegmentConsistency, quality, null);

        float[] segmentEmbedding = SpeakerEmbeddingMath.NormalizedMean(windowEmbeddings);
        if (segmentEmbedding.Length == 0)
            return new(SpeakerEnrollmentReasonCode.InvalidEmbedding, quality, null);

        return new(
            SpeakerEnrollmentReasonCode.SegmentAccepted,
            quality,
            new SpeakerEnrollmentSegmentEmbedding(condition, segmentIndex, segmentEmbedding, windowEmbeddings.ToArray(), quality, capture.SpeechRuns));
    }

    /// <summary>Hop-aligned provider windows across contiguous speech runs without splicing across pauses.</summary>
    public List<float[]> ExtractWindowEmbeddings(IReadOnlyList<float[]> speechRuns, bool allowShortRunFallback, out int eligibleWindowCount)
    {
        int window = _speaker.StreamingWindowSamples;
        int hop = Math.Max(1, _speaker.StreamingHopSamples);
        var embeddings = new List<float[]>();
        eligibleWindowCount = 0;
        if (window <= 0)
            return embeddings;

        for (int r = 0; r < speechRuns.Count; r++)
        {
            ReadOnlySpan<float> run = speechRuns[r];
            if (run.IsEmpty)
                continue;
            if (run.Length < window)
            {
                if (allowShortRunFallback)
                {
                    SpeakerWindowQuality shortQuality = _windows.Evaluate(run);
                    if (_windows.IsEligible(in shortQuality))
                    {
                        eligibleWindowCount++;
                        TryAdd(embeddings, run);
                    }
                }
                continue;
            }

            for (int start = 0; start + window <= run.Length; start += hop)
            {
                ReadOnlySpan<float> slice = run.Slice(start, window);
                SpeakerWindowQuality sliceQuality = _windows.Evaluate(slice);
                if (_windows.IsEligible(in sliceQuality))
                {
                    eligibleWindowCount++;
                    TryAdd(embeddings, slice);
                }
            }
        }
        return embeddings;
    }

    private void EvaluateRuns(SpeakerEnrollmentSegmentCapture capture, out SpeakerEnrollmentSegmentQuality quality, out bool allFinite)
    {
        int totalSamples = 0;
        double totalEnergy = 0;
        double maxPeak = 0;
        double totalClipped = 0;
        double maxDcOffset = 0;
        int energySpeechSamples = 0;
        allFinite = true;

        for (int i = 0; i < capture.SpeechRuns.Count; i++)
        {
            float[] run = capture.SpeechRuns[i];
            if (run.Length == 0)
                continue;
            SpeakerWindowQuality runQuality = _windows.Evaluate(run);
            if (!runQuality.AllFinite)
            {
                allFinite = false;
                continue;
            }
            totalSamples += run.Length;
            totalEnergy += runQuality.Rms * runQuality.Rms * run.Length;
            if (runQuality.Peak > maxPeak)
                maxPeak = runQuality.Peak;
            totalClipped += runQuality.ClippingRatio * run.Length;
            if (runQuality.DcOffset > maxDcOffset)
                maxDcOffset = runQuality.DcOffset;
            energySpeechSamples += runQuality.SpeechSamples;
        }

        double rms = totalSamples > 0 && allFinite ? Math.Sqrt(totalEnergy / totalSamples) : 0;
        double clippingRatio = totalSamples > 0 && allFinite ? Math.Clamp(totalClipped / totalSamples, 0, 1) : 0;
        double activeSpeechRatio = totalSamples > 0 && allFinite ? Math.Clamp(energySpeechSamples / (double)totalSamples, 0, 1) : 0;
        double renderRatio = capture.VadSpeechSamples > 0
            ? Math.Clamp(capture.SpeechSamplesWithRender / (double)capture.VadSpeechSamples, 0, 1)
            : 0;
        quality = new SpeakerEnrollmentSegmentQuality(
            TimeSpan.FromSeconds(capture.VadSpeechSamples / (double)_speaker.SampleRate),
            rms,
            allFinite ? maxPeak : 0,
            clippingRatio,
            allFinite ? maxDcOffset : 0,
            activeSpeechRatio,
            renderRatio,
            0,
            0);
    }

    private bool IsTooNoisy(SpeakerEnrollmentSegmentCapture capture, double speechRms)
    {
        if (capture.NonSpeechFrameCount < _options.MinNoiseFloorFrames)
            return false;
        if (!double.IsFinite(capture.NoiseFloorRms) || capture.NoiseFloorRms <= MinNoiseFloorRmsForSnr)
            return false;
        double snrDb = 20.0 * Math.Log10(Math.Max(speechRms, 1e-9) / capture.NoiseFloorRms);
        return !double.IsFinite(snrDb) || snrDb < _options.MinCleanSnrDb;
    }

    private void TryAdd(List<float[]> embeddings, ReadOnlySpan<float> audio)
    {
        float[] embedding = _speaker.ExtractEmbedding(audio);
        if (embedding is null || embedding.Length != _speaker.EmbeddingSize)
            return;
        if (SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
            embeddings.Add(embedding);
    }

    public List<float> PairwiseScores(IReadOnlyList<float[]> embeddings)
    {
        var scores = new List<float>();
        for (int i = 0; i < embeddings.Count; i++)
        {
            for (int j = i + 1; j < embeddings.Count; j++)
                scores.Add(_speaker.CompareEmbeddings(embeddings[i], embeddings[j]));
        }
        return scores;
    }

    public static double Median(List<float> values)
    {
        if (values.Count == 0)
            return 0;
        var sorted = values.ToArray();
        Array.Sort(sorted);
        int middle = sorted.Length / 2;
        return sorted.Length % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) / 2.0 : sorted[middle];
    }
}
