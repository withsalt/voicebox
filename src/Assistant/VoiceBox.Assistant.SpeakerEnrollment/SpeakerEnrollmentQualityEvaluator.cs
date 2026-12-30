using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Per-segment quality gate for enrollment and confirmation. Evaluates each contiguous speech run
/// independently without splicing across silence gaps, extracts causal utterance embeddings and
/// non-overlapping sub-segment consistency slices, and reduces accepted embeddings to one unit vector.
/// </summary>
internal sealed class SpeakerEnrollmentQualityEvaluator
{
    private const double MinNoiseFloorRmsForSnr = 1e-5;
    private const int MinRunMs = 240;
    private const int HalfSplitMinMs = 600;

    private readonly ISpeakerService _speaker;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly SpeakerWindowQualityEvaluator _windows;

    public SpeakerEnrollmentQualityEvaluator(ISpeakerService speaker, SpeakerEnrollmentOptions options)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _windows = new SpeakerWindowQualityEvaluator(
            options.MinRms,
            speaker.SampleRate,
            minSpeechRatio: 0.5,
            options.MaxClippingRatio,
            options.MaxDcOffset);
    }

    public SpeakerEnrollmentSegmentQuality SummarizeQuality(SpeakerEnrollmentSegmentCollector.Capture capture)
    {
        ArgumentNullException.ThrowIfNull(capture);
        EvaluateRuns(capture, out SpeakerEnrollmentSegmentQuality quality, out _);
        return quality;
    }

    public SpeakerEnrollmentCaptureSession.SegmentEvaluation Evaluate(
        SpeakerEnrollmentSegmentCollector.Capture capture,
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
        if (quality.Rms < _options.MinRms)
            return new(SpeakerEnrollmentReasonCode.LowEnergy, quality, null);
        if (condition != SpeakerEnrollmentCondition.DoubleTalk && IsTooNoisy(capture, quality.Rms))
            return new(SpeakerEnrollmentReasonCode.TooNoisy, quality, null);
        if (capture.VadSpeechSamples < requiredSpeechSamples || quality.SpeechRatio < _options.MinSpeechRatio)
            return new(SpeakerEnrollmentReasonCode.InsufficientSpeech, quality, null);
        if (condition == SpeakerEnrollmentCondition.DoubleTalk && quality.RenderActiveRatio < _options.MinRenderActiveRatio)
            return new(SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk, quality, null);

        List<float[]> consistencyEmbeddings = ExtractConsistencyEmbeddings(capture.SpeechRuns, out List<float[]> runEmbeddings, out int eligibleCount);
        if (eligibleCount == 0)
            return new(SpeakerEnrollmentReasonCode.InsufficientSpeech, quality, null);
        if (runEmbeddings.Count == 0)
            return new(SpeakerEnrollmentReasonCode.InvalidEmbedding, quality, null);

        double withinMedian = consistencyEmbeddings.Count < 2 ? 1.0 : Median(PairwiseScores(consistencyEmbeddings));
        quality = quality with
        {
            EmbeddingWindowCount = consistencyEmbeddings.Count,
            WithinSegmentSimilarityMedian = withinMedian,
        };
        if (consistencyEmbeddings.Count >= 2 && (!double.IsFinite(withinMedian) || withinMedian < _options.MinWithinSegmentSimilarity))
            return new(SpeakerEnrollmentReasonCode.LowWithinSegmentConsistency, quality, null);

        float[] segmentEmbedding = runEmbeddings.Count == 1 ? runEmbeddings[0] : SpeakerEmbeddingMath.NormalizedMean(runEmbeddings);
        if (segmentEmbedding.Length == 0)
            return new(SpeakerEnrollmentReasonCode.InvalidEmbedding, quality, null);

        return new(
            SpeakerEnrollmentReasonCode.SegmentAccepted,
            quality,
            new SpeakerProfileBuilder.SegmentEmbedding(condition, segmentIndex, segmentEmbedding, quality, capture.SpeechRuns));
    }

    private List<float[]> ExtractConsistencyEmbeddings(IReadOnlyList<float[]> speechRuns, out List<float[]> runEmbeddings, out int eligibleCount)
    {
        int minRunSamples = checked((int)((long)_speaker.SampleRate * MinRunMs / 1000));
        int halfSplitMinSamples = checked((int)((long)_speaker.SampleRate * HalfSplitMinMs / 1000));
        runEmbeddings = [];
        var consistency = new List<float[]>();
        eligibleCount = 0;

        for (int r = 0; r < speechRuns.Count; r++)
        {
            ReadOnlySpan<float> run = speechRuns[r];
            if (run.Length < minRunSamples)
                continue;

            SpeakerWindowQuality q = _windows.Evaluate(run);
            if (!_windows.IsEligible(in q))
                continue;

            eligibleCount++;
            float[]? full = TryExtract(run);
            if (full is null)
                continue;
            runEmbeddings.Add(full);

            if (run.Length >= halfSplitMinSamples)
            {
                int mid = run.Length / 2;
                float[]? firstHalf = TryExtract(run.Slice(0, mid));
                float[]? secondHalf = TryExtract(run.Slice(mid));
                if (firstHalf is not null && secondHalf is not null)
                {
                    consistency.Add(firstHalf);
                    consistency.Add(secondHalf);
                    continue;
                }
            }

            consistency.Add(full);
        }

        return consistency;
    }

    private float[]? TryExtract(ReadOnlySpan<float> audio)
    {
        if (_speaker is not IStreamingSpeakerService encoder)
            throw new NotSupportedException($"SpeakerEnrollment requires an IStreamingSpeakerService implementation, got '{_speaker.GetType().Name}'.");
        float[] embedding = encoder.ExtractUtteranceEmbedding(audio);
        if (embedding is null || embedding.Length != _speaker.EmbeddingDimension)
            return null;
        return SpeakerEmbeddingMath.TryNormalizeInPlace(embedding) ? embedding : null;
    }

    private void EvaluateRuns(SpeakerEnrollmentSegmentCollector.Capture capture, out SpeakerEnrollmentSegmentQuality quality, out bool allFinite)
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
        double renderRatio = capture.VadSpeechSamples > 0 ? Math.Clamp(capture.SpeechSamplesWithRender / (double)capture.VadSpeechSamples, 0, 1) : 0;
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

    private bool IsTooNoisy(SpeakerEnrollmentSegmentCollector.Capture capture, double speechRms)
    {
        if (capture.NonSpeechFrameCount < _options.MinNoiseFloorFrames)
            return false;
        if (!double.IsFinite(capture.NoiseFloorRms) || capture.NoiseFloorRms <= MinNoiseFloorRmsForSnr)
            return false;
        double snrDb = 20.0 * Math.Log10(Math.Max(speechRms, 1e-9) / capture.NoiseFloorRms);
        return !double.IsFinite(snrDb) || snrDb < _options.MinCleanSnrDb;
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
