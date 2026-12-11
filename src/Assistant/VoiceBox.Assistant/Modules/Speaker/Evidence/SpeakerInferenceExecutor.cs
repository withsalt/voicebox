using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Single-worker execution backend for speaker embedding jobs (raw hop windows, speech/near-end
/// compacted segments, and background TTS competitor prototypes). Holds no queue or thread state.
/// </summary>
internal sealed class SpeakerInferenceExecutor
{
    private readonly ISpeakerService _speaker;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerWindowQualityEvaluator _quality;
    private readonly SpeakerVerificationPolicy _policy;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly ILogger _logger;
    private readonly SpeakerVerificationDiagnostics? _diagnostics;

    public SpeakerInferenceExecutor(
        ISpeakerService speaker,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerWindowQualityEvaluator quality,
        SpeakerVerificationPolicy policy,
        SpeakerCompetitorBank competitors,
        ILogger logger,
        SpeakerVerificationDiagnostics? diagnostics = null)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _quality = quality ?? throw new ArgumentNullException(nameof(quality));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _diagnostics = diagnostics;
    }

    public void ExecuteCompetitorJob(in SpeakerInferenceJob job)
    {
        if (job.ExternalAudio is not { Length: > 0 } audio)
            return;

        try
        {
            SpeakerWindowQuality quality = _quality.Evaluate(audio);
            if (!quality.AllFinite || quality.Rms < _policy.Scoring.RenderActiveRms)
                return;

            float[] embedding = _speaker.ExtractEmbedding(audio);
            if (embedding is null || embedding.Length != _speaker.EmbeddingSize || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
                return;
            if (_competitors.ObservePrototype(embedding))
                _cache.Pulse();
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "TTS competitor embedding extraction failed on epoch={Epoch}.", job.StreamEpoch);
        }
    }

    public SpeakerWindowEvidence ExecuteJob(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
    {
        embeddingTicks = 0;
        if (job.Mode is SpeakerInferenceMode.CompactedClean or SpeakerInferenceMode.CompactedNearEnd)
            return ExecuteCompactedJob(in job, scratch, out embeddingTicks);

        int length = checked((int)(job.EndSampleExclusive - job.StartSample));
        if (length <= 0 || length > scratch.Length)
            return Failed(in job, SpeakerVerificationReason.CandidateRangeInvalid);

        Span<float> audio = scratch.AsSpan(0, length);
        if (!_timeline.TrySnapshot(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, audio, out SpeakerTimelineFailure failure))
        {
            _diagnostics?.RecordTimelineFailure(failure);
            return Failed(in job, SpeakerInferenceScheduler.MapTimelineFailure(failure));
        }

        SpeakerWindowQuality quality = _quality.Evaluate(audio);
        SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in quality);
        if (ineligibilityReason != SpeakerVerificationReason.None)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Ineligible, ineligibilityReason, quality, job.Mode);
        }

        SpeakerCompactedAudioStats stats = _timeline.MeasureWindowStats(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, _policy.Scoring.RenderActiveRms, in quality);
        return ExtractEmbedding(in job, audio, in quality, in stats, out embeddingTicks);
    }

    public SpeakerWindowEvidence CreateUnexpectedFailureEvidence(in SpeakerInferenceJob job, Exception exception)
    {
        _logger.LogError(exception, "Unexpected failure in speaker inference job [{Start},{End}) mode={Mode}.", job.StartSample, job.EndSampleExclusive, job.Mode);
        return Failed(in job, SpeakerVerificationReason.ProviderError);
    }

    public void LogCompletedJob(in SpeakerInferenceJob job, long enqueuedAt, SpeakerWindowEvidence evidence, int queueDepth, double queueWaitMs, long embeddingTicks, long started, long completedAt)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
            return;

        if (!job.IsPrefetch)
        {
            if (evidence.Kind == SpeakerWindowEvidenceKind.Ineligible)
            {
                _logger.LogDebug(
                    "Speaker inference completed: candidate={CandidateId}, epoch={Epoch}, range=[{Start},{End}), mode={Mode}, kind={Kind}, "
                    + "reason={Reason}, rms={Rms:F4}, speechRatio={SpeechRatio:F2}, clip={ClippingRatio:F4}, dc={DcOffset:F4}, "
                    + "queueDepth={QueueDepth}, queueWaitMs={QueueWaitMs:F1}, embeddingMs={EmbeddingMs:F1}, jobMs={JobMs:F1}, totalMs={TotalMs:F1}.",
                    job.CandidateId.Value,
                    job.StreamEpoch,
                    job.StartSample,
                    job.EndSampleExclusive,
                    job.Mode,
                    evidence.Kind,
                    evidence.Reason,
                    evidence.Quality.Rms,
                    evidence.Quality.SpeechRatio,
                    evidence.Quality.ClippingRatio,
                    evidence.Quality.DcOffset,
                    queueDepth,
                    queueWaitMs,
                    embeddingTicks * 1000d / Stopwatch.Frequency,
                    Stopwatch.GetElapsedTime(started, completedAt).TotalMilliseconds,
                    Stopwatch.GetElapsedTime(enqueuedAt, completedAt).TotalMilliseconds);
            }
            else
            {
                _logger.LogDebug(
                    "Speaker inference completed: candidate={CandidateId}, epoch={Epoch}, range=[{Start},{End}), mode={Mode}, kind={Kind}, "
                    + "compactedSamples={CompactedSamples}, echoMasked={EchoMasked}, queueDepth={QueueDepth}, queueWaitMs={QueueWaitMs:F1}, "
                    + "embeddingMs={EmbeddingMs:F1}, jobMs={JobMs:F1}, totalMs={TotalMs:F1}.",
                    job.CandidateId.Value,
                    job.StreamEpoch,
                    job.StartSample,
                    job.EndSampleExclusive,
                    job.Mode,
                    evidence.Kind,
                    evidence.CompactedStats.CompactedSamples,
                    evidence.CompactedStats.EchoMaskedSamples,
                    queueDepth,
                    queueWaitMs,
                    embeddingTicks * 1000d / Stopwatch.Frequency,
                    Stopwatch.GetElapsedTime(started, completedAt).TotalMilliseconds,
                    Stopwatch.GetElapsedTime(enqueuedAt, completedAt).TotalMilliseconds);
            }
        }
        else if (evidence.Kind == SpeakerWindowEvidenceKind.Ineligible &&
                 evidence.Reason is SpeakerVerificationReason.Clipping or SpeakerVerificationReason.DcOffset or SpeakerVerificationReason.InvalidEmbedding)
        {
            _logger.LogDebug(
                "Speaker prefetch window rejected: epoch={Epoch}, range=[{Start},{End}), reason={Reason}, rms={Rms:F4}, speechRatio={SpeechRatio:F2}, clip={ClippingRatio:F4}, dc={DcOffset:F4}.",
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                evidence.Reason,
                evidence.Quality.Rms,
                evidence.Quality.SpeechRatio,
                evidence.Quality.ClippingRatio,
                evidence.Quality.DcOffset);
        }
    }

    private SpeakerWindowEvidence ExecuteCompactedJob(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
    {
        embeddingTicks = 0;
        int maxSamples = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, scratch.Length);
        bool useNearEndMask = job.Mode == SpeakerInferenceMode.CompactedNearEnd;
        if (!_timeline.TryCompactSpeech(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            _policy.MinFrameRms,
            useNearEndMask,
            _policy.Scoring.NearEndMaskMinProbability,
            _policy.Scoring.RenderActiveRms,
            maxSamples,
            scratch,
            out SpeakerCompactedAudioStats stats,
            out SpeakerTimelineFailure failure))
        {
            _diagnostics?.RecordTimelineFailure(failure);
            return Failed(in job, SpeakerInferenceScheduler.MapTimelineFailure(failure));
        }

        int minSamples = Math.Max(400, Math.Min(_policy.Scoring.MinCompactedSpeechSamples, _policy.WindowSamples));
        if (stats.CompactedSamples < minSamples)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Ineligible, SpeakerVerificationReason.InsufficientSpeech, stats.Quality, job.Mode, compactedStats: stats);
        }

        SpeakerWindowQuality quality = stats.Quality;
        SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in quality);
        if (ineligibilityReason != SpeakerVerificationReason.None)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Ineligible, ineligibilityReason, quality, job.Mode, compactedStats: stats);
        }

        return ExtractEmbedding(in job, scratch.AsSpan(0, stats.CompactedSamples), in quality, in stats, out embeddingTicks);
    }

    private SpeakerWindowEvidence ExtractEmbedding(in SpeakerInferenceJob job, ReadOnlySpan<float> audio, in SpeakerWindowQuality quality, in SpeakerCompactedAudioStats stats, out long embeddingTicks)
    {
        embeddingTicks = 0;
        float[] embedding;
        long embeddingStarted = Stopwatch.GetTimestamp();
        try
        {
            embedding = _speaker.ExtractEmbedding(audio);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Speaker embedding extraction failed for window [{Start},{End}) mode={Mode}.", job.StartSample, job.EndSampleExclusive, job.Mode);
            return Failed(in job, SpeakerVerificationReason.ProviderError, quality, stats);
        }
        finally
        {
            embeddingTicks = Stopwatch.GetTimestamp() - embeddingStarted;
        }

        if (embedding is null || embedding.Length != _speaker.EmbeddingSize || !SpeakerEmbeddingMath.TryNormalizeInPlace(embedding))
            return Failed(in job, SpeakerVerificationReason.InvalidEmbedding, quality, stats);

        return new SpeakerWindowEvidence(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Scored, SpeakerVerificationReason.None, quality, job.Mode, embedding, stats);
    }

    private static SpeakerWindowEvidence Failed(in SpeakerInferenceJob job, SpeakerVerificationReason reason, SpeakerWindowQuality quality = default, SpeakerCompactedAudioStats stats = default)
        => new(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Failed, reason, quality, job.Mode, compactedStats: stats);
}
