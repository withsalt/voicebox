using Microsoft.Extensions.Logging;
using System.Buffers;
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
/// compacted segments, and background TTS render/echo competitor prototypes). When the speaker
/// provider implements <see cref="ISpeakerFeatureService"/>, caches 10ms raw FBank frames
/// incrementally, performs click-free feature-space compaction, and applies Shrinkage CMN for
/// short utterances using a running clean-speech channel mean.
/// </summary>
internal sealed class SpeakerInferenceExecutor
{
    private const float MinLinearAecCoverageRatio = 0.70f;

    private readonly ISpeakerService _speaker;
    private readonly ISpeakerFeatureService? _featureService;
    private readonly SpeakerFeatureCache? _featureCache;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerWindowQualityEvaluator _quality;
    private readonly SpeakerVerificationPolicy _policy;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly ILogger _logger;
    private readonly SpeakerVerificationDiagnostics? _diagnostics;
    private readonly SpeakerAsNormCohort _asNormCohort;
    private readonly float _cmnShrinkageReferenceFrames;

    public SpeakerInferenceExecutor(
        ISpeakerService speaker,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerWindowQualityEvaluator quality,
        SpeakerVerificationPolicy policy,
        SpeakerCompetitorBank competitors,
        SpeakerAsNormCohort asNormCohort,
        ILogger logger,
        SpeakerVerificationDiagnostics? diagnostics = null,
        float[]? enrolledChannelMeanPrior = null,
        float enrolledChannelMeanWeightFrames = 0f)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _quality = quality ?? throw new ArgumentNullException(nameof(quality));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _asNormCohort = asNormCohort ?? throw new ArgumentNullException(nameof(asNormCohort));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _diagnostics = diagnostics;
        if (speaker is ISpeakerFeatureService featureService &&
            featureService.FeatureDim > 0 &&
            featureService.FrameShiftSamples == Math.Max(1, policy.SampleRate / 100))
        {
            _featureService = featureService;
            _featureCache = new SpeakerFeatureCache(
                featureService,
                timeline.Capacity,
                enrolledChannelMeanPrior is not null ? enrolledChannelMeanPrior.AsSpan() : ReadOnlySpan<float>.Empty,
                enrolledChannelMeanWeightFrames);
            _cmnShrinkageReferenceFrames = policy.Scoring.CmnShrinkageReferenceSeconds * policy.SampleRate / featureService.FrameShiftSamples;
        }
    }

    public bool HasEnrolledChannelMeanPrior => _featureCache?.HasEnrolledPrior ?? false;

    public void ResetFeatureState() => _featureCache?.Reset();

    public void ExecuteCompetitorJob(in SpeakerInferenceJob job, float[] scratch)
    {
        if (job.Mode == SpeakerInferenceMode.CompetitorEcho)
        {
            ExecuteEchoCompetitorJob(in job, scratch);
            return;
        }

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
            if (_competitors.ObservePrototype(embedding, isAcousticEcho: false))
                _cache.Pulse();
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "TTS render competitor embedding extraction failed on epoch={Epoch}.", job.StreamEpoch);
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
        bool preferLinearAec = job.Mode == SpeakerInferenceMode.RawLinearAec
            || job.Priority is SpeakerInferencePriority.BargeInCommandCandidate or SpeakerInferencePriority.BargeInPrefetch;
        if (preferLinearAec &&
            _timeline.TrySnapshotLinearAec(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, audio, MinLinearAecCoverageRatio, out bool usedLinearAec, out _) &&
            usedLinearAec)
        {
            SpeakerWindowQuality linearQuality = _quality.Evaluate(audio);
            SpeakerVerificationReason linearIneligible = _quality.ClassifyIneligibility(in linearQuality);
            if (linearIneligible != SpeakerVerificationReason.None)
            {
                _diagnostics?.RecordQualityRejected();
                return new SpeakerWindowEvidence(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Ineligible, linearIneligible, linearQuality, job.Mode);
            }

            SpeakerCompactedAudioStats linearStats = _timeline.MeasureWindowStats(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, _policy.Scoring.RenderActiveRms, in linearQuality);
            return ExtractLinearAecEmbedding(in job, audio, in linearQuality, in linearStats, out embeddingTicks);
        }

        if (!_timeline.TrySnapshot(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            audio,
            out SpeakerTimelineFailure failure,
            out int snapshotResetGeneration))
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
        if (_featureService is not null && _featureCache is not null)
        {
            return ExtractRawWindowViaFeatureCache(in job, in quality, in stats, audio, snapshotResetGeneration, out embeddingTicks);
        }

        return ExtractEmbedding(in job, audio, in quality, in stats, out embeddingTicks);
    }

    public SpeakerWindowEvidence CreateUnexpectedFailureEvidence(in SpeakerInferenceJob job, Exception exception)
    {
        _logger.LogError(exception, "Unexpected failure in speaker inference job [{Start},{End}) mode={Mode}.", job.StartSample, job.EndSampleExclusive, job.Mode);
        return Failed(in job, SpeakerVerificationReason.ProviderError);
    }

    public void LogCompletedJob(
        in SpeakerInferenceJob job,
        long enqueuedAt,
        SpeakerWindowEvidence evidence,
        int queueDepth,
        double queueWaitMs,
        long embeddingTicks,
        long started,
        long completedAt)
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

    private void ExecuteEchoCompetitorJob(in SpeakerInferenceJob job, float[] scratch)
    {
        int length = checked((int)Math.Min(scratch.Length, job.EndSampleExclusive - job.StartSample));
        if (_timeline.TryGetBounds(out long currentEpoch, out _, out _, out long retainedEnd) && currentEpoch == job.StreamEpoch)
            length = checked((int)Math.Min(length, Math.Max(0L, retainedEnd - job.StartSample)));
        if (length < Math.Max(400, _policy.Scoring.MinCompactedSpeechSamples))
            return;

        try
        {
            Span<float> audio = scratch.AsSpan(0, length);
            if (!_timeline.TrySnapshot(job.StreamEpoch, job.StartSample, job.StartSample + length, audio, out _))
                return;

            SpeakerWindowQuality quality = _quality.Evaluate(audio);
            if (!quality.AllFinite || quality.Rms < _policy.MinFrameRms)
                return;

            float[] embedding = _speaker.ExtractEmbedding(audio);
            if (embedding is null || embedding.Length != _speaker.EmbeddingSize || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
                return;
            if (_competitors.ObservePrototype(embedding, isAcousticEcho: true))
                _cache.Pulse();
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "TTS acoustic-echo competitor embedding extraction failed on epoch={Epoch}.", job.StreamEpoch);
        }
    }

    private SpeakerWindowEvidence ExtractRawWindowViaFeatureCache(
        in SpeakerInferenceJob job,
        in SpeakerWindowQuality quality,
        in SpeakerCompactedAudioStats stats,
        ReadOnlySpan<float> fallbackAudio,
        int snapshotResetGeneration,
        out long embeddingTicks)
    {
        embeddingTicks = 0;
        ISpeakerFeatureService featureService = _featureService!;
        SpeakerFeatureCache cache = _featureCache!;
        long spanSamples = job.EndSampleExclusive - job.StartSample;
        int maxFrames = spanSamples < featureService.FrameLengthSamples
            ? 0
            : checked((int)((spanSamples - featureService.FrameLengthSamples) / featureService.FrameShiftSamples + 1));
        if (maxFrames <= 0)
            return ExtractEmbedding(in job, fallbackAudio, in quality, in stats, out embeddingTicks);

        int featureCount = checked(maxFrames * featureService.FeatureDim);
        float[] rented = ArrayPool<float>.Shared.Rent(featureCount);
        try
        {
            bool updateChannelMean = stats.RenderActiveRatio < 0.05f && stats.EchoMaskedSamples == 0;
            if (!cache.TryExtractContiguousFeatures(
                _timeline,
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                updateChannelMean,
                _policy.MinFrameRms,
                _policy.Scoring.RenderActiveRms,
                rented.AsSpan(0, featureCount),
                out int extractedFrames,
                out SpeakerTimelineFailure featureFailure,
                preloadedPcm: fallbackAudio,
                preloadedStartSample: job.StartSample,
                preloadedResetGeneration: snapshotResetGeneration))
            {
                if (featureFailure != SpeakerTimelineFailure.None)
                {
                    _diagnostics?.RecordTimelineFailure(featureFailure);
                    return Failed(in job, SpeakerInferenceScheduler.MapTimelineFailure(featureFailure));
                }

                return ExtractEmbedding(in job, fallbackAudio, in quality, in stats, out embeddingTicks);
            }

            return ExtractEmbeddingFromFeatures(
                in job,
                rented.AsSpan(0, extractedFrames * featureService.FeatureDim),
                extractedFrames,
                in quality,
                in stats,
                out embeddingTicks);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rented);
        }
    }

    private SpeakerWindowEvidence ExecuteCompactedJob(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
    {
        embeddingTicks = 0;
        if (job.Mode == SpeakerInferenceMode.CompactedNearEnd)
        {
            int maxSamples = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, scratch.Length);
            if (_timeline.TryCompactSpeechLinearAec(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                _policy.MinFrameRms,
                useNearEndMask: true,
                _policy.Scoring.NearEndMaskMinProbability,
                _policy.Scoring.RenderActiveRms,
                maxSamples,
                MinLinearAecCoverageRatio,
                scratch,
                out bool usedLinearAec,
                out SpeakerCompactedAudioStats linearStats,
                out _) && usedLinearAec)
            {
                int minSamples = Math.Max(400, Math.Min(_policy.Scoring.MinCompactedSpeechSamples, _policy.WindowSamples));
                if (linearStats.CompactedSamples >= minSamples)
                {
                    SpeakerWindowQuality linearQuality = linearStats.Quality;
                    SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in linearQuality);
                    if (ineligibilityReason == SpeakerVerificationReason.None)
                        return ExtractLinearAecEmbedding(in job, scratch.AsSpan(0, linearStats.CompactedSamples), in linearQuality, in linearStats, out embeddingTicks);
                }
            }
        }

        if (_featureService is not null && _featureCache is not null)
            return ExecuteCompactedFeatureJob(in job, scratch, out embeddingTicks);

        return ExecuteCompactedWaveformJob(in job, scratch, out embeddingTicks);
    }

    private SpeakerWindowEvidence ExtractLinearAecEmbedding(
        in SpeakerInferenceJob job,
        ReadOnlySpan<float> linearAudio,
        in SpeakerWindowQuality quality,
        in SpeakerCompactedAudioStats stats,
        out long embeddingTicks)
    {
        if (_featureService is not null && _featureCache is not null && linearAudio.Length >= _featureService.FrameLengthSamples)
        {
            int maxFrames = (linearAudio.Length - _featureService.FrameLengthSamples) / _featureService.FrameShiftSamples + 1;
            int featureCount = checked(maxFrames * _featureService.FeatureDim);
            float[] rented = ArrayPool<float>.Shared.Rent(featureCount);
            try
            {
                _featureService.ComputeRawFrameFeatures(linearAudio, rented.AsSpan(0, featureCount), out int computedFrames);
                if (computedFrames > 0)
                {
                    return ExtractEmbeddingFromFeatures(
                        in job,
                        rented.AsSpan(0, computedFrames * _featureService.FeatureDim),
                        computedFrames,
                        in quality,
                        in stats,
                        out embeddingTicks);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rented);
            }
        }

        return ExtractEmbedding(in job, linearAudio, in quality, in stats, out embeddingTicks);
    }

    private SpeakerWindowEvidence ExecuteCompactedFeatureJob(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
    {
        embeddingTicks = 0;
        ISpeakerFeatureService featureService = _featureService!;
        SpeakerFeatureCache cache = _featureCache!;
        int maxSamples = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, scratch.Length);
        bool useNearEndMask = job.Mode == SpeakerInferenceMode.CompactedNearEnd;
        int frameShift = featureService.FrameShiftSamples;
        int totalFlagCapacity = checked((int)((job.EndSampleExclusive - job.StartSample + frameShift - 1) / frameShift));
        if (totalFlagCapacity <= 0)
            return Failed(in job, SpeakerVerificationReason.CandidateRangeInvalid);

        byte[] rentedFlags = ArrayPool<byte>.Shared.Rent(totalFlagCapacity);
        try
        {
            Span<byte> flags = rentedFlags.AsSpan(0, totalFlagCapacity);
            if (!_timeline.TryClassifyCompactedFrames(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                _policy.MinFrameRms,
                useNearEndMask,
                _policy.Scoring.NearEndMaskMinProbability,
                _policy.Scoring.RenderActiveRms,
                maxSamples,
                flags,
                out int totalFrames,
                out int framesToSkip,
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
                return new SpeakerWindowEvidence(
                    job.StreamEpoch,
                    job.StartSample,
                    job.EndSampleExclusive,
                    SpeakerWindowEvidenceKind.Ineligible,
                    SpeakerVerificationReason.InsufficientSpeech,
                    stats.Quality,
                    job.Mode,
                    compactedStats: stats);
            }

            SpeakerWindowQuality quality = stats.Quality;
            SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in quality);
            if (ineligibilityReason != SpeakerVerificationReason.None)
            {
                _diagnostics?.RecordQualityRejected();
                return new SpeakerWindowEvidence(
                    job.StreamEpoch,
                    job.StartSample,
                    job.EndSampleExclusive,
                    SpeakerWindowEvidenceKind.Ineligible,
                    ineligibilityReason,
                    quality,
                    job.Mode,
                    compactedStats: stats);
            }

            int minFeatureFrames = Math.Max(1, (minSamples - featureService.FrameLengthSamples) / featureService.FrameShiftSamples + 1);
            int maxFeatureFrames = Math.Max(1, maxSamples / frameShift);
            int featureBufferLen = checked(maxFeatureFrames * featureService.FeatureDim);
            float[] rentedFeatures = ArrayPool<float>.Shared.Rent(featureBufferLen);
            try
            {
                bool updateChannelMean = !useNearEndMask && stats.RenderActiveRatio < 0.05f && stats.EchoMaskedSamples == 0;
                if (!cache.TryExtractCompactedFeatures(
                    _timeline,
                    job.StreamEpoch,
                    job.StartSample,
                    job.EndSampleExclusive,
                    flags.Slice(0, totalFrames),
                    framesToSkip,
                    maxFeatureFrames,
                    updateChannelMean,
                    _policy.MinFrameRms,
                    _policy.Scoring.RenderActiveRms,
                    rentedFeatures.AsSpan(0, featureBufferLen),
                    out int writtenFrames,
                    out _) || writtenFrames < minFeatureFrames)
                {
                    // Fallback to waveform compaction if frame boundaries fell right at the tail (< 25ms tail room).
                    return ExecuteCompactedWaveformJob(in job, scratch, out embeddingTicks);
                }

                return ExtractEmbeddingFromFeatures(
                    in job,
                    rentedFeatures.AsSpan(0, writtenFrames * featureService.FeatureDim),
                    writtenFrames,
                    in quality,
                    in stats,
                    out embeddingTicks);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rentedFeatures);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rentedFlags);
        }
    }

    private SpeakerWindowEvidence ExecuteCompactedWaveformJob(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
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
            return new SpeakerWindowEvidence(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                SpeakerWindowEvidenceKind.Ineligible,
                SpeakerVerificationReason.InsufficientSpeech,
                stats.Quality,
                job.Mode,
                compactedStats: stats);
        }

        SpeakerWindowQuality quality = stats.Quality;
        SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in quality);
        if (ineligibilityReason != SpeakerVerificationReason.None)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                SpeakerWindowEvidenceKind.Ineligible,
                ineligibilityReason,
                quality,
                job.Mode,
                compactedStats: stats);
        }

        return ExtractEmbedding(in job, scratch.AsSpan(0, stats.CompactedSamples), in quality, in stats, out embeddingTicks);
    }

    private SpeakerWindowEvidence ExtractEmbeddingFromFeatures(
        in SpeakerInferenceJob job,
        ReadOnlySpan<float> rawFeatures,
        int frameCount,
        in SpeakerWindowQuality quality,
        in SpeakerCompactedAudioStats stats,
        out long embeddingTicks)
    {
        embeddingTicks = 0;
        ISpeakerFeatureService featureService = _featureService!;
        Span<float> channelMean = featureService.FeatureDim <= 256 ? stackalloc float[featureService.FeatureDim] : new float[featureService.FeatureDim];
        bool hasChannelMean = _featureCache!.TryGetChannelMean(channelMean, _cmnShrinkageReferenceFrames, out float effectiveShrinkage);
        ReadOnlySpan<float> channelRef = hasChannelMean ? channelMean : ReadOnlySpan<float>.Empty;

        float[] embedding;
        long embeddingStarted = Stopwatch.GetTimestamp();
        try
        {
            embedding = featureService.ExtractEmbeddingFromFeatures(rawFeatures, frameCount, channelRef, hasChannelMean ? effectiveShrinkage : 0f);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(
                ex,
                "Speaker feature embedding extraction failed for window [{Start},{End}) mode={Mode}.",
                job.StartSample,
                job.EndSampleExclusive,
                job.Mode);
            return Failed(in job, SpeakerVerificationReason.ProviderError, quality, stats);
        }
        finally
        {
            embeddingTicks = Stopwatch.GetTimestamp() - embeddingStarted;
        }

        if (embedding is null || embedding.Length != _speaker.EmbeddingSize || !SpeakerEmbeddingMath.TryNormalizeInPlace(embedding))
            return Failed(in job, SpeakerVerificationReason.InvalidEmbedding, quality, stats);

        if (!_asNormCohort.TryComputeStats(embedding, _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out SpeakerAsNormStats cohortStats))
            return Failed(in job, SpeakerVerificationReason.InvalidEmbedding, quality, stats);

        return new SpeakerWindowEvidence(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            SpeakerWindowEvidenceKind.Scored,
            SpeakerVerificationReason.None,
            quality,
            job.Mode,
            embedding,
            stats,
            cohortStats);
    }

    private SpeakerWindowEvidence ExtractEmbedding(
        in SpeakerInferenceJob job,
        ReadOnlySpan<float> audio,
        in SpeakerWindowQuality quality,
        in SpeakerCompactedAudioStats stats,
        out long embeddingTicks)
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

        if (!_asNormCohort.TryComputeStats(embedding, _policy.Scoring.AsNormTopK, _policy.Scoring.AsNormMinStd, out SpeakerAsNormStats cohortStats))
            return Failed(in job, SpeakerVerificationReason.InvalidEmbedding, quality, stats);

        return new SpeakerWindowEvidence(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            SpeakerWindowEvidenceKind.Scored,
            SpeakerVerificationReason.None,
            quality,
            job.Mode,
            embedding,
            stats,
            cohortStats);
    }

    private static SpeakerWindowEvidence Failed(in SpeakerInferenceJob job, SpeakerVerificationReason reason, SpeakerWindowQuality quality = default, SpeakerCompactedAudioStats stats = default)
        => new(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Failed, reason, quality, job.Mode, compactedStats: stats);
}
