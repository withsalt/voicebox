using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Lock-free internal collaborator (guarded by <c>NearEndCoordinator._stateLock</c>) tracking the
/// observed processed-capture timeline bounds against the shared <see cref="AudioTrack"/>, stream epoch,
/// discontinuity generation, and endpoint-VAD candidate/unowned alignment state without copying PCM.
/// </summary>
internal sealed class NearEndTimeline
{
    private readonly AudioTrack _processedTrack;
    private bool _hasTimeline;
    private long _observedOriginSample;

    public NearEndTimeline(AudioTrack processedTrack)
        => _processedTrack = processedTrack ?? throw new ArgumentNullException(nameof(processedTrack));

    public long Generation { get; private set; }

    public long TrackGeneration { get; private set; }

    public long StreamEpoch { get; private set; }

    public long EndSample { get; private set; }

    // Endpoint VAD candidate formed before capture commits.
    public bool CandidateActive { get; private set; }
    public bool CandidateLocated { get; private set; }
    public bool CandidateLocationAttempted { get; private set; }
    public long CandidateGeneration { get; private set; }
    public long CandidateStreamEpoch { get; private set; }
    public long CandidateStartSample { get; private set; }
    public long CandidateEndSample { get; private set; }

    // Endpoint ownership while capture already owns direct feed.
    public bool CaptureObserved { get; private set; }
    public bool CaptureSpeechActive { get; private set; }

    // Endpoint recorded by a capture callback before control-plane acknowledgement.
    public bool UnownedObserved { get; private set; }
    public bool UnownedProcessed { get; private set; }
    public long UnownedGeneration { get; private set; }
    public long UnownedStreamEpoch { get; private set; }
    public long UnownedEndSample { get; private set; }

    public bool IsCurrentUnowned => UnownedObserved && UnownedGeneration == Generation && UnownedStreamEpoch == StreamEpoch;

    public bool Observe(in AudioSegment segment, long trackGeneration, bool hasDiscontinuity)
    {
        if (!segment.IsNonEmpty)
            return false;

        bool resetExisting = _hasTimeline &&
            (hasDiscontinuity ||
             StreamEpoch != segment.StreamEpoch ||
             EndSample != segment.StartSample ||
             (trackGeneration != 0 && TrackGeneration != 0 && TrackGeneration != trackGeneration));
        bool discontinuity = hasDiscontinuity || resetExisting;
        if (!_hasTimeline || resetExisting)
        {
            _hasTimeline = true;
            _observedOriginSample = segment.StartSample;
            StreamEpoch = segment.StreamEpoch;
        }

        if (discontinuity)
            Generation = checked(Generation + 1);

        TrackGeneration = trackGeneration;
        EndSample = segment.EndSampleExclusive;
        return discontinuity;
    }

    public void Clear()
    {
        _hasTimeline = false;
        _observedOriginSample = 0;
        EndSample = 0;
        StreamEpoch = 0;
        TrackGeneration = 0;
        Generation = checked(Generation + 1);
    }

    public bool TryGetBounds(out long streamEpoch, out long retainedStartSample, out long endSample)
    {
        if (!_hasTimeline)
        {
            streamEpoch = 0;
            retainedStartSample = 0;
            endSample = 0;
            return false;
        }

        AudioTrackBounds trackBounds = _processedTrack.GetBounds();
        if (!trackBounds.HasData || trackBounds.StreamEpoch != StreamEpoch || (TrackGeneration != 0 && trackBounds.TimelineGeneration != TrackGeneration))
        {
            streamEpoch = 0;
            retainedStartSample = 0;
            endSample = 0;
            return false;
        }

        long retained = Math.Max(_observedOriginSample, trackBounds.RetainedStartSample);
        if (retained > EndSample)
        {
            streamEpoch = 0;
            retainedStartSample = 0;
            endSample = 0;
            return false;
        }

        streamEpoch = StreamEpoch;
        retainedStartSample = retained;
        endSample = EndSample;
        return true;
    }

    public bool TryValidateRange(long streamEpoch, long startSample, long endSampleExclusive, out AudioSegment segment, out long trackGeneration)
    {
        if (startSample >= 0 &&
            endSampleExclusive > startSample &&
            TryGetBounds(out long currentEpoch, out long retainedStart, out long currentEnd) &&
            currentEpoch == streamEpoch &&
            startSample >= retainedStart &&
            endSampleExclusive <= currentEnd)
        {
            segment = new AudioSegment(streamEpoch, startSample, endSampleExclusive);
            trackGeneration = TrackGeneration;
            return true;
        }

        segment = AudioSegment.Empty;
        trackGeneration = 0;
        return false;
    }

    public void BeginCandidate()
    {
        CandidateActive = true;
        CandidateGeneration = Generation;
        CandidateStreamEpoch = StreamEpoch;
    }

    public void RestartCandidate()
    {
        ClearCandidate();
        BeginCandidate();
    }

    public void ClearCandidate()
    {
        CandidateActive = false;
        CandidateLocated = false;
        CandidateLocationAttempted = false;
        CandidateGeneration = 0;
        CandidateStreamEpoch = 0;
        CandidateStartSample = 0;
        CandidateEndSample = 0;
    }

    public void MarkCandidateLocationAttempted() => CandidateLocationAttempted = true;

    public void ExtendCandidate(long streamEpoch, long startSample, long endSample)
    {
        CandidateLocationAttempted = true;
        CandidateStreamEpoch = streamEpoch;
        if (!CandidateLocated)
        {
            CandidateStartSample = startSample;
            CandidateLocated = true;
        }
        else
        {
            CandidateStartSample = Math.Min(CandidateStartSample, startSample);
        }

        CandidateEndSample = Math.Max(CandidateEndSample, endSample);
    }

    public void RecordUnowned(long generation, long streamEpoch, long endSample)
    {
        UnownedObserved = true;
        UnownedGeneration = generation;
        UnownedStreamEpoch = streamEpoch;
        UnownedEndSample = endSample;
    }

    public void ClearUnowned()
    {
        UnownedObserved = false;
        UnownedProcessed = false;
        UnownedGeneration = 0;
        UnownedStreamEpoch = 0;
        UnownedEndSample = 0;
    }

    public void MarkUnownedProcessed() => UnownedProcessed = true;

    public void ObserveCaptureStarted(bool endpointVadCandidate)
    {
        CaptureObserved = endpointVadCandidate;
        CaptureSpeechActive = endpointVadCandidate;
    }

    public void MarkCaptureSpeechActive()
    {
        CaptureObserved = true;
        CaptureSpeechActive = true;
    }

    public void MarkCaptureSpeechEnded()
    {
        CaptureObserved = true;
        CaptureSpeechActive = false;
    }

    public void ClearCaptureObservation()
    {
        CaptureObserved = false;
        CaptureSpeechActive = false;
    }

    public bool IsLatestSpeechActive(bool latestNearEndSpeech)
        => CaptureObserved ? CaptureSpeechActive : latestNearEndSpeech;

    public bool TryGetCandidateStart(in BargeInDecision decision, long maxAgeSamples, out long streamEpoch, out long startSample, out bool waitForLocation)
    {
        streamEpoch = 0;
        startSample = 0;
        waitForLocation = false;
        if (!CandidateActive ||
            CandidateGeneration != Generation ||
            CandidateStreamEpoch == 0 ||
            CandidateStreamEpoch != StreamEpoch ||
            !NearEndDecisionRules.HasUsableTimeline(in decision) ||
            CandidateStreamEpoch != decision.StreamEpoch)
        {
            return false;
        }

        if (!CandidateLocated)
        {
            waitForLocation = !CandidateLocationAttempted;
            return false;
        }

        long ageSamples = decision.EndSampleExclusive - CandidateStartSample;
        if (ageSamples < 0 || ageSamples > maxAgeSamples || CandidateEndSample <= CandidateStartSample)
            return false;

        streamEpoch = CandidateStreamEpoch;
        startSample = CandidateStartSample;
        return true;
    }

    public bool ReconcileOnCaptureActive(
        long streamEpoch,
        long captureStartSample,
        long captureEndSample,
        bool endpointVadCandidate,
        bool rebased,
        bool requireAcknowledgedEndpoint,
        in NearEndCaptureState.SpeechOrigin speechOrigin,
        out long drainTargetSample)
    {
        drainTargetSample = 0;
        bool hasCurrentEndpoint = UnownedObserved && UnownedGeneration == Generation && UnownedStreamEpoch == streamEpoch;
        ObserveCaptureStarted(endpointVadCandidate && !rebased && !hasCurrentEndpoint);
        if (hasCurrentEndpoint && speechOrigin.PredatesSpeech(streamEpoch, UnownedEndSample))
        {
            ClearUnowned();
            hasCurrentEndpoint = false;
        }

        bool acknowledged = !requireAcknowledgedEndpoint || UnownedProcessed;
        long upperBound = requireAcknowledgedEndpoint ? Math.Max(captureEndSample, captureStartSample) : captureEndSample;
        bool shouldDrain = hasCurrentEndpoint && acknowledged && UnownedEndSample >= captureStartSample && UnownedEndSample <= upperBound;
        if (shouldDrain)
        {
            MarkCaptureSpeechEnded();
            drainTargetSample = requireAcknowledgedEndpoint ? captureEndSample : UnownedEndSample;
        }

        if (!hasCurrentEndpoint || UnownedProcessed || UnownedEndSample < captureStartSample)
            ClearUnowned();
        ClearCandidate();
        return shouldDrain;
    }
}
