using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Realtime.Timeline;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Lock-free internal collaborator (guarded by <c>NearEndCoordinator._stateLock</c>) owning the
/// processed-capture timeline reservoir (<see cref="CaptureTimelineReservoir"/>), stream epoch,
/// discontinuity generation, and endpoint-VAD candidate/unowned alignment state.
/// </summary>
internal sealed class NearEndTimeline
{
    private readonly CaptureTimelineReservoir _reservoir;

    public NearEndTimeline(int capacitySamples) => _reservoir = new CaptureTimelineReservoir(capacitySamples);

    public long Generation { get; private set; }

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

    public bool Add(ReadOnlySpan<float> audio, in CaptureRange sourceRange, bool hasDiscontinuity)
    {
        bool resetExisting = _reservoir.Add(audio, in sourceRange, hasDiscontinuity);
        bool discontinuity = hasDiscontinuity || resetExisting;
        if (discontinuity)
            Generation = checked(Generation + 1);

        StreamEpoch = sourceRange.StreamEpoch;
        EndSample = sourceRange.EndSampleExclusive;
        return discontinuity;
    }

    public void Clear()
    {
        _reservoir.Clear();
        EndSample = 0;
        StreamEpoch = 0;
        Generation = checked(Generation + 1);
    }

    public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
        => _reservoir.TryLocate(audio, out streamEpoch, out startSample, out endSample);

    public bool TryLocateExpected(
        ReadOnlySpan<float> audio,
        long expectedStreamEpoch,
        long expectedStartSample,
        out long streamEpoch,
        out long startSample,
        out long endSample)
        => _reservoir.TryLocateExpected(audio, expectedStreamEpoch, expectedStartSample, out streamEpoch, out startSample, out endSample);

    public bool TryLocateEndpointCandidate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
    {
        CandidateLocationAttempted = true;
        return CandidateLocated
            ? _reservoir.TryLocateExpected(audio, CandidateStreamEpoch, CandidateEndSample, out streamEpoch, out startSample, out endSample)
            : _reservoir.TryLocate(audio, out streamEpoch, out startSample, out endSample);
    }

    public bool TryGetBounds(out long streamEpoch, out long retainedStartSample, out long endSample)
        => _reservoir.TryGetBounds(out streamEpoch, out retainedStartSample, out endSample);

    public bool TrySnapshotFrom(long streamEpoch, long startSample, int maxSamples, out IReadOnlyList<float[]> audio)
        => _reservoir.TrySnapshotFrom(streamEpoch, startSample, maxSamples, out audio);

    public bool TrySnapshotRange(long streamEpoch, long startSample, long endSampleExclusive, out float[] audio)
        => _reservoir.TrySnapshotRange(streamEpoch, startSample, endSampleExclusive, out audio);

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

    public void ExtendCandidate(long streamEpoch, long startSample, long endSample)
    {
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
