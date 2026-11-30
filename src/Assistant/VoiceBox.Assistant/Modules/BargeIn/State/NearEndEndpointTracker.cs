using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Tracks endpoint-VAD audio on the main AEC timeline, including endpoints seen while a DTD
/// candidate is still forming and endpoints recorded by a capture callback the control plane has
/// not acknowledged yet. All mutation happens under the near-end data-plane lock.
/// </summary>
internal sealed class NearEndEndpointTracker
{
    private readonly NearEndTimelineBuffer _timeline;

    public NearEndEndpointTracker(NearEndTimelineBuffer timeline)
        => _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));

    // Endpoint VAD candidate formed before capture commits.
    public bool CandidateActive { get; private set; }
    public bool CandidateLocated { get; private set; }
    public bool CandidateLocationAttempted { get; private set; }
    public long CandidateGeneration { get; private set; }
    public long CandidateStreamEpoch { get; private set; }
    public long CandidateStartSample { get; private set; }
    public long CandidateEndSample { get; private set; }

    // Endpoint ownership while capture already owns the direct feed.
    public bool CaptureObserved { get; private set; }
    public bool CaptureSpeechActive { get; private set; }

    // Endpoint recorded by a capture callback that the control plane has not acknowledged yet.
    public bool UnownedObserved { get; private set; }
    public bool UnownedProcessed { get; private set; }
    public long UnownedGeneration { get; private set; }
    public long UnownedStreamEpoch { get; private set; }
    public long UnownedEndSample { get; private set; }

    public void BeginCandidate()
    {
        CandidateActive = true;
        CandidateGeneration = _timeline.Generation;
        CandidateStreamEpoch = _timeline.StreamEpoch;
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

    /// <summary>
    /// Extends the located candidate interval with one VAD chunk that was matched against the
    /// main-AEC reservoir.
    /// </summary>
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

    /// <summary>
    /// Locates one VAD chunk on the main-AEC timeline. <see cref="CandidateLocationAttempted"/>
    /// records that a location attempt already happened, which distinguishes "not yet observed"
    /// from "observed but unmatched".
    /// </summary>
    public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
    {
        CandidateLocationAttempted = true;
        return _timeline.TryLocate(audio, out streamEpoch, out startSample, out endSample);
    }

    /// <summary>
    /// DTD remains the acoustic authority. Once a candidate is authorized, the main recognition
    /// VAD may extend its endpoint so low-energy syllables are not truncated.
    /// </summary>
    public bool IsLatestSpeechActive(bool latestNearEndSpeech)
        => CaptureObserved ? CaptureSpeechActive : latestNearEndSpeech;

    /// <summary>
    /// Resolves the located VAD candidate start on the shared timeline. Sets
    /// <paramref name="waitForLocation"/> when VAD raised <c>OnSpeechStarted</c> and its first
    /// audio chunk has not been attempted yet.
    /// </summary>
    public bool TryGetCandidateStart(in BargeInDecision decision, long maxAgeSamples, out long streamEpoch, out long startSample, out bool waitForLocation)
    {
        streamEpoch = 0;
        startSample = 0;
        waitForLocation = false;
        if (!CandidateActive ||
            CandidateGeneration != _timeline.Generation ||
            CandidateStreamEpoch == 0 ||
            CandidateStreamEpoch != _timeline.StreamEpoch ||
            !NearEndDecisionRules.HasUsableTimeline(in decision) ||
            CandidateStreamEpoch != decision.StreamEpoch)
        {
            return false;
        }

        if (!CandidateLocated)
        {
            // FireRed raises OnSpeechStarted immediately before its first OnSpeaking.
            // A detector-thread confirmation can race through that narrow interval;
            // wait/retry so the exact VAD start is not lost.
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

    /// <summary>
    /// Reconciles pre-commit unowned endpoint state when a capture enters <c>DirectFeed</c>
    /// (either via immediate commit or pending activation). Returns true when an already-observed
    /// endpoint requires starting end-drain at <paramref name="drainTargetSample"/>.
    /// </summary>
    public bool ReconcileOnCaptureActive(
        long streamEpoch,
        long captureStartSample,
        long captureEndSample,
        bool endpointVadCandidate,
        bool rebased,
        bool requireAcknowledgedEndpoint,
        in NearEndSpeechOrigin speechOrigin,
        out long drainTargetSample)
    {
        drainTargetSample = 0;
        bool hasCurrentEndpoint = UnownedObserved && UnownedGeneration == _timeline.Generation && UnownedStreamEpoch == streamEpoch;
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
