using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.Queues;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Modules.TurnBoundary.Controllers;

/// <summary>
/// Audio-callback side of the turn boundary. Admits VAD events to <see cref="ControlMailbox"/>
/// without locking or blocking; defers PCM chunks until a recognition session owns them.
/// </summary>
internal sealed class SpeechBoundaryIngress : IDisposable
{
    private const int DeferredSpeakingAudioCapacity = 256;

    private readonly ControlMailbox _mailbox;
    private readonly ITurnStateView _turnState;
    private readonly RecognitionPipeline _recognitionAudio;
    private readonly NearEndCoordinator? _nearEnd;
    private readonly VadSpeakerGate _speakerGate;
    private readonly VoiceAssistantListeningOptions _listeningOptions;
    private readonly BoundedMpscQueue<DeferredSpeakingAudio> _deferredSpeakingAudio = new(DeferredSpeakingAudioCapacity);
    private long _speechAdmissionEpoch;
    private long _pendingSpeechStartProjection;
    private int _speechAudioDrainScheduled;
    private readonly object _wakeupReplayLock = new();
    private long _authorizedWakeupReplayEpoch = -1;

    public SpeechBoundaryIngress(
        ControlMailbox mailbox,
        ITurnStateView turnState,
        RecognitionPipeline recognitionAudio,
        VoiceAssistantListeningOptions listeningOptions,
        NearEndCoordinator? nearEnd,
        VadSpeakerGate speakerGate)
    {
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _recognitionAudio = recognitionAudio ?? throw new ArgumentNullException(nameof(recognitionAudio));
        _listeningOptions = listeningOptions ?? throw new ArgumentNullException(nameof(listeningOptions));
        _nearEnd = nearEnd;
        _speakerGate = speakerGate ?? throw new ArgumentNullException(nameof(speakerGate));
    }

    public long AdmissionEpoch => Volatile.Read(ref _speechAdmissionEpoch);

    public bool HasPendingListeningProjection => Volatile.Read(ref _pendingSpeechStartProjection) == AdmissionEpoch + 1;

    public void BeginWakeupReplay()
    {
        lock (_wakeupReplayLock)
            _authorizedWakeupReplayEpoch = AdmissionEpoch;
    }

    public void EndWakeupReplay()
    {
        lock (_wakeupReplayLock)
            _authorizedWakeupReplayEpoch = -1;
    }

    public void OnSpeechStarted(object? sender, EventArgs e)
    {
        long admissionEpoch = AdmissionEpoch;
        AssistantState currentState = _turnState.ConversationState;
        bool activeCapture = _nearEnd?.GetProcessingState().HasActiveCapture == true;
        if (currentState == AssistantState.Speaking || activeCapture)
            _nearEnd?.ObserveEndpointSpeechStarted();

        bool wakeupReplayAuthorized = TryConsumeWakeupReplayAuthorization(admissionEpoch);
        bool accepted = _mailbox.TryEnqueueCritical(ControlMessage.SpeechStarted(activeCapture, admissionEpoch, wakeupReplayAuthorized));
        if (accepted && currentState == AssistantState.Idle && _listeningOptions.MinDurationMs == 0 && _listeningOptions.MinRms == 0)
            MarkPendingSpeechStart(admissionEpoch);
    }

    public void OnSpeaking(object? sender, VADEventArgs e)
    {
        float[] audio = e.Data;
        if (audio.Length == 0)
            return;

        long admissionEpoch = AdmissionEpoch;
        bool activeNearEndCapture = _nearEnd?.GetProcessingState().HasActiveCapture == true;
        if (_turnState.ConversationState == AssistantState.Speaking || activeNearEndCapture)
            _nearEnd?.ObserveEndpointSpeechAudio(audio);

        if (activeNearEndCapture)
            return;

        if (TryFeedAdmittedRecognitionAudio(audio))
            return;

        if (!_deferredSpeakingAudio.TryWrite(new DeferredSpeakingAudio(admissionEpoch, audio)))
            _mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-007", "capacity", "speech-audio-data-plane", "deferred-speaking-overflow"));

        ScheduleDeferredSpeakingDrain();
    }

    public void OnSpeechEnded(object? sender, VADEventArgs e)
    {
        TimeSpan duration = e.Duration ?? TimeSpan.Zero;
        long admissionEpoch = AdmissionEpoch;
        bool endpointObservationApplied = _nearEnd?.GetProcessingState().HasActiveCapture == true;
        if (endpointObservationApplied)
        {
            _nearEnd!.ObserveEndpointSpeechEnded();
            if (_speakerGate.HasActiveCandidate)
                _ = _mailbox.TryEnqueueCritical(ControlMessage.SpeechEnded(duration, endpointObservationApplied: true, admissionEpoch));
            return;
        }

        _nearEnd?.ObserveUnownedEndpointSpeechEnded();
        _ = _mailbox.TryEnqueueCritical(ControlMessage.SpeechEnded(duration, endpointObservationApplied: false, admissionEpoch));
    }

    public bool TryReadAdmittedAudio(out float[] audio)
    {
        while (_deferredSpeakingAudio.TryRead(out DeferredSpeakingAudio pending))
        {
            if (pending.AdmissionEpoch == AdmissionEpoch)
            {
                audio = pending.Audio;
                return true;
            }
        }

        audio = [];
        return false;
    }

    public bool HasDeferredSpeakingAudio => _deferredSpeakingAudio.TryPeek(out _);

    public void ClearDeferredSpeakingAudio()
    {
        while (_deferredSpeakingAudio.TryRead(out _)) { }
    }

    public void ReleaseAudioDrainSchedule() => Interlocked.Exchange(ref _speechAudioDrainScheduled, 0);

    public void ScheduleDeferredSpeakingDrain()
    {
        if (Interlocked.Exchange(ref _speechAudioDrainScheduled, 1) != 0)
            return;

        if (!_mailbox.TryEnqueueCritical(ControlMessage.SpeechAudioAvailable()))
            Interlocked.Exchange(ref _speechAudioDrainScheduled, 0);
    }

    public bool IsCurrentAdmissionEpoch(long admissionEpoch) => admissionEpoch == AdmissionEpoch;

    public void SettlePendingSpeechStart(long admissionEpoch)
        => Interlocked.CompareExchange(ref _pendingSpeechStartProjection, 0, admissionEpoch + 1);

    public void ResetAfterWakeupInterrupt()
    {
        Volatile.Write(ref _pendingSpeechStartProjection, 0);
        ClearDeferredSpeakingAudio();
        Interlocked.Increment(ref _speechAdmissionEpoch);
    }

    private bool TryConsumeWakeupReplayAuthorization(long admissionEpoch)
    {
        lock (_wakeupReplayLock)
        {
            if (_authorizedWakeupReplayEpoch != admissionEpoch)
                return false;
            _authorizedWakeupReplayEpoch = -1;
            return true;
        }
    }

    private void MarkPendingSpeechStart(long admissionEpoch)
    {
        long token = admissionEpoch + 1;
        long observed = Volatile.Read(ref _pendingSpeechStartProjection);
        while (observed < token)
        {
            long replaced = Interlocked.CompareExchange(ref _pendingSpeechStartProjection, token, observed);
            if (replaced == observed)
                return;
            observed = replaced;
        }
    }

    private bool TryFeedAdmittedRecognitionAudio(float[] audio)
    {
        if (_deferredSpeakingAudio.TryPeek(out _))
            return false;
        if (_speakerGate.HasActiveCandidate)
            return false;

        TurnState snapshot = _turnState.Snapshot;
        if (snapshot.ConversationState != AssistantState.Listening ||
            snapshot.TurnId <= 0 ||
            !_recognitionAudio.HasAttachedSession(snapshot.TurnId))
        {
            return false;
        }

        return _recognitionAudio.TryFeedAudio(snapshot.TurnId, audio);
    }

    public void Dispose() => _deferredSpeakingAudio.Dispose();

    private readonly record struct DeferredSpeakingAudio(long AdmissionEpoch, float[] Audio);
}
