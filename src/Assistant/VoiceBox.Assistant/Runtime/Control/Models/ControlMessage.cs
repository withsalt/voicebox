using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Wakeup.Models;

namespace VoiceBox.Assistant.Runtime.Control.Models;

/// <summary>
/// Unified control message carried by <see cref="ControlMailbox"/>.
/// High-frequency boundary/interruption signals stay allocation-free (Payload == null), while
/// low-frequency wakeup and speaker verdicts carry their typed payloads directly without side queues.
/// </summary>
internal readonly record struct ControlMessage
{
    private ControlMessage(
        ControlMessageKind kind,
        long turnId = 0,
        long operationId = 0,
        long durationTicks = 0,
        long value = 0,
        bool flag = false,
        bool flag2 = false,
        string? text = null,
        object? payload = null,
        AssistantWakeMode fromWakeMode = AssistantWakeMode.Disabled,
        AssistantWakeMode toWakeMode = AssistantWakeMode.Disabled)
    {
        Kind = kind;
        TurnId = turnId;
        OperationId = operationId;
        DurationTicks = durationTicks;
        Value = value;
        Flag = flag;
        Flag2 = flag2;
        Text = text;
        Payload = payload;
        FromWakeMode = fromWakeMode;
        ToWakeMode = toWakeMode;
    }

    public ControlMessageKind Kind { get; }
    public long TurnId { get; }
    public long OperationId { get; }
    public long DurationTicks { get; }
    public long Value { get; }
    public bool Flag { get; }
    public bool Flag2 { get; }
    public string? Text { get; }
    public object? Payload { get; }
    public AssistantFailure Failure => Payload is AssistantFailure failure ? failure : default;
    public AssistantWakeMode FromWakeMode { get; }
    public AssistantWakeMode ToWakeMode { get; }

    public static ControlMessage SpeechStarted(
        bool endpointObservationApplied,
        long admissionEpoch,
        bool wakeupReplayAuthorized,
        long utteranceId = 0,
        string? wakeupReplayUserId = null,
        WakeupFollowUp? wakeupFollowUp = null)
        => new(
            ControlMessageKind.SpeechStarted,
            operationId: utteranceId,
            value: admissionEpoch,
            flag: endpointObservationApplied,
            flag2: wakeupReplayAuthorized,
            text: wakeupReplayUserId,
            payload: wakeupFollowUp is { IsValid: true } followUp ? followUp : null);

    public static ControlMessage SpeechAudioAvailable() => new(ControlMessageKind.SpeechAudioAvailable);

    public static ControlMessage SpeechEnded(TimeSpan duration, bool endpointObservationApplied, long admissionEpoch, long utteranceId = 0)
        => new(
            ControlMessageKind.SpeechEnded,
            operationId: utteranceId,
            durationTicks: duration.Ticks,
            value: admissionEpoch,
            flag: endpointObservationApplied);

    public static ControlMessage CaptureDiscontinuity() => new(ControlMessageKind.CaptureDiscontinuity);

    public static ControlMessage WakeupObserved(WakeupAudioDecision decision, long wakeupSequence = 0)
        => new(ControlMessageKind.WakeupObserved, operationId: wakeupSequence, payload: decision);

    public static ControlMessage WakeupFollowUpExpired(WakeupFollowUp followUp)
        => new(ControlMessageKind.WakeupFollowUpExpired, payload: followUp);

    public static ControlMessage WakeModeChanged(AssistantWakeMode fromMode, AssistantWakeMode toMode)
        => new(ControlMessageKind.WakeModeChanged, fromWakeMode: fromMode, toWakeMode: toMode);

    public static ControlMessage BargeInConfirmed(long operationId) => new(ControlMessageKind.BargeInConfirmed, operationId: operationId);

    public static ControlMessage NearEndSpeechEnded(long turnId, TimeSpan duration)
        => new(ControlMessageKind.NearEndSpeechEnded, turnId: turnId, durationTicks: duration.Ticks);

    public static ControlMessage PlaybackTransportStarted(long turnId) => new(ControlMessageKind.PlaybackTransportStarted, turnId: turnId);

    public static ControlMessage SpeakerGateResolved(VadSpeakerGateVerdict verdict)
        => new(ControlMessageKind.SpeakerGateResolved, payload: verdict ?? throw new ArgumentNullException(nameof(verdict)));

    public static ControlMessage RecognitionStarted(long turnId, long operationId, string sessionId)
        => new(ControlMessageKind.RecognitionStarted, turnId: turnId, operationId: operationId, text: sessionId);

    public static ControlMessage RecognitionCompleted(long turnId, long operationId, string text, TimeSpan speechDuration)
        => new(ControlMessageKind.RecognitionCompleted, turnId: turnId, operationId: operationId, durationTicks: speechDuration.Ticks, text: text);

    public static ControlMessage RecognitionFailed(long turnId, long operationId, AssistantFailure failure)
        => new(ControlMessageKind.RecognitionFailed, turnId: turnId, operationId: operationId, payload: failure);

    public static ControlMessage BackgroundResponseStarted(long turnId, long operationId, string? userId = null, bool requireOwnerFocus = false)
        => new(ControlMessageKind.BackgroundResponseStarted, turnId: turnId, operationId: operationId, flag: requireOwnerFocus, text: userId);

    public static ControlMessage ResponseSpeakableStarted(long turnId, long operationId)
        => new(ControlMessageKind.ResponseSpeakableStarted, turnId: turnId, operationId: operationId);

    public static ControlMessage ResponseGenerated(long turnId, long operationId, string text)
        => new(ControlMessageKind.ResponseGenerated, turnId: turnId, operationId: operationId, text: text);

    public static ControlMessage PlaybackCompleted(long turnId, long operationId, string text, TimeSpan elapsed)
        => new(ControlMessageKind.PlaybackCompleted, turnId: turnId, operationId: operationId, durationTicks: elapsed.Ticks, text: text);

    public static ControlMessage ResponseTerminated(long turnId, long operationId, bool isFailure, AssistantFailure failure = default)
        => new(ControlMessageKind.ResponseTerminated, turnId: turnId, operationId: operationId, flag: isFailure, payload: failure == default ? null : failure);

    public static ControlMessage TurnCompleted(long turnId, bool endConversationRequested)
        => new(ControlMessageKind.TurnCompleted, turnId: turnId, flag: endConversationRequested);
}
