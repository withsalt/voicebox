using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>
/// 控制通道统一消息结构。高频采集与打断信号保持零分配（Payload 为 null），低频唤醒与声纹门控结果直接携带强类型负载。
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

    public static ControlMessage CaptureInterrupted(long admissionEpoch = 0)
        => new(ControlMessageKind.CaptureInterrupted, value: admissionEpoch);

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

    public static ControlMessage RecognitionStarted(long turnId, string sessionId)
        => new(ControlMessageKind.RecognitionStarted, turnId: turnId, text: sessionId);

    public static ControlMessage RecognitionCompleted(long turnId, string text, TimeSpan speechDuration)
        => new(ControlMessageKind.RecognitionCompleted, turnId: turnId, durationTicks: speechDuration.Ticks, text: text);

    public static ControlMessage RecognitionFailed(long turnId) => new(ControlMessageKind.RecognitionFailed, turnId: turnId);

    public static ControlMessage BackgroundResponseStarted(long turnId, long operationId, string? userId = null, bool requireOwnerFocus = false)
        => new(ControlMessageKind.BackgroundResponseStarted, turnId: turnId, operationId: operationId, flag: requireOwnerFocus, text: userId);

    public static ControlMessage ResponseSpeakableStarted(long turnId, long operationId)
        => new(ControlMessageKind.ResponseSpeakableStarted, turnId: turnId, operationId: operationId);

    public static ControlMessage ResponseGenerated(long turnId, long operationId, string text)
        => new(ControlMessageKind.ResponseGenerated, turnId: turnId, operationId: operationId, text: text);

    public static ControlMessage PlaybackCompleted(long turnId, long operationId, string text, TimeSpan elapsed)
        => new(ControlMessageKind.PlaybackCompleted, turnId: turnId, operationId: operationId, durationTicks: elapsed.Ticks, text: text);

    public static ControlMessage ResponseTerminated(long turnId, long operationId)
        => new(ControlMessageKind.ResponseTerminated, turnId: turnId, operationId: operationId);

    public static ControlMessage TurnCompleted(long turnId, bool endConversationRequested)
        => new(ControlMessageKind.TurnCompleted, turnId: turnId, flag: endConversationRequested);
}
