using System.Collections.Concurrent;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingBargeInSessionObserver : IBargeInSessionObserver
{
    private long _nextOperationId;

    public bool AdmitConfirmations { get; set; } = true;
    public ConcurrentQueue<long> ConfirmedOperationIds { get; } = new();
    public ConcurrentQueue<(long TurnId, TimeSpan SpeechDuration)> EndedTurns { get; } = new();
    public ConcurrentQueue<AssistantFailure> Faults { get; } = new();
    public ConcurrentQueue<SpeakerVerificationResult> RejectedVerdicts { get; } = new();
    public TaskCompletionSource<long> FirstConfirmed { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);
    public TaskCompletionSource<long> FirstEnded { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public long NextOperationId() => Interlocked.Increment(ref _nextOperationId);

    public bool TrySubmitBargeInConfirmed(long operationId)
    {
        if (!AdmitConfirmations)
            return false;

        ConfirmedOperationIds.Enqueue(operationId);
        FirstConfirmed.TrySetResult(operationId);
        return true;
    }

    public void NotifyNearEndSpeechEnded(long turnId, TimeSpan speechDuration)
    {
        EndedTurns.Enqueue((turnId, speechDuration));
        FirstEnded.TrySetResult(turnId);
    }

    public void NotifyDataPlaneFault(AssistantFailure failure) => Faults.Enqueue(failure);

    public void NotifySpeakerRejected(in SpeakerVerificationResult verdict) => RejectedVerdicts.Enqueue(verdict);
}
