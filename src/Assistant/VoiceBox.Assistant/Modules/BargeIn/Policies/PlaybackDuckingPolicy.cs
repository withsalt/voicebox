using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>
/// Computes owner-scoped playback gain intents for acoustic-only barge-in and optional speaker
/// speculative soft-ducking. It never touches the playback device: the data plane executes the
/// returned commands outside its state lock, and the monotonic sequence makes a stale duck/restore
/// a no-op once a newer intent was issued. All mutation happens under the near-end data-plane lock.
/// </summary>
internal sealed class PlaybackDuckingPolicy
{
    public enum Kind
    {
        None,
        Duck,
        Restore,
    }

    public readonly record struct Command(Kind Kind, long Sequence, long OwnerTurnId, float Gain, float OriginalGain)
    {
        public static Command None => default;
    }

    /// <summary>At most one restore followed by one duck can be produced by a single frame.</summary>
    public readonly record struct CommandBatch(Command First, Command Second)
    {
        public bool IsEmpty => First.Kind == Kind.None && Second.Kind == Kind.None;
    }

    private const int MinimumDuckOnsetFrames = 2;

    private long _duckedOwnerTurnId;
    private long _duckedStreamEpoch;
    private long _lastSpeechEndSample;
    private long _sequence;

    public bool IsDucked => _duckedOwnerTurnId != 0;

    public bool IsDuckedVolatile => Volatile.Read(ref _duckedOwnerTurnId) != 0;

    public CommandBatch Update(
        in DuplexAudioFrame frame,
        in BargeInDecision decision,
        bool confirmationPending,
        long ownerTurnId,
        float duckGain,
        int releaseMs,
        bool allowDuckOnInterrupt = false)
    {
        Command first = Command.None;
        if (_duckedOwnerTurnId != 0 && (_duckedOwnerTurnId != ownerTurnId || _duckedStreamEpoch != frame.StreamEpoch))
        {
            first = Restore();
        }

        if (ownerTurnId <= 0 ||
            frame.HasDiscontinuity ||
            !NearEndDecisionRules.HasUsableTimeline(in decision) ||
            decision.StreamEpoch != frame.StreamEpoch ||
            duckGain >= 1)
        {
            return new CommandBatch(first, Restore());
        }

        // Once DTD confirms, keep the reduced gain until the owner stops and clears its audio.
        // Do not briefly restore the old reply while the control loop catches up.
        // When speculative soft-ducking is enabled for speaker confirmation, DTD may reach
        // Interrupt before the first duck is issued; allow entering duck if not yet ducked.
        if (confirmationPending || (decision.Action == BargeInAction.Interrupt && (!allowDuckOnInterrupt || _duckedOwnerTurnId != 0)))
            return new CommandBatch(first, Command.None);

        long releaseSamples = AssistantAudioFormat.SamplesFromMilliseconds(
            releaseMs,
            checked((int)frame.SampleRate),
            checked((int)frame.Channels));
        bool recentSpeech = NearEndDecisionRules.HasNearEndSpeechEvidence(in decision) &&
            frame.EndSampleExclusive - decision.EndSampleExclusive <= releaseSamples;
        if (recentSpeech)
        {
            if (_duckedOwnerTurnId == 0)
            {
                if (decision.AcceptedFrameCount < MinimumDuckOnsetFrames)
                    return new CommandBatch(first, Command.None);

                long sequence = checked(++_sequence);
                Volatile.Write(ref _duckedOwnerTurnId, ownerTurnId);
                _duckedStreamEpoch = frame.StreamEpoch;
                _lastSpeechEndSample = decision.EndSampleExclusive;
                return new CommandBatch(first, new Command(Kind.Duck, sequence, ownerTurnId, duckGain, frame.PlaybackGain));
            }

            _lastSpeechEndSample = Math.Max(_lastSpeechEndSample, decision.EndSampleExclusive);
            return new CommandBatch(first, Command.None);
        }

        if (_duckedOwnerTurnId != 0 && frame.EndSampleExclusive - _lastSpeechEndSample >= releaseSamples)
        {
            return new CommandBatch(first, Restore());
        }

        return new CommandBatch(first, Command.None);
    }

    /// <summary>Clears the ducked state and returns the restore intent, if one is outstanding.</summary>
    public Command Restore()
    {
        if (_duckedOwnerTurnId == 0)
            return Command.None;

        long sequence = checked(++_sequence);
        var command = new Command(Kind.Restore, sequence, _duckedOwnerTurnId, 0, 0);
        Volatile.Write(ref _duckedOwnerTurnId, 0);
        _duckedStreamEpoch = 0;
        _lastSpeechEndSample = 0;
        return command;
    }

    /// <summary>
    /// Clears the optimistic duck state when the playback port rejected the request and no newer
    /// command has been issued since.
    /// </summary>
    public void RollbackDuck(long sequence)
    {
        if (_sequence != sequence)
            return;

        Volatile.Write(ref _duckedOwnerTurnId, 0);
        _duckedStreamEpoch = 0;
        _lastSpeechEndSample = 0;
    }
}
