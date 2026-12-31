using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;

/// <summary>
/// 计算按回合归属隔离的播放期降音（duck）与恢复意图；纯状态策略，不触碰播放设备。
/// 单调递增序列号保证过期意图不会覆盖较新指令。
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

    /// <summary>单帧最多产生一条恢复指令加一条新降音指令。</summary>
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
            first = Restore();

        if (ownerTurnId <= 0
            || frame.HasDiscontinuity
            || !NearEndDecisionRules.HasUsableTimeline(in decision)
            || decision.StreamEpoch != frame.StreamEpoch
            || duckGain >= 1)
        {
            return new CommandBatch(first, Restore());
        }

        if (confirmationPending || (decision.Action == BargeInAction.Interrupt && (!allowDuckOnInterrupt || _duckedOwnerTurnId != 0)))
            return new CommandBatch(first, Command.None);

        long releaseSamples = PcmFormat.SamplesFromMilliseconds(releaseMs, checked((int)frame.SampleRate), checked((int)frame.Channels));
        bool recentSpeech = NearEndDecisionRules.HasNearEndSpeechEvidence(in decision)
            && frame.EndSampleExclusive - decision.EndSampleExclusive <= releaseSamples;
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
            return new CommandBatch(first, Restore());

        return new CommandBatch(first, Command.None);
    }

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

    public void RollbackDuck(long sequence)
    {
        if (_sequence != sequence)
            return;

        Volatile.Write(ref _duckedOwnerTurnId, 0);
        _duckedStreamEpoch = 0;
        _lastSpeechEndSample = 0;
    }
}
