using System.Collections.Concurrent;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingVadExecutionObserver : IVadExecutionObserver
{
    private int _beforeResetCount;
    private int _discontinuityResetCount;
    private int _stateClearedCount;
    private int _beforeLiveCount;
    private int _afterLiveCount;

    public Func<long, bool>? ReplayTokenValidator { get; set; }
    public bool ThrowOnReplayDropped { get; set; }
    public bool ThrowOnAfterLiveFeed { get; set; }
    public bool ThrowOnReplayFeedEnded { get; set; }
    public ConcurrentQueue<string> TimelineEvents { get; } = new();
    public ConcurrentQueue<long> DroppedTokens { get; } = new();
    public ConcurrentQueue<long> EndedReplayTokens { get; } = new();
    public ConcurrentQueue<AudioSegment> CompletedReplays { get; } = new();
    public int BeforeResetCount => Volatile.Read(ref _beforeResetCount);
    public int DiscontinuityResetCount => Volatile.Read(ref _discontinuityResetCount);
    public int StateClearedCount => Volatile.Read(ref _stateClearedCount);
    public int BeforeLiveCount => Volatile.Read(ref _beforeLiveCount);
    public int AfterLiveCount => Volatile.Read(ref _afterLiveCount);

    public bool IsReplayCurrent(long replayToken) => ReplayTokenValidator?.Invoke(replayToken) ?? true;

    public void OnBeforeVadReset() => Interlocked.Increment(ref _beforeResetCount);

    public void OnDiscontinuityReset() => Interlocked.Increment(ref _discontinuityResetCount);

    public bool TryBeginReplay(in VadReplayRequest request, in AudioSegment effectiveReplay, out WakeupFollowUp boundFollowUp)
    {
        boundFollowUp = request.FollowUp;
        return true;
    }

    public void OnReplayFeedEnded(long replayToken)
    {
        EndedReplayTokens.Enqueue(replayToken);
        TimelineEvents.Enqueue($"ReplayFeedEnded:{replayToken}");
        if (ThrowOnReplayFeedEnded)
            throw new InvalidOperationException("simulated observer replay feed ended fault");
    }

    public void OnReplayCompleted(in VadReplayRequest request, in AudioSegment effectiveReplay, in WakeupFollowUp boundFollowUp)
    {
        CompletedReplays.Enqueue(effectiveReplay);
        TimelineEvents.Enqueue($"ReplayCompleted:{request.ReplayToken}");
    }

    public void OnReplayDropped(long replayToken)
    {
        DroppedTokens.Enqueue(replayToken);
        TimelineEvents.Enqueue($"ReplayDropped:{replayToken}");
        if (ThrowOnReplayDropped)
            throw new InvalidOperationException("simulated observer replay dropped fault");
    }

    public void OnBeforeLiveFeed(in VadLiveSegment segment)
    {
        Interlocked.Increment(ref _beforeLiveCount);
        TimelineEvents.Enqueue($"BeforeLive:{segment.Segment.StartSample}");
    }

    public void OnAfterLiveFeed(in VadLiveSegment segment, bool fed)
    {
        Interlocked.Increment(ref _afterLiveCount);
        TimelineEvents.Enqueue($"AfterLive:{segment.Segment.StartSample}:{fed}");
        if (ThrowOnAfterLiveFeed)
            throw new InvalidOperationException("simulated observer after live fault");
    }

    public void OnStateCleared()
    {
        Interlocked.Increment(ref _stateClearedCount);
        TimelineEvents.Enqueue("StateCleared");
    }
}
