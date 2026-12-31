namespace VoiceBox.Assistant.CoreDomain.Models;

/// <summary>播报被调度器主动取消（携带是否已完成首块硬件出声写入，供 BUG-09 精确区分未播抢占与播中打断）。</summary>
internal sealed class ResponsePlaybackCanceledException(OperationCanceledException innerException, bool audiblePlaybackStarted = true)
    : OperationCanceledException("Speech playback was canceled.", innerException, innerException.CancellationToken)
{
    public bool AudiblePlaybackStarted { get; } = audiblePlaybackStarted;
}
