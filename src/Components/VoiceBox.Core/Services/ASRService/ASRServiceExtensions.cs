using System.Buffers;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Core.Services.ASRService;

/// <summary>
/// Extension methods for feeding <see cref="AudioTrack"/> segments into an <see cref="IASRService"/> session.
/// </summary>
public static class ASRServiceExtensions
{
    public const int DefaultFeedChunkSize = 4096;

    /// <summary>
    /// Reads <paramref name="segment"/> from <paramref name="track"/> in pooled chunks and feeds it into
    /// <paramref name="service"/>. Throws <see cref="InvalidOperationException"/> if the track read fails.
    /// </summary>
    public static void FeedAudio(
        this IASRService service,
        AudioTrack track,
        in AudioSegment segment,
        string sessionId,
        long expectedGeneration = 0,
        int chunkSize = DefaultFeedChunkSize)
    {
        if (!TryFeedAudio(service, track, in segment, sessionId, out AudioReadStatus status, out _, expectedGeneration, skipPartialOverrun: false, chunkSize))
            throw new InvalidOperationException($"AudioTrack 读取失败 ({segment}): {status}");
    }

    /// <summary>
    /// Attempts to read <paramref name="segment"/> from <paramref name="track"/> in pooled chunks and feed it into
    /// <paramref name="service"/>. Returns <see langword="false"/> with <paramref name="status"/> on track read failure;
    /// provider exceptions from <see cref="IASRService.FeedAudio"/> propagate to the caller.
    /// </summary>
    public static bool TryFeedAudio(
        this IASRService service,
        AudioTrack track,
        in AudioSegment segment,
        string sessionId,
        out AudioReadStatus status,
        long expectedGeneration = 0,
        bool skipPartialOverrun = false,
        int chunkSize = DefaultFeedChunkSize)
        => TryFeedAudio(service, track, in segment, sessionId, out status, out _, expectedGeneration, skipPartialOverrun, chunkSize);

    /// <summary>
    /// Attempts to read <paramref name="segment"/> from <paramref name="track"/> in pooled chunks and feed it into
    /// <paramref name="service"/>, reporting evicted samples skipped when <paramref name="skipPartialOverrun"/> is enabled.
    /// </summary>
    public static bool TryFeedAudio(
        this IASRService service,
        AudioTrack track,
        in AudioSegment segment,
        string sessionId,
        out AudioReadStatus status,
        out long skippedSamples,
        long expectedGeneration = 0,
        bool skipPartialOverrun = false,
        int chunkSize = DefaultFeedChunkSize)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(track);
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        ArgumentOutOfRangeException.ThrowIfNegative(expectedGeneration);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkSize);

        skippedSamples = 0;
        if (segment == AudioSegment.Empty)
        {
            status = AudioReadStatus.Ok;
            return true;
        }
        if (!segment.IsValid)
            throw new ArgumentException("AudioSegment must be valid.", nameof(segment));
        if (segment.IsEmpty)
        {
            status = AudioReadStatus.Ok;
            return true;
        }

        float[] scratch = ArrayPool<float>.Shared.Rent(chunkSize);
        try
        {
            long cursor = segment.StartSample;
            long boundGeneration = expectedGeneration;
            while (cursor < segment.EndSampleExclusive)
            {
                int chunkLen = (int)Math.Min(chunkSize, segment.EndSampleExclusive - cursor);
                var sub = new AudioSegment(segment.StreamEpoch, cursor, checked(cursor + chunkLen));
                if (!track.TryReadRange(in sub, boundGeneration, scratch.AsSpan(0, chunkLen), out int read, out long observedGeneration, out status))
                {
                    if (skipPartialOverrun && status == AudioReadStatus.Overrun)
                    {
                        AudioTrackBounds bounds = track.GetBounds();
                        if (bounds.HasData &&
                            bounds.StreamEpoch == segment.StreamEpoch &&
                            (boundGeneration == 0 || bounds.TimelineGeneration == boundGeneration) &&
                            bounds.RetainedStartSample > cursor &&
                            bounds.RetainedStartSample < segment.EndSampleExclusive)
                        {
                            skippedSamples = checked(skippedSamples + (bounds.RetainedStartSample - cursor));
                            cursor = bounds.RetainedStartSample;
                            continue;
                        }
                    }

                    return false;
                }

                if (boundGeneration == 0)
                    boundGeneration = observedGeneration;

                service.FeedAudio(scratch.AsSpan(0, read), sessionId);
                cursor += read;
            }

            status = AudioReadStatus.Ok;
            return true;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scratch);
        }
    }
}
