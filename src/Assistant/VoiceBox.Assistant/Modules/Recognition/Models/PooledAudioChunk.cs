using System.Buffers;

namespace VoiceBox.Assistant.Modules.Recognition.Models;

/// <summary>
/// Audio chunk carried by a session's bounded <see cref="System.Threading.Channels.Channel{T}"/>.
/// Span-sourced chunks rent from <see cref="ArrayPool{T}.Shared"/> (0 GC heap allocation on audio
/// callbacks) and are returned along all 4 exit paths (feed finally, write rejection, cancel drain,
/// and terminal disposal).
/// </summary>
internal readonly record struct PooledAudioChunk(float[] Buffer, int Length, bool ReturnToPool)
{
    public ReadOnlySpan<float> Span => Buffer.AsSpan(0, Length);

    public static PooledAudioChunk RentCopy(ReadOnlySpan<float> source)
    {
        float[] buffer = ArrayPool<float>.Shared.Rent(source.Length);
        source.CopyTo(buffer);
        return new PooledAudioChunk(buffer, source.Length, ReturnToPool: true);
    }

    public static PooledAudioChunk WrapOwned(float[] buffer) => new(buffer, buffer.Length, ReturnToPool: false);

    public void Release()
    {
        if (ReturnToPool)
            ArrayPool<float>.Shared.Return(Buffer);
    }
}
