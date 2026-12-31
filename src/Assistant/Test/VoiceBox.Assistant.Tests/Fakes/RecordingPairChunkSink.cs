using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingPairChunkSink : ITimelinePairChunkSink
{
    public List<float> Microphone { get; } = [];
    public List<float> Render { get; } = [];
    public int ChunkCallCount { get; private set; }

    public void OnResampledPairChunk(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render)
    {
        ChunkCallCount++;
        for (int i = 0; i < microphone.Length; i++)
        {
            Microphone.Add(microphone[i]);
            Render.Add(render[i]);
        }
    }
}
