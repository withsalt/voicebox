using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class MapSpeakerConditioningLookup(Dictionary<string, float[]> embeddings) : ISpeakerConditioningLookup
{
    public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
    {
        if (embeddings.TryGetValue(userId, out float[]? vec))
        {
            embedding = vec;
            return true;
        }

        embedding = ReadOnlyMemory<float>.Empty;
        return false;
    }
}
