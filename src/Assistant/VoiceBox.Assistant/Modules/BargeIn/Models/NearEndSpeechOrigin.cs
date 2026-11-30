namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Earliest speech boundary for a committed near-end capture. Endpoints on the same stream epoch
/// that predate this sample belong to an earlier utterance and are discarded.
/// </summary>
internal readonly record struct NearEndSpeechOrigin(long StreamEpoch, long EarliestEndpointSample)
{
    public bool PredatesSpeech(long streamEpoch, long endpointSample)
        => streamEpoch > 0 && streamEpoch == StreamEpoch && endpointSample < EarliestEndpointSample;
}
