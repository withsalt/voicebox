namespace VoiceBox.Assistant.Speaker.Benchmark.Audio;

internal sealed record SynthesizedSpeakerScene(
    float[] Microphone,
    float[] Render,
    float[] NearTrack,
    int TotalSamples,
    long CandidateStartSample,
    long CandidateEndSampleExclusive,
    long OracleSpeechOnsetSample,
    long OracleSpeechEndSampleExclusive,
    int ActiveSpeechDurationMs,
    long WarmupTurnStartSample,
    long WarmupTurnEndSampleExclusive,
    bool HasPlaybackActive,
    long PlaybackActiveStartSample,
    long PlaybackActiveEndSampleExclusive,
    double ClippedSampleRatio);
