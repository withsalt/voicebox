namespace VoiceBox.Assistant.Speaker.Benchmark.Audio;

internal sealed record WaveAudioData(float[] Samples, int SampleRate, int SourceSampleRate, bool Resampled);
