namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct LinearAecHopMetadata(long StreamEpoch, long StartSample, long EndSampleExclusive, bool IsConverged);
