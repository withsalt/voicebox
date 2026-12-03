namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>Raw material of one enrollment segment attempt, collected from the identity tap.</summary>
internal sealed record SpeakerEnrollmentSegmentCapture(float[] SpeechAudio, long TotalSamples, int FrameCount, int RenderActiveFrames);
