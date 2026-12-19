namespace VoiceBox.DTD.RenderAware.Internal;

/// <summary>One raw ONNX inference output pair (general near-end and optional target-speaker near-end probabilities).</summary>
internal readonly record struct RenderAwareDtdRunResult(float NearEndProbability, float TargetNearEndProbability, bool HasSpeakerConditioning);
