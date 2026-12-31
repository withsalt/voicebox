using VoiceBox.Assistant.Api.Configuration;

namespace VoiceBox.Assistant.CoreDomain.Configuration;

/// <summary>声纹阈值解析与边界校验共享规则，同时供 Composition 校验与 Speaker 策略复用。</summary>
internal static class SpeakerThresholdRules
{
    public const float MinThreshold = -5f;
    public const float MaxThreshold = 20f;

    public static (float Wakeup, float BargeIn, float SingleTalk) Resolve(VoiceAssistantSpeakerThresholds thresholds)
        => (
            thresholds.Wakeup ?? VoiceAssistantSpeakerOptions.DefaultThreshold,
            thresholds.BargeIn ?? VoiceAssistantSpeakerOptions.DefaultThreshold,
            thresholds.SingleTalk ?? VoiceAssistantSpeakerOptions.DefaultThreshold);

    public static void ValidatePublic(VoiceAssistantSpeakerThresholds thresholds, string parameterName)
    {
        (float wakeup, float bargeIn, float singleTalk) = Resolve(thresholds);
        ValidateThreshold(wakeup, "Speaker.Thresholds.Wakeup", parameterName);
        ValidateThreshold(bargeIn, "Speaker.Thresholds.BargeIn", parameterName);
        ValidateThreshold(singleTalk, "Speaker.Thresholds.SingleTalk", parameterName);
    }

    public static void ValidateWithHighConfidence(VoiceAssistantSpeakerThresholds thresholds, float? explicitHighConfidenceThreshold, string parameterName)
    {
        (float wakeup, float bargeIn, float singleTalk) = Resolve(thresholds);
        ValidateThreshold(wakeup, "Speaker.Thresholds.Wakeup", parameterName);
        ValidateThreshold(bargeIn, "Speaker.Thresholds.BargeIn", parameterName);
        ValidateThreshold(singleTalk, "Speaker.Thresholds.SingleTalk", parameterName);

        if (explicitHighConfidenceThreshold is { } high)
        {
            float maxThreshold = Math.Max(wakeup, Math.Max(bargeIn, singleTalk));
            if (!float.IsFinite(high) || high is < MinThreshold or > MaxThreshold || high <= maxThreshold)
            {
                throw new ArgumentException(
                    "Speaker high-confidence threshold must be finite, within [-5, 20], and greater than all thresholds.",
                    parameterName);
            }
        }
        else
        {
            ValidateImplicitHighConfidence(wakeup, "Wakeup", parameterName);
            ValidateImplicitHighConfidence(bargeIn, "BargeIn", parameterName);
            ValidateImplicitHighConfidence(singleTalk, "SingleTalk", parameterName);
        }
    }

    private static void ValidateThreshold(float threshold, string name, string parameterName)
    {
        if (!float.IsFinite(threshold) || threshold is < MinThreshold or > MaxThreshold)
            throw new ArgumentException($"{name} must be finite and within [{MinThreshold}, {MaxThreshold}].", parameterName);
    }

    private static void ValidateImplicitHighConfidence(float threshold, string name, string parameterName)
    {
        float high = threshold + SpeakerTuning.DefaultHighConfidenceMargin;
        if (!float.IsFinite(high) || high is < MinThreshold or > MaxThreshold || high <= threshold)
        {
            throw new ArgumentException(
                $"Speaker {name} high-confidence threshold must be finite, within [{MinThreshold}, {MaxThreshold}], and greater than threshold.",
                parameterName);
        }
    }
}
