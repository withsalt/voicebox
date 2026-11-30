using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>
/// Pure stateless timeline, sample-count and duration arithmetic shared by the near-end data plane.
/// </summary>
internal static class NearEndTimelineMath
{
    public static int CountSamples(IReadOnlyList<float[]> chunks)
    {
        int total = 0;
        for (int i = 0; i < chunks.Count; i++)
            total += chunks[i].Length;
        return total;
    }

    public static double ComputeFrameDurationMs(in DuplexAudioFrame frame)
    {
        if (frame.SampleRate <= 0 || frame.FrameCount <= 0)
            return 20;

        return Math.Clamp(frame.FrameCount * 1000.0 / frame.SampleRate, 1, 100);
    }

    public static long ComputeDecisionHistoryStart(in BargeInDecision decision, BargeInRuntimeOptions options, AssistantAudioFormat audioFormat, int preRollSamples)
    {
        int candidateMs = Math.Max(options.PlaybackMaxCandidateMs, options.ActiveNearEndWindowMs);
        long candidateSamples = AssistantAudioFormat.SamplesFromMilliseconds(candidateMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels);
        long historySamples = NearEndCaptureStateMachine.SaturatingAdd(candidateSamples, preRollSamples);

        if (options.PlaybackRecognitionAudioLimitMs > 0)
        {
            long recognitionLimitSamples = AssistantAudioFormat.SamplesFromMilliseconds(
                options.PlaybackRecognitionAudioLimitMs,
                audioFormat.AudioSampleRate,
                audioFormat.AudioChannels);
            historySamples = Math.Min(historySamples, recognitionLimitSamples);
        }

        long historyStart = Math.Max(0, decision.EndSampleExclusive - historySamples);
        if (decision.FirstAcceptedStartSample >= 0 && decision.FirstAcceptedStartSample < decision.EndSampleExclusive)
        {
            // The first causal onset prevents a late retry from moving the candidate forward.
            long onsetStart = Math.Max(0, decision.FirstAcceptedStartSample - preRollSamples);
            historyStart = Math.Min(historyStart, onsetStart);
        }

        return historyStart;
    }

    public static ActiveNearEndPreRollSelection CreatePendingSelection(in NearEndCapturePlan plan, in BargeInDecision decision)
        => new(
            plan.Source,
            Samples: 0,
            StreamEpoch: plan.StreamEpoch,
            DecisionStartSample: decision.StartSample,
            DecisionEndSample: decision.EndSampleExclusive,
            SelectedStartSample: plan.StartSample,
            SelectedEndSample: plan.StartSample);
}
