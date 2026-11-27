using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Diagnostics.Benchmarking.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// G2 commit-sequence equivalence guard recorded from the pre-refactor control plane.
/// Verifies every Kernel commit's (TurnSignalKind, Accepted, TurnId, OperationId, EffectKinds)
/// across normal, race, barge-in, wakeup-interrupt, single-talk and ASR-failure paths.
/// </summary>
public sealed partial class VoiceAssistantLifecycleTests
{
    [Fact]
    public async Task ControlPlaneCommitSequence_MatchesPreRefactorBaseline()
    {
        Assert.Equal(
            [
                "SpeechStarted|accepted=True|turn=1|op=G1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=1|op=G2|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|op=G3|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent]",
                "PlaybackCompleted|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent,CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureNormalTurnCommitsAsync());

        Assert.Equal(
            [
                "SpeechStarted|accepted=True|turn=1|op=G1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=1|op=G2|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|op=G3|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent]",
                "PlaybackCompleted|accepted=True|turn=1|op=G3|effects=[PublishStatefulEvent,CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureSpeechEndBeforeAsrReadyCommitsAsync());

        Assert.Equal(
            [
                "SpeechStarted|accepted=True|turn=1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=1|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "InterruptionRequested|accepted=True|turn=1|effects=[StopPlayback,CancelResponse,PrepareRecognition,PublishStatefulEvent]",
                "InterruptionResolved|accepted=True|turn=2|effects=[PublishStatefulEvent,PublishStatefulEvent]",
                "InterruptionResolved|accepted=False|turn=2|effects=[]",
                "RecognitionCompleted|accepted=True|turn=2|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=2|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=2|effects=[PublishStatefulEvent]",
                "PlaybackCompleted|accepted=True|turn=2|effects=[PublishStatefulEvent,CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureBargeInSpeakingAcceptedCommitsAsync());

        Assert.Equal(
            [
                "SpeechStarted|accepted=True|turn=1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=1|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "InterruptionRequested|accepted=True|turn=1|effects=[CancelResponse,PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=2|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=2|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=2|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=2|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=2|effects=[PublishStatefulEvent]",
                "PlaybackCompleted|accepted=True|turn=2|effects=[PublishStatefulEvent,CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureBargeInThinkingCommitsAsync());

        Assert.Equal(
            [
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent]",
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent,PublishStatefulEvent]",
                "SpeechStarted|accepted=True|turn=1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=1|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent]",
                "CancelRequested|accepted=True|turn=1|effects=[CancelOperation,StopPlayback,CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureWakeupInSessionInterruptCommitsAsync());

        Assert.Equal(
            [
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent]",
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent,PublishStatefulEvent]",
                "SpeechStarted|accepted=True|turn=1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "AuthorizationResolved|accepted=True|turn=1|effects=[]",
                "RecognitionSessionReady|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|effects=[FinishRecognition]",
                "RecognitionCompleted|accepted=True|turn=1|effects=[PublishStatefulEvent,PublishStatefulEvent,GenerateResponse]",
                "PlaybackStarted|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "ResponseGenerated|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "PlaybackCompleted|accepted=True|turn=1|effects=[PublishStatefulEvent,CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureSingleTalkCommitsAsync(ownerVoice: true));

        Assert.Equal(
            [
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent]",
                "WakeupDetected|accepted=True|turn=0|effects=[PublishStatefulEvent,PublishStatefulEvent]",
                "SpeechStarted|accepted=True|turn=1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionSessionReady|accepted=True|turn=1|effects=[PublishStatefulEvent]",
                "SpeechEnded|accepted=True|turn=1|effects=[FinishRecognition]",
                "AuthorizationResolved|accepted=True|turn=1|effects=[]",
                "CancelRequested|accepted=True|turn=1|effects=[CompleteTurn,PublishStatefulEvent]",
            ],
            await CaptureSingleTalkCommitsAsync(ownerVoice: false));

        Assert.Equal(
            [
                "SpeechStarted|accepted=True|turn=1|op=G1|effects=[PublishStatefulEvent,PrepareRecognition]",
                "RecognitionFailed|accepted=True|turn=1|op=G2|effects=[PublishStatefulEvent]",
            ],
            await CaptureAsrStartFailureCommitsAsync());
    }

    private static string[] FormatCommitsWithOp(VoiceAssistantBenchmarkProbe probe)
    {
        var opGroups = new Dictionary<long, string>();
        return probe.GetKernelDecisions()
            .Select(d =>
            {
                if (!opGroups.TryGetValue(d.Signal.OperationId, out string? group))
                {
                    group = d.Signal.OperationId == 0 ? "0" : $"G{opGroups.Count + 1}";
                    opGroups[d.Signal.OperationId] = group;
                }
                return $"{d.Signal.Kind}|accepted={d.Accepted}|turn={d.Signal.TurnId}|op={group}|effects=[{string.Join(",", d.Effects.Select(static e => e.Kind))}]";
            })
            .ToArray();
    }

    private static string[] FormatCanonicalCommits(VoiceAssistantBenchmarkProbe probe, bool excludeLateTurn1Cancel = false)
        => probe.GetKernelDecisions()
            .Where(d => !excludeLateTurn1Cancel || !(d.Signal.Kind == Kernel.Signals.TurnSignalKind.CancelRequested && d.Signal.TurnId == 1 && !d.Accepted))
            .Select(static d =>
                $"{d.Signal.Kind}|accepted={d.Accepted}|turn={d.Signal.TurnId}|effects=[{string.Join(",", d.Effects.Select(static e => e.Kind))}]")
            .ToArray();

    private static async Task<string[]> CaptureNormalTurnCommitsAsync()
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        services.Asr.CompleteStart("session-1");
        using var assistant = services.CreateAssistant(benchmarkProbe: probe);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantReplied += (_, _) => replied.TrySetResult();

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
        await assistant.StopAsync();
        return FormatCommitsWithOp(probe);
    }

    private static async Task<string[]> CaptureSpeechEndBeforeAsrReadyCommitsAsync()
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        using var assistant = services.CreateAssistant(benchmarkProbe: probe);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantReplied += (_, _) => replied.TrySetResult();

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        services.Asr.CompleteStart("session-1");
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
        await assistant.StopAsync();
        return FormatCommitsWithOp(probe);
    }

    private static async Task<string[]> CaptureBargeInSpeakingAcceptedCommitsAsync()
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        services.Asr.CompleteStart("session-1");
        services.Asr.CompleteStart("session-2");
        services.Asr.SetResult("session-2", "停一下");
        TaskCompletionSource validationFinish = services.Asr.BlockFinish("session-2");
        services.Tts.BlockAfterFirstChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var assistant = services.CreateAssistant(
            enableBargeIn: true,
            benchmarkProbe: probe,
            configure: options => options.BargeIn.PlaybackStartupGuardMs = 0);
        var accepted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.BargeInValidation += (_, v) => { if (v.Kind == BargeInValidationKind.Accepted) accepted.TrySetResult(); };
        assistant.AssistantReplied += (_, _) => replied.TrySetResult();

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        await WaitUntilAsync(() => assistant.State == AssistantState.Speaking && services.Audio.AcceptedSamples > 0);

        services.Vad.EmitSpeechStarted();
        EmitVadAudioWithDuplex(services, BargeInVoiceSamples());
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(500));
        await accepted.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await WaitUntilAsync(() => services.Asr.FinishCount >= 2);
        services.Tts.BlockAfterFirstChunk = null;
        validationFinish.TrySetResult();
        await replied.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
        await assistant.StopAsync();
        return FormatCanonicalCommits(probe, excludeLateTurn1Cancel: true);
    }

    private static async Task<string[]> CaptureBargeInThinkingCommitsAsync()
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        services.Asr.CompleteStart("session-1");
        services.Asr.CompleteStart("session-2");
        services.Asr.SetResult("session-2", "停一下");
        var thinkingBlock = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        services.Llm.EmitThinkingWhenEnabled = true;
        services.Llm.BlockAfterThinkingChunk = thinkingBlock;
        using var assistant = services.CreateAssistant(
            enableBargeIn: true,
            enableThinking: true,
            benchmarkProbe: probe,
            configure: options => options.BargeIn.PlaybackStartupGuardMs = 0);
        var thinkingPublished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantText += (_, v) => { if (v.IsThinking) thinkingPublished.TrySetResult(); };

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        await thinkingPublished.Task.WaitAsync(TimeSpan.FromSeconds(2));
        services.Vad.EmitSpeechStarted();
        EmitVadAudioWithDuplex(services, BargeInVoiceSamples());
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(500));
        await WaitUntilAsync(() => services.Asr.FinishCount >= 2);
        thinkingBlock.TrySetResult();
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
        await assistant.StopAsync();
        return FormatCanonicalCommits(probe, excludeLateTurn1Cancel: true);
    }

    private static async Task<string[]> CaptureWakeupInSessionInterruptCommitsAsync()
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        services.Asr.CompleteStart("session-1");
        services.Tts.BlockAfterFirstChunk = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var assistant = services.CreateAssistant(enableWakeWord: true, benchmarkProbe: probe);

        await assistant.StartAsync();
        services.Audio.Emit([0.1f]);
        services.Wakeup.EmitWakeup();
        services.Audio.Emit([0.2f]);
        await WaitUntilAsync(() => assistant.WakeMode == AssistantWakeMode.ContinuousConversation);

        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f, 0.3f]);
        services.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(120));
        await WaitUntilAsync(() => assistant.State == AssistantState.Speaking && services.Audio.AcceptedSamples > 0);

        services.Wakeup.EmitWakeup();
        services.Audio.Emit([0.3f]);
        await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
        services.Tts.BlockAfterFirstChunk.TrySetResult();
        await assistant.StopAsync();
        // Exclude optional second CancelRequested if response cancellation unwinds before StopAsync.
        return FormatCanonicalCommits(probe)
            .TakeWhile((line, idx) => idx < 10)
            .ToArray();
    }

    private static async Task<string[]> CaptureSingleTalkCommitsAsync(bool ownerVoice)
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        string profilePath = await services.WriteOwnerProfileAsync();
        services.Asr.CompleteStart("session-1");
        using var assistant = services.CreateAssistant(
            enableWakeWord: true,
            useRealSpeaker: true,
            benchmarkProbe: probe,
            configure: options =>
            {
                options.Speaker.ProfilePath = profilePath;
                options.Speaker.Confirmation.Enable = true;
            });
        var replied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.AssistantReplied += (_, _) => replied.TrySetResult();
        try
        {
            await assistant.StartAsync();
            await EnterOwnerConversationAsync(services, assistant);
            if (!ownerVoice)
                services.Speaker.StreamingEmbedding = FakeSpeakerService.UnitEmbedding(1);
            SpeakLocatedUtterance(services, FakeSpeakerService.OwnerAudio(16000));
            if (ownerVoice)
                await replied.Task.WaitAsync(TimeSpan.FromSeconds(2));
            else
                await WaitUntilAsync(() => services.Asr.FinishCount >= 1);
            await WaitUntilAsync(() => assistant.State == AssistantState.Idle);
            await assistant.StopAsync();
            return FormatCanonicalCommits(probe);
        }
        finally
        {
            TryDelete(profilePath);
        }
    }

    private static async Task<string[]> CaptureAsrStartFailureCommitsAsync()
    {
        var probe = new VoiceAssistantBenchmarkProbe();
        var services = TestServices.Create();
        services.Asr.FailStart(new InvalidOperationException("synthetic asr start failure"));
        using var assistant = services.CreateAssistant(benchmarkProbe: probe);
        var returnedToIdle = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.StateChanged += (_, e) =>
        {
            if (e.From == AssistantState.Listening && e.To == AssistantState.Idle)
                returnedToIdle.TrySetResult();
        };

        await assistant.StartAsync();
        services.Vad.EmitSpeechStarted();
        services.Vad.EmitSpeaking([0.1f, 0.2f, 0.3f]);
        await returnedToIdle.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await assistant.StopAsync();
        return FormatCommitsWithOp(probe);
    }
}
