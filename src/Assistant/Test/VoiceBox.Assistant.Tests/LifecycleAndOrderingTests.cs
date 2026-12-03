using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Effects;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class LifecycleAndOrderingTests
{
    [Fact]
    public async Task StartAsync_CalledTwice_ThrowsInvalidOperationException()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        await Assert.ThrowsAsync<InvalidOperationException>(() => harness.Assistant.StartAsync());
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task StopAsync_BeforeStartAndRepeatedly_IsIdempotent()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StopAsync();
        await harness.Assistant.StartAsync();
        await harness.Assistant.StopAsync();
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task Dispose_DoesNotDisposeBorrowedProviders()
    {
        var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();
        await harness.Assistant.StopAsync();
        harness.Dispose();

        Assert.False(harness.Record.Disposed);
        Assert.False(harness.Play.Disposed);
        Assert.False(harness.Vad.Disposed);
        Assert.False(harness.Asr.Disposed);
        Assert.False(harness.Conversation.Disposed);
        Assert.False(harness.Tts.Disposed);
    }

    [Fact]
    public async Task BasicTurn_EmitsStrictEventOrdering_AndPreviewBeforeUserSpoke()
    {
        using var harness = new TestAssistantHarness();
        var previewSent = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Asr.PreviewSnapshots = ["你好"];
        harness.Asr.StreamPreviewEmitted = previewSent;
        harness.Asr.ResultText = "你好世界";

        await harness.Assistant.StartAsync();

        float[] voiced = new float[4000];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);
        await previewSent.Task.WaitAsync(TimeSpan.FromSeconds(5));
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(250));

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        IReadOnlyList<string> events = harness.Events;
        int listeningIndex = IndexOf(events, "State:Idle->Listening");
        int userSpeakingIndex = IndexOf(events, "UserSpeaking:你好");
        int recognizingIndex = IndexOf(events, "State:Listening->Recognizing");
        int userSpokeIndex = IndexOf(events, "UserSpoke:你好世界");
        int thinkingIndex = IndexOf(events, "State:Recognizing->Thinking");
        int speakingIndex = IndexOf(events, "State:Thinking->Speaking");
        int assistantTextIndex = IndexOf(events, "AssistantText:你好，");
        int responseGeneratedIndex = IndexOf(events, "AssistantResponseGenerated:你好，我在。");
        int repliedIndex = IndexOf(events, "AssistantReplied:你好，我在。");
        int returnIdleIndex = IndexOf(events, "State:Speaking->Idle");

        Assert.True(listeningIndex >= 0);
        Assert.True(userSpeakingIndex > listeningIndex && userSpeakingIndex < userSpokeIndex);
        Assert.True(recognizingIndex > listeningIndex && recognizingIndex < userSpokeIndex);
        Assert.True(userSpokeIndex < thinkingIndex);
        Assert.True(thinkingIndex < speakingIndex);
        Assert.True(speakingIndex < assistantTextIndex);
        Assert.True(assistantTextIndex < responseGeneratedIndex);
        Assert.True(responseGeneratedIndex < repliedIndex);
        Assert.True(repliedIndex < returnIdleIndex);
    }

    [Fact]
    public void TurnKernel_InterruptionResolvedAccepted_EmitsAcceptedBeforeStateChangedAndClearsInterruptedTurnId()
    {
        TurnSnapshot speakingWithValidation = TurnSnapshot.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
            InterruptedTurnId = 1,
            ValidationTurnId = 2,
            PhysicalStopIssued = true,
            PhysicalStopTrigger = PhysicalStopTrigger.AcousticInterrupt,
            Authorization = TurnAuthorizationStatus.Authorized,
        };

        TurnDecision decision = TurnKernel.Reduce(
            speakingWithValidation,
            TurnSignal.InterruptionResolved(turnId: 2, operationId: 10, accepted: true, reason: "asr-validated", text: "停一下"));

        Assert.True(decision.Accepted);
        Assert.Equal(AssistantState.Listening, decision.Next.ConversationState);
        Assert.Equal(2, decision.Next.TurnId);
        Assert.Equal(0, decision.Next.ValidationTurnId);
        Assert.Equal(0, decision.Next.InterruptedTurnId);

        AssistantEffect[] effects = decision.Effects.ToArray();
        int acceptedIndex = Array.FindIndex(effects, static e => e is PublishBargeInValidationEffect { ValidationKind: BargeInValidationKind.Accepted });
        int stateChangedIndex = Array.FindIndex(effects, static e => e is PublishStateChangedEffect { To: AssistantState.Listening });
        Assert.True(acceptedIndex >= 0);
        Assert.True(stateChangedIndex > acceptedIndex);
    }

    private static int IndexOf(IReadOnlyList<string> events, string value)
    {
        for (int i = 0; i < events.Count; i++)
        {
            if (string.Equals(events[i], value, StringComparison.Ordinal))
                return i;
        }

        return -1;
    }
}
