using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Hosting;
using VoiceBox.Assistant.Hosting.Diagnostics;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.VadService;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class HostingTests
{
    [Fact]
    public async Task HostedLifecycle_TransitionsRuntimeInfoLifecycleState_AndTracksLiveTurnAndWakeMode()
    {
        var vad = new FakeVadService();
        var services = new ServiceCollection();
        services.AddLogging();
        services.AddSingleton<IAudioRecordService>(new FakeAudioRecordService());
        services.AddSingleton<IAudioPlayService>(new FakeAudioPlayService());
        services.AddSingleton<IVoiceActivityDetectService>(vad);
        services.AddSingleton<IStreamASRService>(new FakeAsrService());
        services.AddSingleton<IConversationSession>(new FakeConversationSession());
        services.AddSingleton<IStreamTTSService>(new FakeTtsService());
        services.AddVoiceBoxAssistant()
            .AddVoiceBoxAssistantHostedLifecycle();

        await using ServiceProvider provider = services.BuildServiceProvider();
        VoiceAssistant assistant = provider.GetRequiredService<VoiceAssistant>();
        VoiceAssistantRuntimeInfo runtimeInfo = provider.GetRequiredService<VoiceAssistantRuntimeInfo>();
        IHostedService hostedService = provider.GetServices<IHostedService>().Single();

        Assert.Equal("Created", runtimeInfo.LifecycleState);
        Assert.Equal(AssistantState.Idle, runtimeInfo.TurnState);
        Assert.Equal(AssistantWakeMode.Disabled, runtimeInfo.WakeMode);

        await hostedService.StartAsync(CancellationToken.None);
        Assert.Equal("Running", runtimeInfo.LifecycleState);
        Assert.Equal(AssistantState.Idle, runtimeInfo.TurnState);

        var observedNonIdle = new TaskCompletionSource<AssistantState>(TaskCreationOptions.RunContinuationsAsynchronously);
        var returnedToIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        bool replied = false;
        assistant.StateChanged += (_, e) =>
        {
            if (e.To != AssistantState.Idle && e.To != AssistantState.Stopped)
                observedNonIdle.TrySetResult(runtimeInfo.TurnState);
            if (replied && e.To == AssistantState.Idle)
                returnedToIdle.TrySetResult(true);
        };
        assistant.AssistantReplied += (_, _) => replied = true;

        float[] voiced = new float[4000];
        Array.Fill(voiced, 0.2f);
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(voiced);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(250));

        AssistantState activeState = await observedNonIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.NotEqual(AssistantState.Idle, activeState);
        await returnedToIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantState.Idle, runtimeInfo.TurnState);

        await hostedService.StopAsync(CancellationToken.None);
        Assert.Equal("Stopped", runtimeInfo.LifecycleState);
    }
}
