using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class CompositionTests
{
    [Fact]
    public void Build_MissingRequiredRole_ThrowsVbxComp001()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-001", ex.Code);
    }

    [Fact]
    public void Build_DuplicateRequiredRole_ThrowsVbxComp002()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseVad(new FakeVadService());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.UseVad(new FakeVadService()));
        Assert.Equal("VBX-COMP-002", ex.Code);
    }

    [Fact]
    public void Build_SplitAudioWithBargeIn_ThrowsVbxComp008()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddBargeIn(new FakeDelayEstimatorFactory());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-008", ex.Code);
    }

    [Fact]
    public void Build_SpeakerConfirmationWithoutSpeakerProvider_ThrowsVbxComp004()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(options => options.Speaker.Confirmation.Enable = true);

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-004", ex.Code);
    }

    [Fact]
    public void UseOptions_MutatingInputAfterCallback_DoesNotMutateSnapshot()
    {
        VoiceAssistantOptions? captured = null;
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(options =>
            {
                captured = options;
                options.Listening.MinDurationMs = 250;
            });

        Assert.NotNull(captured);
        captured!.Listening.MinDurationMs = -999;

        using VoiceAssistant assistant = builder.Build();
        Assert.NotNull(assistant);
    }
}
