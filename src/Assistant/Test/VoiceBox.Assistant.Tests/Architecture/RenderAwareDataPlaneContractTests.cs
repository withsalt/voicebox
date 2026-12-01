using System.Reflection;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.BargeIn.Adapters;
using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Realtime.Timeline;
using VoiceBox.Assistant.Runtime;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwareDataPlaneContractTests
{
    [Fact]
    public void DataPlaneTypes_OwnNoRuntimeOrKernelState()
    {
        FieldInfo[] runtimeFields = ShellSurface.Fields;

        Assert.DoesNotContain(runtimeFields, field => field.FieldType.Name == "IActiveNearEndModule");

        Type[] dataPlaneTypes =
        [
            typeof(NearEndDataPlane),
            typeof(NearEndState),
            typeof(NearEndCapturePipeline),
            typeof(NearEndEndpointCoordinator),
            typeof(NearEndConfirmationCoordinator),
            typeof(AcousticNearEndTrigger),
            typeof(SpeakerNearEndTrigger),
            typeof(NearEndCapturePlanner),
            typeof(NearEndPendingTimerSlot),
            typeof(NearEndSpeakerWaitSlot),
            typeof(NearEndEffectExecutor),
            typeof(NearEndTimelineBuffer),
            typeof(NearEndEndpointTracker),
            typeof(NearEndCandidateStateMachine),
            typeof(NearEndCaptureStateMachine),
            typeof(NearEndConfirmationJournal),
            typeof(PlaybackDuckingPolicy),
            typeof(RenderAwarePlaybackBargeInDetector),
            typeof(RenderAwareDtdEvidencePolicy),
            typeof(BargeInDecisionAccumulator),
        ];
        foreach (Type type in dataPlaneTypes)
        {
            Assert.DoesNotContain(
                type.GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public),
                field => field.FieldType == typeof(AssistantRuntime) ||
                    field.FieldType == typeof(TurnSnapshot) ||
                    field.FieldType == typeof(IAudioDuplexService) ||
                    field.FieldType.Name.Contains("IServiceProvider", StringComparison.Ordinal));
        }
    }

    [Fact]
    public void NearEndDataPlane_ExposesTypedInFrameBoundaries()
    {
        Assert.True(typeof(INearEndConfirmationStore).IsAssignableFrom(typeof(NearEndDataPlane)));
        Assert.True(typeof(ISpeechTimelineLocator).IsAssignableFrom(typeof(NearEndDataPlane)));

        MethodInfo duplex = typeof(NearEndDataPlane).GetMethod(nameof(NearEndDataPlane.ObserveDuplexAudio))!;
        Assert.Equal(typeof(DuplexAudioFrame).MakeByRefType(), duplex.GetParameters()[0].ParameterType);
        MethodInfo recognition = typeof(NearEndDataPlane).GetMethod(nameof(NearEndDataPlane.ObserveRecognitionAudio))!;
        Assert.Equal(typeof(ProcessedCaptureFrame).MakeByRefType(), recognition.GetParameters()[0].ParameterType);
        Assert.DoesNotContain(
            typeof(NearEndDataPlane).GetMethods(BindingFlags.Instance | BindingFlags.Public),
            method => method.GetParameters().Any(parameter =>
                parameter.ParameterType == typeof(IAudioDuplexService) ||
                parameter.ParameterType == typeof(AssistantRuntime)));
    }

    [Fact]
    public void NearEndDataPlane_UsesOnlySmallTypedCollaboratorsAndOneEffectExecutor()
    {
        Type[] nearEndOrchestrators =
        [
            typeof(NearEndDataPlane),
            typeof(NearEndState),
            typeof(NearEndCapturePipeline),
            typeof(NearEndEndpointCoordinator),
            typeof(NearEndConfirmationCoordinator),
            typeof(AcousticNearEndTrigger),
            typeof(SpeakerNearEndTrigger),
        ];

        foreach (Type type in nearEndOrchestrators)
        {
            FieldInfo[] typeFields = type.GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            Assert.DoesNotContain(typeFields, field => typeof(Delegate).IsAssignableFrom(field.FieldType));
            foreach (ConstructorInfo ctor in type.GetConstructors())
                Assert.DoesNotContain(ctor.GetParameters(), parameter => typeof(Delegate).IsAssignableFrom(parameter.ParameterType));

            // Playback, control ingress, recognition and speaker ports are reachable only through the executor.
            Assert.DoesNotContain(typeFields, field => field.FieldType == typeof(IPlaybackDuckingControl));
            Assert.DoesNotContain(typeFields, field => field.FieldType == typeof(IActiveNearEndSignalSink));
            Assert.DoesNotContain(typeFields, field => field.FieldType == typeof(INearEndRecognitionAudioSink));
            Assert.DoesNotContain(typeFields, field => field.FieldType.Name == "ISpeakerEvidenceProvider");
        }

        FieldInfo[] fields = typeof(NearEndDataPlane).GetFields(BindingFlags.Instance | BindingFlags.NonPublic);
        Type[] requiredCollaborators =
        [
            typeof(NearEndState),
            typeof(INearEndTriggerStrategy),
            typeof(NearEndConfirmationCoordinator),
            typeof(NearEndCapturePipeline),
            typeof(NearEndEndpointCoordinator),
            typeof(IActiveNearEndConversationView),
            typeof(IActiveNearEndDecisionSource),
            typeof(IRuntimeLivenessView),
            typeof(NearEndEffectExecutor),
        ];
        Assert.All(requiredCollaborators, port => Assert.Contains(fields, field => field.FieldType == port));

        FieldInfo[] executorFields = typeof(NearEndEffectExecutor).GetFields(BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.DoesNotContain(executorFields, field => typeof(Delegate).IsAssignableFrom(field.FieldType));
        Assert.DoesNotContain(executorFields, field => field.FieldType == typeof(NearEndState));
        Assert.Contains(executorFields, field => field.FieldType == typeof(IPlaybackDuckingControl));
        Assert.Contains(executorFields, field => field.FieldType == typeof(IActiveNearEndSignalSink));
        Assert.Contains(executorFields, field => field.FieldType == typeof(INearEndRecognitionAudioSink));
    }

    [Fact]
    public void RenderAwarePipelineUsesImmutableSnapshotsAndExtractedTimelineResampler()
    {
        Assert.True(typeof(TimelinePairResampler).IsClass);
        Assert.DoesNotContain(
            typeof(RenderAwarePlaybackBargeInDetector).GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic),
            nested => nested.Name.Contains("Resampler", StringComparison.Ordinal));

        Type[] immutableSnapshots =
        [
            typeof(RenderAwareBargeInSnapshot),
            typeof(ActiveNearEndDiagnosticSnapshot),
            typeof(MainAudioObservation),
            typeof(ActiveNearEndProcessingState),
            typeof(NearEndSpeechOrigin),
            typeof(NearEndCleanupIntents),
            typeof(NearEndCaptureStart),
            typeof(NearEndCommitIntent),
            typeof(NearEndActivationIntent),
        ];
        foreach (Type type in immutableSnapshots)
        {
            Assert.True(type.IsValueType, type.FullName);
            Assert.All(
                type.GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public),
                field => Assert.True(field.IsInitOnly, $"{type.Name}.{field.Name} must be immutable."));
        }
    }

    [Fact]
    public void TimelineAndBufferComponentsAreBoundedAndStreamLocal()
    {
        Type[] boundedComponents =
        [
            typeof(BoundedFractionalRenderBuffer),
            typeof(CaptureTimelineReservoir),
            typeof(NearEndTimelineBuffer),
            typeof(TimelineMonoResampler),
            typeof(TimelinePairResampler),
        ];

        foreach (Type type in boundedComponents)
        {
            Assert.DoesNotContain(
                type.GetFields(BindingFlags.Instance | BindingFlags.NonPublic),
                field => field.FieldType == typeof(IAudioDuplexService) ||
                    field.FieldType == typeof(AssistantRuntime) ||
                    field.FieldType.Name.Contains("Dictionary", StringComparison.Ordinal));
        }
    }
}
