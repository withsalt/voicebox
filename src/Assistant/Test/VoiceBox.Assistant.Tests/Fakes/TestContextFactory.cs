using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Lifecycle;

namespace VoiceBox.Assistant.Tests.Fakes;

internal static class TestContextFactory
{
    public static AssistantContext CreateAssistantContext(
        TimeProvider? time = null,
        PcmFormat? format = null,
        IRuntimeTaskTracker? tasks = null,
        AssistantStopSignal? stopSignal = null)
        => new(
            format ?? new PcmFormat(16000, 1),
            time ?? new ManualTimeProvider(),
            NullLoggerFactory.Instance,
            tasks ?? new AssistantTaskSupervisor(NullLogger.Instance),
            stopSignal ?? new AssistantStopSignal());

    public static RuntimeContext CreateRuntimeContext(
        AssistantContext? assistant = null,
        StateStore? state = null,
        AudioBuffer? audioBuffer = null,
        InputGate? inputGate = null,
        ControlChannel? control = null,
        AssistantStopSignal? stopSignal = null)
    {
        AssistantStopSignal effectiveStop = stopSignal ?? new AssistantStopSignal();
        AssistantContext effectiveAssistant = assistant ?? CreateAssistantContext(stopSignal: effectiveStop);
        StateStore effectiveState = state ?? new StateStore();
        AudioBuffer effectiveBuffer = audioBuffer ?? new AudioBuffer(effectiveAssistant.AudioFormat.SampleRate * 4);
        InputGate effectiveGate = inputGate ?? new InputGate();
        var faults = new RuntimeFaultSignal(effectiveState, effectiveGate, effectiveStop, NullLogger.Instance);
        ControlChannel effectiveControl = control ?? new ControlChannel();
        return new RuntimeContext(effectiveAssistant, effectiveState, effectiveBuffer, effectiveGate, faults, effectiveControl);
    }
}
