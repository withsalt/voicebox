using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Contracts;

namespace VoiceBox.Assistant.Composition.Wiring.Models;

/// <summary>
/// Optional internal test and benchmark overrides passed from <c>VoiceAssistantBuilder.BuildForBenchmark</c>
/// into composition wiring without duplicating facade constructors or factory parameter lists.
/// </summary>
internal sealed record AssistantRuntimeOverrides(
    TimeProvider? TimeProvider = null,
    VoiceAssistantBenchmarkProbe? BenchmarkProbe = null,
    IPlaybackBargeInDetectorFactory? PlaybackBargeInDetectorFactory = null,
    ISpeakerModuleFactory? SpeakerModuleFactory = null);
