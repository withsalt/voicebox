using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct DtdFrameResult(
    DtdProcessBatch Batch,
    BargeInDecision Decision,
    RenderAwareBargeInSnapshot Snapshot,
    int ResolvedQualityCount,
    int LinearAecHopCount);
