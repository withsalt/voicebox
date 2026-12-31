namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

/// <summary>授权打断后的不可变采集计划：可立即携带预卷快照，或在主链路到达 <see cref="StartSample"/> 后延时激活。</summary>
internal readonly record struct NearEndCapturePlan(
    long StreamEpoch,
    long StartSample,
    string Source,
    bool EndpointVadCandidate,
    bool PreferEndpointVadStart,
    bool Ready);