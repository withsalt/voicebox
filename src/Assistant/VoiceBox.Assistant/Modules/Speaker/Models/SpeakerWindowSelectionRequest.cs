namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Pure selection parameters supplied to an <see cref="Contracts.ISpeakerWindowSelectionStrategy"/>.</summary>
internal readonly record struct SpeakerWindowSelectionRequest(
    long CandidateStartSample,
    long CandidateEndSampleExclusive,
    bool HasFocusInterval,
    long FocusStartSample,
    long FocusEndSampleExclusive,
    int TargetWindowCount);
