namespace VoiceBox.Assistant.SpeakerEnrollment;

public sealed class SpeakerEnrollmentOptions
{
    /// <summary>Clean segments to record. Default 5.</summary>
    public int CleanSegmentCount { get; set; } = 5;

    /// <summary>Double-talk segments to record; 0 skips the doubleTalkNearEnd bank. Default 2.</summary>
    public int DoubleTalkSegmentCount { get; set; } = 2;

    /// <summary>Independent wakeup-phrase segments to populate the wakeupPhrase secondary bank; 0 disables, or &gt;= 2 to enable. Default 3.</summary>
    public int WakeupPhraseSegmentCount { get; set; } = 3;

    /// <summary>Owner speech per wakeup-phrase segment (fits one natural wakeup call and >= 1 WeSpeaker 495ms window). Default 0.55s.</summary>
    public TimeSpan WakeupPhraseSpeech { get; set; } = TimeSpan.FromMilliseconds(550);

    /// <summary>
    /// Controlled A/B switch: when true, starts clean enrollment with <see cref="AdaptiveCleanInitialSegments"/> segments
    /// and automatically supplements up to <see cref="CleanSegmentCount"/> only when spread/agreement/confirmation is marginal.
    /// Default false (keeps full 5-segment baseline).
    /// </summary>
    public bool EnableAdaptiveCleanSupplement { get; set; }

    /// <summary>Initial clean segments recorded before checking adaptive early completion. Default 3.</summary>
    public int AdaptiveCleanInitialSegments { get; set; } = 3;

    /// <summary>Minimum pairwise P10 required to complete clean enrollment early under adaptive supplement mode. Default 0.60.</summary>
    public double MinAdaptiveCleanPairwiseP10 { get; set; } = 0.60;

    /// <summary>Maximum within-speaker spread allowed to complete clean enrollment early under adaptive supplement mode. Default 0.30.</summary>
    public double MaxAdaptiveCleanSpread { get; set; } = 0.30;

    /// <summary>Whether to record an extra independent double-talk confirmation segment in addition to the clean confirmation. Default false.</summary>
    public bool ConfirmDoubleTalkBank { get; set; }

    /// <summary>Owner speech per segment. Default 2.5s.</summary>
    public TimeSpan SegmentSpeech { get; set; } = TimeSpan.FromSeconds(2.5);

    /// <summary>Wall-clock budget for one segment attempt. Default 12s.</summary>
    public TimeSpan SegmentTimeout { get; set; } = TimeSpan.FromSeconds(12);

    /// <summary>Owner speech per independent confirmation segment. Default 2.5s.</summary>
    public TimeSpan ConfirmationSpeech { get; set; } = TimeSpan.FromSeconds(2.5);

    public int MaxAttemptsPerSegment { get; set; } = 3;

    /// <summary>Maximum targeted supplement rounds per stage when outlier removal drops below minimum retained segments. Default 2.</summary>
    public int MaxTargetedSupplementsPerStage { get; set; } = 2;

    public int MinCleanSegmentsRetained { get; set; } = 4;

    public int MinDoubleTalkSegmentsRetained { get; set; } = 2;

    /// <summary>Minimum separate retained segments to select before suppressing duplicate directions, when available. Default 2.</summary>
    public int MinPrototypesPerBank { get; set; } = 2;

    /// <summary>Maximum representative prototypes; duplicate directions may leave slots unused. Default 4.</summary>
    public int MaxPrototypesPerBank { get; set; } = 4;

    public float MinimumRms { get; set; } = 0.005f;

    public double MaxClippingRatio { get; set; } = 0.002;

    public double MaxDcOffset { get; set; } = 0.02;

    /// <summary>Minimum energy-gated active speech ratio within collected speech runs (excludes pre-speech wait). Default 0.55.</summary>
    public double MinSpeechRatio { get; set; } = 0.55;

    /// <summary>Maximum intra-utterance silence bridged within one contiguous run; longer pauses split into separate runs. Default 150ms.</summary>
    public TimeSpan MaxBridgeSilence { get; set; } = TimeSpan.FromMilliseconds(150);

    /// <summary>Minimum estimated speech-to-noise ratio in dB for clean segments when a non-speech noise floor is observed. Default 6 dB.</summary>
    public double MinCleanSnrDb { get; set; } = 6.0;

    /// <summary>Minimum non-speech probability frames required before evaluating background noise floor. Default 10.</summary>
    public int MinNoiseFloorFrames { get; set; } = 10;

    /// <summary>Double-talk segments must have render active for at least this share of their frames. Default 0.7.</summary>
    public double MinRenderActiveRatio { get; set; } = 0.7;

    /// <summary>Minimum median cosine similarity between a segment's own windows. Default 0.3.</summary>
    public double MinWithinSegmentSimilarity { get; set; } = 0.3;

    /// <summary>Minimum inter-segment agreement / LOOCV similarity for enrollment outlier screening (decoupled from online match threshold). Default 0.40.</summary>
    public double MinSegmentAgreement { get; set; } = 0.40;

    /// <summary>Minimum cosine similarity between double-talk and clean bank centroids when double-talk is not separately confirmed. Default 0.35.</summary>
    public double MinCrossBankSimilarity { get; set; } = 0.35;

    /// <summary>Outlier rule: <c>score &lt; median - OutlierMadMultiplier * max(MAD, OutlierMadFloor)</c>.</summary>
    public double OutlierMadMultiplier { get; set; } = 3.0;

    public double OutlierMadFloor { get; set; } = 0.02;

    /// <summary>Render RMS above which a duplex frame counts as "render active" during double-talk.</summary>
    public float RenderActiveRms { get; set; } = 0.01f;

    /// <summary>Maximum capture timeline duration to wait for playback render to become active during double-talk. Default 4s.</summary>
    public TimeSpan DoubleTalkRenderStartTimeout { get; set; } = TimeSpan.FromSeconds(4);

    /// <summary>AEC convergence period counted from actual detected render activity; early user speech opens collection immediately. Default 600ms.</summary>
    public TimeSpan DoubleTalkAecConvergenceDelay { get; set; } = TimeSpan.FromMilliseconds(600);
}
