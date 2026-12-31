using VoiceBox.Assistant.Capabilities.Speaker.Models;

namespace VoiceBox.Assistant.SpeakerEnrollment;

public sealed class SpeakerEnrollmentOptions
{
    /// <summary>Clean segments to record. Default 5.</summary>
    public int CleanSegmentCount { get; set; } = 5;

    /// <summary>Double-talk segments to record; 0 skips the doubleTalkNearEnd bank. Default 2.</summary>
    public int DoubleTalkSegmentCount { get; set; } = 2;

    /// <summary>Independent wakeup-phrase segments to populate the wakeupPhrase secondary bank; 0 disables, or &gt;= 2 to enable. Default 3.</summary>
    public int WakeupPhraseSegmentCount { get; set; } = 3;

    /// <summary>Owner speech per wakeup-phrase segment. Default 0.55s.</summary>
    public TimeSpan WakeupPhraseDuration { get; set; } = TimeSpan.FromMilliseconds(550);

    /// <summary>Whether to record an extra independent double-talk confirmation segment in addition to the clean confirmation. Default false.</summary>
    public bool EnableDoubleTalkConfirmation { get; set; }

    /// <summary>Owner speech per segment. Default 2.5s.</summary>
    public TimeSpan SegmentDuration { get; set; } = TimeSpan.FromSeconds(2.5);

    /// <summary>Wall-clock budget for one segment attempt. Default 12s.</summary>
    public TimeSpan SegmentTimeout { get; set; } = TimeSpan.FromSeconds(12);

    /// <summary>Owner speech per independent confirmation segment. Default 2.5s.</summary>
    public TimeSpan ConfirmationDuration { get; set; } = TimeSpan.FromSeconds(2.5);

    public int MaxAttemptsPerSegment { get; set; } = 3;

    /// <summary>Maximum targeted supplement rounds per stage when outlier removal drops below minimum retained segments. Default 2.</summary>
    public int MaxTargetedSupplementsPerStage { get; set; } = 2;

    public int MinCleanSegmentsRetained { get; set; } = 4;

    public int MinDoubleTalkSegmentsRetained { get; set; } = 2;

    /// <summary>Minimum separate retained segments to select before suppressing duplicate directions, when available. Default 2.</summary>
    public int MinPrototypesPerBank { get; set; } = 2;

    /// <summary>Maximum representative prototypes; duplicate directions may leave slots unused. Default 4.</summary>
    public int MaxPrototypesPerBank { get; set; } = 4;

    public float MinRms { get; set; } = 0.005f;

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

    /// <summary>Minimum inter-segment agreement / LOOCV similarity for enrollment outlier screening. Default 0.40.</summary>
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

    /// <summary>注册新用户时是否与同目录内其他已注册用户做跨用户声纹碰撞检测，防止同一人多号或声线高度重叠。默认 true。</summary>
    public bool EnableCrossUserCollisionCheck { get; set; } = true;

    /// <summary>
    /// 跨用户碰撞拦截线相对单讲阈值的偏移量（拦截线 = max(1.5, Thresholds.SingleTalk - offset)）。
    /// 交叉 AS-Norm Z-score 大于等于拦截线时直接拒绝注册。默认 0.50。
    /// </summary>
    public float CollisionRejectMargin { get; set; } = 0.50f;

    /// <summary>跨用户碰撞警戒带宽（警戒线 = 拦截线 - margin），落在警戒带内允许注册但在结果中输出碰撞警告。默认 0.75。</summary>
    public float CollisionWarningMargin { get; set; } = 0.75f;

    internal void Validate(string paramName = "enrollmentOptions")
    {
        if (CleanSegmentCount < 1)
            throw new ArgumentException("CleanSegmentCount must be >= 1.", paramName);
        if (DoubleTalkSegmentCount < 0)
            throw new ArgumentException("DoubleTalkSegmentCount must be >= 0.", paramName);
        if (WakeupPhraseSegmentCount != 0 && WakeupPhraseSegmentCount < SpeakerPrototypeBank.MinPrototypes)
            throw new ArgumentException($"WakeupPhraseSegmentCount must be 0 or >= {SpeakerPrototypeBank.MinPrototypes}.", paramName);
        if (WakeupPhraseDuration <= TimeSpan.Zero || SegmentDuration <= TimeSpan.Zero || ConfirmationDuration <= TimeSpan.Zero)
            throw new ArgumentException("SegmentDuration, WakeupPhraseDuration, and ConfirmationDuration must be > 0.", paramName);
        if (SegmentTimeout < SegmentDuration || SegmentTimeout < ConfirmationDuration || SegmentTimeout < WakeupPhraseDuration)
            throw new ArgumentException("SegmentTimeout must be >= SegmentDuration, WakeupPhraseDuration, and ConfirmationDuration.", paramName);
        if (MaxAttemptsPerSegment < 1)
            throw new ArgumentException("MaxAttemptsPerSegment must be >= 1.", paramName);
        if (MaxTargetedSupplementsPerStage < 0)
            throw new ArgumentException("MaxTargetedSupplementsPerStage must be >= 0.", paramName);
        if (MinCleanSegmentsRetained < SpeakerPrototypeBank.MinPrototypes || MinCleanSegmentsRetained > CleanSegmentCount)
            throw new ArgumentException($"MinCleanSegmentsRetained must be within [{SpeakerPrototypeBank.MinPrototypes}, CleanSegmentCount].", paramName);
        if (DoubleTalkSegmentCount > 0
            && (MinDoubleTalkSegmentsRetained < SpeakerPrototypeBank.MinPrototypes || MinDoubleTalkSegmentsRetained > DoubleTalkSegmentCount))
            throw new ArgumentException(
                $"MinDoubleTalkSegmentsRetained must be within [{SpeakerPrototypeBank.MinPrototypes}, DoubleTalkSegmentCount].",
                paramName);
        if (MaxPrototypesPerBank < MinPrototypesPerBank
            || MinPrototypesPerBank < SpeakerPrototypeBank.MinPrototypes
            || MaxPrototypesPerBank > SpeakerPrototypeBank.MaxPrototypes)
            throw new ArgumentException("Prototype counts must satisfy 2 <= Min <= Max <= 8.", paramName);
        if (!float.IsFinite(MinRms) || MinRms < 0f || !float.IsFinite(RenderActiveRms) || RenderActiveRms < 0f)
            throw new ArgumentException("MinRms and RenderActiveRms must be finite and >= 0.", paramName);
        if (!double.IsFinite(MaxClippingRatio) || MaxClippingRatio is < 0 or > 1 || !double.IsFinite(MaxDcOffset) || MaxDcOffset < 0)
            throw new ArgumentException("MaxClippingRatio must be in [0, 1] and MaxDcOffset >= 0.", paramName);
        if (!double.IsFinite(MinSpeechRatio) || MinSpeechRatio is < 0 or > 1 || !double.IsFinite(MinRenderActiveRatio) || MinRenderActiveRatio is < 0 or > 1)
            throw new ArgumentException("MinSpeechRatio and MinRenderActiveRatio must be within [0, 1].", paramName);
        if (MaxBridgeSilence < TimeSpan.Zero || DoubleTalkRenderStartTimeout < TimeSpan.Zero || DoubleTalkAecConvergenceDelay < TimeSpan.Zero)
            throw new ArgumentException("Durations must be >= 0.", paramName);
        if (!double.IsFinite(MinCleanSnrDb) || MinNoiseFloorFrames < 1)
            throw new ArgumentException("MinCleanSnrDb must be finite and MinNoiseFloorFrames >= 1.", paramName);
        if (!double.IsFinite(MinWithinSegmentSimilarity) || MinWithinSegmentSimilarity is < -1 or > 1
            || !double.IsFinite(MinSegmentAgreement) || MinSegmentAgreement is < -1 or > 1
            || !double.IsFinite(MinCrossBankSimilarity) || MinCrossBankSimilarity is < -1 or > 1)
            throw new ArgumentException("Similarity thresholds must be finite and within [-1, 1].", paramName);
        if (!double.IsFinite(OutlierMadMultiplier) || OutlierMadMultiplier < 0 || !double.IsFinite(OutlierMadFloor) || OutlierMadFloor < 0)
            throw new ArgumentException("OutlierMadMultiplier and OutlierMadFloor must be finite and >= 0.", paramName);
        if (!float.IsFinite(CollisionRejectMargin) || CollisionRejectMargin < 0f
            || !float.IsFinite(CollisionWarningMargin) || CollisionWarningMargin < 0f)
        {
            throw new ArgumentException("Collision check margins must be finite and >= 0.", paramName);
        }
    }
}
