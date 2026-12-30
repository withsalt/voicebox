namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Resumable snapshot of accepted segments and confirmation results retained across failed
/// enrollment attempts. Data carrier only; stage sequencing remains in the coordinator.
/// </summary>
internal sealed class SpeakerEnrollmentCheckpoint
{
    public List<SpeakerProfileBuilder.SegmentEmbedding> Clean { get; } = [];
    public List<SpeakerProfileBuilder.SegmentEmbedding> WakeupPhrase { get; } = [];
    public List<SpeakerProfileBuilder.SegmentEmbedding> DoubleTalk { get; } = [];
    public SpeakerEnrollmentStage NextStage { get; set; } = SpeakerEnrollmentStage.CleanEnrollment;
    public int NextIndex { get; set; }
    public int RetriedSegments { get; set; }
    public bool CleanConfirmationPassed { get; set; }
    public double CleanConfirmationScore { get; set; }
    public bool DoubleTalkConfirmationPassed { get; set; }
    public double DoubleTalkConfirmationScore { get; set; }

    public SpeakerEnrollmentResumeInfo ToResumeInfo() => new(NextStage, NextIndex, Clean.Count, DoubleTalk.Count, CleanConfirmationPassed, WakeupPhrase.Count);

    public int RemoveSegments(SpeakerEnrollmentCondition condition, IReadOnlyCollection<SpeakerProfileBuilder.SegmentEmbedding> outliers)
    {
        ArgumentNullException.ThrowIfNull(outliers);
        if (outliers.Count == 0)
            return 0;

        List<SpeakerProfileBuilder.SegmentEmbedding> list = condition switch
        {
            SpeakerEnrollmentCondition.Clean => Clean,
            SpeakerEnrollmentCondition.WakeupPhrase => WakeupPhrase,
            _ => DoubleTalk,
        };
        var toRemove = new HashSet<SpeakerProfileBuilder.SegmentEmbedding>(outliers, ReferenceEqualityComparer.Instance);
        int removed = list.RemoveAll(s => toRemove.Contains(s));
        if (removed > 0)
        {
            if (condition == SpeakerEnrollmentCondition.Clean)
            {
                CleanConfirmationPassed = false;
                CleanConfirmationScore = 0;
            }
            else if (condition == SpeakerEnrollmentCondition.DoubleTalk)
            {
                DoubleTalkConfirmationPassed = false;
                DoubleTalkConfirmationScore = 0;
            }
        }
        return removed;
    }

    public SpeakerEnrollmentCheckpoint Clone()
    {
        var copy = new SpeakerEnrollmentCheckpoint
        {
            NextStage = NextStage,
            NextIndex = NextIndex,
            RetriedSegments = RetriedSegments,
            CleanConfirmationPassed = CleanConfirmationPassed,
            CleanConfirmationScore = CleanConfirmationScore,
            DoubleTalkConfirmationPassed = DoubleTalkConfirmationPassed,
            DoubleTalkConfirmationScore = DoubleTalkConfirmationScore,
        };
        copy.Clean.AddRange(Clean);
        copy.WakeupPhrase.AddRange(WakeupPhrase);
        copy.DoubleTalk.AddRange(DoubleTalk);
        return copy;
    }
}
