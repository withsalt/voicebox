using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Enrollment;

/// <summary>
/// Resumable snapshot of accepted segments and confirmation results retained across failed
/// enrollment attempts. Data carrier only; stage sequencing remains in the coordinator.
/// </summary>
internal sealed class SpeakerEnrollmentCheckpoint
{
    public List<SpeakerEnrollmentSegmentEmbedding> Clean { get; } = [];
    public List<SpeakerEnrollmentSegmentEmbedding> DoubleTalk { get; } = [];
    public SpeakerEnrollmentStage NextStage { get; set; } = SpeakerEnrollmentStage.CleanEnrollment;
    public int NextIndex { get; set; }
    public int RetriedSegments { get; set; }
    public bool CleanConfirmationPassed { get; set; }
    public double CleanConfirmationScore { get; set; }
    public bool DoubleTalkConfirmationPassed { get; set; }
    public double DoubleTalkConfirmationScore { get; set; }

    public SpeakerEnrollmentResumeInfo ToResumeInfo() => new(NextStage, NextIndex, Clean.Count, DoubleTalk.Count, CleanConfirmationPassed);

    public void ResetCleanForRebuild()
    {
        Clean.Clear();
        CleanConfirmationPassed = false;
        CleanConfirmationScore = 0;
    }

    public void ResetDoubleTalkForRebuild()
    {
        DoubleTalk.Clear();
        CleanConfirmationPassed = false;
        CleanConfirmationScore = 0;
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
        copy.DoubleTalk.AddRange(DoubleTalk);
        return copy;
    }
}
