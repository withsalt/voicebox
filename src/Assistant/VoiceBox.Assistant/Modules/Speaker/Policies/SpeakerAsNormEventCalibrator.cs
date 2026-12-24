using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Event-level shared FAR budget and cross-corpus conservative threshold calibrator for per-prototype
/// AS-Norm. Allocates a bounded fraction (default 1/5) of the event FAR budget to early-window passes,
/// deducts already-accepted impostors before solving the late threshold (preventing independent-OR
/// FAR inflation), and takes the stricter threshold across independent development corpora.
/// </summary>
internal static class SpeakerAsNormEventCalibrator
{
    private const float ThresholdEpsilon = 1e-6f;

    public static SpeakerAsNormEventCalibration CalibrateCrossCorpus(
        IReadOnlyList<IReadOnlyList<SpeakerAsNormEventTrial>> devCorpora,
        double targetDevFar = 0.005,
        double earlyFarShare = 0.20)
    {
        ArgumentNullException.ThrowIfNull(devCorpora);
        if (devCorpora.Count == 0)
            throw new ArgumentException("At least one development corpus is required.", nameof(devCorpora));
        if (!double.IsFinite(targetDevFar) || targetDevFar is <= 0 or >= 1)
            throw new ArgumentOutOfRangeException(nameof(targetDevFar));
        if (!double.IsFinite(earlyFarShare) || earlyFarShare is <= 0 or >= 1)
            throw new ArgumentOutOfRangeException(nameof(earlyFarShare));

        // Pass 1: Solve early threshold on each corpus and keep the strictest (max) threshold.
        float earlyThreshold = float.NegativeInfinity;
        for (int c = 0; c < devCorpora.Count; c++)
        {
            IReadOnlyList<SpeakerAsNormEventTrial> corpus = devCorpora[c];
            List<float> earlyImpostors = CollectImpostorScores(corpus, earlyOnly: true, earlyThreshold: float.PositiveInfinity);
            if (earlyImpostors.Count == 0)
                throw new ArgumentException($"Development corpus #{c} has no finite impostor trials.", nameof(devCorpora));

            int maxTotalFa = (int)Math.Floor(earlyImpostors.Count * targetDevFar);
            int maxEarlyFa = (int)Math.Floor(maxTotalFa * earlyFarShare);
            float corpusEarly = SolveThresholdForMaxFalseAccepts(earlyImpostors, maxEarlyFa);
            if (corpusEarly > earlyThreshold)
                earlyThreshold = corpusEarly;
        }

        // Pass 2: On each corpus's remaining impostors (not falsely accepted early), solve late threshold
        // under the remaining FAR budget and keep the strictest (max) threshold across corpora.
        float lateThreshold = float.NegativeInfinity;
        for (int c = 0; c < devCorpora.Count; c++)
        {
            IReadOnlyList<SpeakerAsNormEventTrial> corpus = devCorpora[c];
            int totalImpostors = 0;
            int alreadyAcceptedEarly = 0;
            var remainingFinalImpostors = new List<float>();
            for (int i = 0; i < corpus.Count; i++)
            {
                SpeakerAsNormEventTrial t = corpus[i];
                if (t.IsTarget)
                    continue;
                totalImpostors++;
                if (float.IsFinite(t.EarlyScore) && t.EarlyScore >= earlyThreshold)
                    alreadyAcceptedEarly++;
                else if (float.IsFinite(t.FinalScore))
                    remainingFinalImpostors.Add(t.FinalScore);
            }

            int maxTotalFa = (int)Math.Floor(totalImpostors * targetDevFar);
            int remainingBudget = Math.Max(0, maxTotalFa - alreadyAcceptedEarly);
            float corpusLate = remainingFinalImpostors.Count > 0
                ? SolveThresholdForMaxFalseAccepts(remainingFinalImpostors, remainingBudget)
                : earlyThreshold;
            if (corpusLate > lateThreshold)
                lateThreshold = corpusLate;
        }

        List<SpeakerAsNormEventTrial> combinedDev = devCorpora.SelectMany(static c => c).ToList();
        return EvaluateFrozen(combinedDev, earlyThreshold, lateThreshold, targetDevFar, earlyFarShare);
    }

    public static SpeakerAsNormEventCalibration EvaluateFrozen(
        IReadOnlyList<SpeakerAsNormEventTrial> trials,
        float earlyThreshold,
        float lateThreshold,
        double targetDevFar = 0.005,
        double earlyFarShare = 0.20)
    {
        ArgumentNullException.ThrowIfNull(trials);
        int targets = 0, targetRejects = 0, targetEarlyAccepts = 0;
        int impostors = 0, impostorAccepts = 0;

        for (int i = 0; i < trials.Count; i++)
        {
            SpeakerAsNormEventTrial t = trials[i];
            bool earlyPass = float.IsFinite(t.EarlyScore) && t.EarlyScore >= earlyThreshold;
            bool finalPass = !earlyPass && float.IsFinite(t.FinalScore) && t.FinalScore >= lateThreshold;
            bool accepted = earlyPass || finalPass;

            if (t.IsTarget)
            {
                targets++;
                if (earlyPass)
                    targetEarlyAccepts++;
                if (!accepted)
                    targetRejects++;
            }
            else
            {
                impostors++;
                if (accepted)
                    impostorAccepts++;
            }
        }

        double frr = targets > 0 ? targetRejects / (double)targets : 0;
        double far = impostors > 0 ? impostorAccepts / (double)impostors : 0;
        double earlyRate = targets > 0 ? targetEarlyAccepts / (double)targets : 0;
        return new SpeakerAsNormEventCalibration(earlyThreshold, lateThreshold, targetDevFar, earlyFarShare, frr, far, earlyRate, targets, impostors);
    }

    private static List<float> CollectImpostorScores(IReadOnlyList<SpeakerAsNormEventTrial> corpus, bool earlyOnly, float earlyThreshold)
    {
        var scores = new List<float>();
        for (int i = 0; i < corpus.Count; i++)
        {
            SpeakerAsNormEventTrial t = corpus[i];
            if (t.IsTarget)
                continue;
            float s = earlyOnly ? t.EarlyScore : t.FinalScore;
            if (float.IsFinite(s) && (earlyOnly || !(float.IsFinite(t.EarlyScore) && t.EarlyScore >= earlyThreshold)))
                scores.Add(s);
        }
        return scores;
    }

    private static float SolveThresholdForMaxFalseAccepts(List<float> impostorScores, int maxFalseAccepts)
    {
        impostorScores.Sort(); // ascending
        int n = impostorScores.Count;
        if (maxFalseAccepts <= 0)
            return impostorScores[n - 1] + ThresholdEpsilon;
        if (maxFalseAccepts >= n)
            return impostorScores[0] - ThresholdEpsilon;

        // Keep at most maxFalseAccepts scores >= threshold: threshold sits strictly above impostorScores[n - 1 - maxFalseAccepts].
        int boundaryIndex = n - 1 - maxFalseAccepts;
        float below = impostorScores[boundaryIndex];
        float above = impostorScores[boundaryIndex + 1];
        return above > below ? 0.5f * (below + above) : below + ThresholdEpsilon;
    }
}
