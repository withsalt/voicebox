using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Evaluation;

internal static class SpeakerMetricsCalculator
{
    private const double MinDcfPriorTarget = 0.05;
    private const double MinDcfCostMiss = 1.0;
    private const double MinDcfCostFa = 1.0;
    private const double Z95 = 1.959963984540054;
    private const int ClusterBootstrapIterations = 1000;

    public static SpeakerSliceMetrics Compute(string sliceName, IReadOnlyList<SpeakerTrialResult> trials)
    {
        int total = trials.Count;
        int errorCount = 0;
        int unavailableCount = 0;
        int insufficientCount = 0;
        int validScoredCount = 0;
        int policyVsScoreMismatch = 0;
        int posCount = 0;
        int negCount = 0;
        int tp = 0;
        int fn = 0;
        int fp = 0;
        int tn = 0;
        int gatedTp = 0;
        int gatedFp = 0;
        int jointDtdSpeakerFp = 0;
        int totalFaEvents = 0;
        double negExposureSec = 0;
        double totalExposedSec = 0;
        long totalInferences = 0;
        double totalInferenceMs = 0;
        double maxInferenceMs = 0;

        var clusters = new HashSet<string>(StringComparer.Ordinal);
        var posScores = new List<double>();
        var negScores = new List<double>();
        var posEarlyScores = new List<double>();
        var negEarlyScores = new List<double>();
        var ttvValues = new List<double>();
        var ttvE2eValues = new List<double>();
        var ttrValues = new List<double>();
        var ownerStats = new Dictionary<string, (int PosTotal, int PosHit, int NegTotal, int NegHit)>(StringComparer.Ordinal);
        int ttvCensored = 0;
        int early400 = 0;
        int early600 = 0;
        int early800 = 0;

        for (int i = 0; i < trials.Count; i++)
        {
            SpeakerTrialResult t = trials[i];
            clusters.Add(t.ClusterId);
            totalExposedSec += Math.Max(0, t.ExposedAudioSeconds);
            totalInferences += Math.Max(0, t.InferencesCompleted);
            totalInferenceMs += Math.Max(0, t.InferencesCompleted) * Math.Max(0, t.AverageInferenceMs);
            if (t.MaxInferenceMs > maxInferenceMs)
                maxInferenceMs = t.MaxInferenceMs;

            bool hasError = !string.IsNullOrWhiteSpace(t.Error);
            bool isUnavailable = string.Equals(t.Status, "Unavailable", StringComparison.OrdinalIgnoreCase);
            bool isInsufficient = string.Equals(t.Status, "InsufficientEvidence", StringComparison.OrdinalIgnoreCase);
            if (hasError) errorCount++;
            if (isUnavailable) unavailableCount++;
            if (isInsufficient) insufficientCount++;

            // Conditional ROC strictly excludes failed/expired/zero-window trials so 0.0 failure placeholders never distort curves!
            bool hasValidScore = !hasError && !isUnavailable && t.ObservedWindows > 0 && float.IsFinite(t.FinalScore);
            if (hasValidScore)
            {
                validScoredCount++;
                if (float.IsFinite(t.Threshold) && (t.FinalScore >= t.Threshold) != t.Accepted)
                    policyVsScoreMismatch++;
            }

            ownerStats.TryGetValue(t.OwnerId, out var os);
            if (t.IsTargetOwner)
            {
                posCount++;
                os.PosTotal++;
                if (t.Accepted)
                {
                    tp++;
                    os.PosHit++;
                    double ttv = t.TimeToVerifyMs ?? double.PositiveInfinity;
                    double ttvE2e = t.TimeToVerifyEndToEndMs ?? ttv;
                    ttvValues.Add(ttv);
                    ttvE2eValues.Add(ttvE2e);
                    if (ttv <= 400.0) early400++;
                    if (ttv <= 600.0) early600++;
                    if (ttv <= 800.0) early800++;
                }
                else
                {
                    fn++;
                    ttvCensored++;
                    ttvValues.Add(double.PositiveInfinity);
                    ttvE2eValues.Add(double.PositiveInfinity);
                }

                if (t.GatedAccepted)
                    gatedTp++;

                if (hasValidScore)
                    posScores.Add(t.FinalScore);
                if (!hasError && !isUnavailable && t.ObservedWindows > 0 && float.IsFinite(t.EarlyScore))
                    posEarlyScores.Add(t.EarlyScore);
            }
            else
            {
                negCount++;
                os.NegTotal++;
                negExposureSec += Math.Max(0, t.ExposedAudioSeconds);
                totalFaEvents += Math.Max(0, t.FalseAcceptEventCount > 0 ? t.FalseAcceptEventCount : (t.Accepted ? 1 : 0));
                if (t.Accepted)
                {
                    fp++;
                    os.NegHit++;
                    if (t.DtdTriggeredInterrupt)
                        jointDtdSpeakerFp++;
                }
                else
                {
                    tn++;
                    if (t.TimeToRejectMs.HasValue && double.IsFinite(t.TimeToRejectMs.Value))
                        ttrValues.Add(t.TimeToRejectMs.Value);
                }

                if (t.GatedAccepted)
                    gatedFp++;

                if (hasValidScore)
                    negScores.Add(t.FinalScore);
                if (!hasError && !isUnavailable && t.ObservedWindows > 0 && float.IsFinite(t.EarlyScore))
                    negEarlyScores.Add(t.EarlyScore);
            }
            ownerStats[t.OwnerId] = os;
        }

        double tpr = posCount > 0 ? tp / (double)posCount : 0;
        double frr = posCount > 0 ? fn / (double)posCount : 0;
        double far = negCount > 0 ? fp / (double)negCount : 0;
        (double tprLo, double tprHi) = WilsonInterval(tp, posCount);
        (double farLo, double farHi) = WilsonInterval(fp, negCount);

        double? macroOwnerTpr = ComputeMacroOwnerRate(ownerStats, forPositive: true);
        double? macroOwnerFar = ComputeMacroOwnerRate(ownerStats, forPositive: false);
        (double? tprBootLo, double? tprBootHi) = ComputeClusterBootstrapCi(ownerStats, forPositive: true, sliceName);
        (double? farBootLo, double? farBootHi) = ComputeClusterBootstrapCi(ownerStats, forPositive: false, sliceName);

        double? eer = null;
        double? frrAtFar05 = null;
        double? thAtFar05 = null;
        double? frrAtFar10 = null;
        double? thAtFar10 = null;
        double? minDcf = null;
        double? optThAtMinDcf = null;

        if (posScores.Count > 0 && negScores.Count > 0)
        {
            ComputeRocMetrics(
                posScores,
                negScores,
                out double computedEer,
                out double f05,
                out double t05,
                out double f10,
                out double t10,
                out double dcf,
                out double optTh);
            eer = computedEer;
            frrAtFar05 = f05;
            thAtFar05 = t05;
            frrAtFar10 = f10;
            thAtFar10 = t10;
            minDcf = dcf;
            optThAtMinDcf = optTh;
        }

        double? earlyEer = null;
        if (posEarlyScores.Count > 0 && negEarlyScores.Count > 0)
        {
            ComputeRocMetrics(posEarlyScores, negEarlyScores, out double eEer, out _, out _, out _, out _, out _, out _);
            earlyEer = eEer;
        }

        double negHours = negExposureSec / 3600.0;
        double? faPerHour = negHours > 0 ? fp / negHours : null;
        double? faPerHourUpper = negHours > 0 ? Poisson95UpperBound(fp) / negHours : null;
        double? eventFaPerHour = negHours > 0 ? totalFaEvents / negHours : null;
        double? eventFaPerHourUpper = negHours > 0 ? Poisson95UpperBound(totalFaEvents) / negHours : null;
        double? jointFar = negCount > 0 ? jointDtdSpeakerFp / (double)negCount : null;

        double meanInfPerTrial = total > 0 ? totalInferences / (double)total : 0;
        double meanInfMs = totalInferences > 0 ? totalInferenceMs / totalInferences : 0;
        double speakerRtf = totalExposedSec > 0 ? (totalInferenceMs / 1000.0) / totalExposedSec : 0;

        return new SpeakerSliceMetrics(
            SliceName: sliceName,
            TotalTrials: total,
            PositiveTrials: posCount,
            NegativeTrials: negCount,
            ClusterCount: clusters.Count,
            ErrorCount: errorCount,
            UnavailableCount: unavailableCount,
            TruePositives: tp,
            FalseNegatives: fn,
            FalsePositives: fp,
            TrueNegatives: tn,
            Tpr: tpr,
            TprWilsonLow: tprLo,
            TprWilsonHigh: tprHi,
            Frr: frr,
            Far: far,
            FarWilsonLow: farLo,
            FarWilsonHigh: farHi,
            Eer: eer,
            FrrAtFar05: frrAtFar05,
            ThresholdAtFar05: thAtFar05,
            FrrAtFar10: frrAtFar10,
            ThresholdAtFar10: thAtFar10,
            MinDcf: minDcf,
            OptimalThresholdAtMinDcf: optThAtMinDcf,
            EarlyEer: earlyEer,
            TtvP50Ms: RightCensoredQuantile(ttvValues, 0.50),
            TtvP90Ms: RightCensoredQuantile(ttvValues, 0.90),
            TtvP95Ms: RightCensoredQuantile(ttvValues, 0.95),
            TtvE2eP50Ms: RightCensoredQuantile(ttvE2eValues, 0.50),
            TtvE2eP95Ms: RightCensoredQuantile(ttvE2eValues, 0.95),
            TtvCensoredCount: ttvCensored,
            EarlyAccept400MsRate: posCount > 0 ? early400 / (double)posCount : 0,
            EarlyAccept600MsRate: posCount > 0 ? early600 / (double)posCount : 0,
            EarlyAccept800MsRate: posCount > 0 ? early800 / (double)posCount : 0,
            TtrP50Ms: FiniteQuantile(ttrValues, 0.50),
            TtrP95Ms: FiniteQuantile(ttrValues, 0.95),
            NegativeExposureHours: negHours,
            FalseAcceptsPerHour: faPerHour,
            FalseAcceptsPerHourPoisson95Upper: faPerHourUpper,
            JointDtdSpeakerFar: jointFar,
            MeanInferencesPerTrial: meanInfPerTrial,
            MeanInferenceMs: meanInfMs,
            MaxInferenceMs: maxInferenceMs,
            SpeakerRtf: speakerRtf,
            ValidScoredTrials: validScoredCount,
            ValidScoreCoverage: total > 0 ? validScoredCount / (double)total : 0,
            InsufficientEvidenceCount: insufficientCount,
            PolicyVsScoreMismatchCount: policyVsScoreMismatch,
            GatedTpr: posCount > 0 ? gatedTp / (double)posCount : null,
            GatedFar: negCount > 0 ? gatedFp / (double)negCount : null,
            MacroOwnerTpr: macroOwnerTpr,
            MacroOwnerFar: macroOwnerFar,
            TprClusterBootstrapLow: tprBootLo,
            TprClusterBootstrapHigh: tprBootHi,
            FarClusterBootstrapLow: farBootLo,
            FarClusterBootstrapHigh: farBootHi,
            TotalFalseAcceptEvents: totalFaEvents,
            EventFalseAcceptsPerHour: eventFaPerHour,
            EventFalseAcceptsPerHourPoisson95Upper: eventFaPerHourUpper);
    }

    public static IReadOnlyList<SpeakerSliceMetrics> BuildScenarioSlices(IReadOnlyList<SpeakerTrialResult> trials)
    {
        var slices = new List<SpeakerSliceMetrics>();
        foreach (SpeakerScenarioCategory cat in Enum.GetValues<SpeakerScenarioCategory>())
        {
            string name = cat.ToString();
            List<SpeakerTrialResult> subset = trials.Where(t => string.Equals(t.Scenario, name, StringComparison.Ordinal)).ToList();
            if (subset.Count > 0)
                slices.Add(Compute(name, subset));
        }
        return slices;
    }

    public static IReadOnlyList<SpeakerSliceMetrics> BuildDetailedSlices(IReadOnlyList<SpeakerTrialResult> trials)
    {
        var slices = new List<SpeakerSliceMetrics>();

        foreach (IGrouping<string, SpeakerTrialResult> group in trials
            .GroupBy(static t => $"{t.Scenario}/{t.SubScenario}", StringComparer.Ordinal)
            .OrderBy(static g => g.Key, StringComparer.Ordinal))
        {
            slices.Add(Compute(group.Key, group.ToList()));
        }

        AddCrossCut(slices, "CrossCut:HumanImpostorsOnly", trials.Where(static t => t.Scenario != nameof(SpeakerScenarioCategory.BargeInPureEcho)).ToList());
        AddCrossCut(slices, "CrossCut:SameGenderImpostors", trials.Where(static t => t.IsTargetOwner || t.NegativeKind.Contains("same_gender", StringComparison.OrdinalIgnoreCase)).ToList());
        AddCrossCut(slices, "CrossCut:PartnerSameRoomImpostors", trials.Where(static t => t.IsTargetOwner || t.NegativeKind.Contains("partner", StringComparison.OrdinalIgnoreCase) || t.NegativeKind.Contains("same_room", StringComparison.OrdinalIgnoreCase)).ToList());
        AddCrossCut(slices, "CrossCut:S1_SameCorpusImpostors", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.SingleTalkCore) && (t.IsTargetOwner || t.SubScenario.Contains("same_corpus", StringComparison.OrdinalIgnoreCase))).ToList());
        AddCrossCut(slices, "CrossCut:S1_CrossCorpusImpostors", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.SingleTalkCore) && (t.IsTargetOwner || t.SubScenario.Contains("cross_corpus", StringComparison.OrdinalIgnoreCase))).ToList());
        AddCrossCut(slices, "CrossCut:Wakeup_NormalKws", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.WakeupSameWord) && !t.StrongUpstreamEvidence).ToList());
        AddCrossCut(slices, "CrossCut:Wakeup_StrongKws", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.WakeupSameWord) && t.StrongUpstreamEvidence).ToList());
        AddCrossCut(slices, "CrossCut:DoubleTalk_SER_p6dB", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.BargeInDoubleTalk) && t.SubScenario.Contains("p6db", StringComparison.OrdinalIgnoreCase)).ToList());
        AddCrossCut(slices, "CrossCut:DoubleTalk_SER_0dB", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.BargeInDoubleTalk) && t.SubScenario.Contains("0db", StringComparison.OrdinalIgnoreCase)).ToList());
        AddCrossCut(slices, "CrossCut:DoubleTalk_SER_m3dB", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.BargeInDoubleTalk) && t.SubScenario.Contains("m3db", StringComparison.OrdinalIgnoreCase)).ToList());
        AddCrossCut(slices, "CrossCut:DoubleTalk_SER_m6dB", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.BargeInDoubleTalk) && t.SubScenario.Contains("m6db", StringComparison.OrdinalIgnoreCase)).ToList());
        AddCrossCut(slices, "CrossCut:S7_Turn1MatchedOnly", trials.Where(static t => t.Scenario == nameof(SpeakerScenarioCategory.WarmSessionSecurity) && t.WarmupTurn1Matched == true).ToList());
        AddCrossCut(slices, "CrossCut:RealRecordingsOnly", trials.Where(static t => t.Scenario is nameof(SpeakerScenarioCategory.WakeupSameWord) or nameof(SpeakerScenarioCategory.RealMultiDomain3DSpeaker) or nameof(SpeakerScenarioCategory.RealMeetingAliMeeting) or nameof(SpeakerScenarioCategory.CustomRealHome) || t.NegativeKind == "pure_echo_real").ToList());

        return slices;
    }

    public static (double Low, double High) WilsonInterval(int successes, int total)
    {
        if (total <= 0)
            return (0, 0);
        double p = successes / (double)total;
        double z2 = Z95 * Z95;
        double denom = 1.0 + z2 / total;
        double center = (p + z2 / (2.0 * total)) / denom;
        double margin = (Z95 * Math.Sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom;
        return (Math.Clamp(center - margin, 0.0, 1.0), Math.Clamp(center + margin, 0.0, 1.0));
    }

    public static double Poisson95UpperBound(int events)
    {
        if (events <= 0)
            return -Math.Log(0.05);

        double lo = events;
        double hi = Math.Max(events * 2.0 + 10.0, 10.0);
        while (PoissonCdf(events, hi) > 0.05)
            hi *= 2.0;

        for (int iter = 0; iter < 80; iter++)
        {
            double mid = 0.5 * (lo + hi);
            if (PoissonCdf(events, mid) > 0.05)
                lo = mid;
            else
                hi = mid;
        }
        return 0.5 * (lo + hi);
    }

    private static double? ComputeMacroOwnerRate(Dictionary<string, (int PosTotal, int PosHit, int NegTotal, int NegHit)> ownerStats, bool forPositive)
    {
        double sum = 0;
        int count = 0;
        foreach (var os in ownerStats.Values)
        {
            int tot = forPositive ? os.PosTotal : os.NegTotal;
            int hit = forPositive ? os.PosHit : os.NegHit;
            if (tot <= 0)
                continue;
            sum += hit / (double)tot;
            count++;
        }
        return count > 0 ? sum / count : null;
    }

    private static (double? Low, double? High) ComputeClusterBootstrapCi(
        Dictionary<string, (int PosTotal, int PosHit, int NegTotal, int NegHit)> ownerStats,
        bool forPositive,
        string sliceName)
    {
        var clusters = ownerStats
            .OrderBy(static kv => kv.Key, StringComparer.Ordinal)
            .Select(kv => forPositive ? (Total: kv.Value.PosTotal, Hit: kv.Value.PosHit) : (Total: kv.Value.NegTotal, Hit: kv.Value.NegHit))
            .Where(static c => c.Total > 0)
            .ToArray();
        if (clusters.Length < 4)
            return (null, null);

        int seed = Dataset.DeterministicHash.StableSeed(20261227, $"{sliceName}:{(forPositive ? "pos" : "neg")}");
        var rng = new Random(seed);
        var samples = new double[ClusterBootstrapIterations];
        int k = clusters.Length;
        for (int b = 0; b < ClusterBootstrapIterations; b++)
        {
            long sumHit = 0;
            long sumTot = 0;
            for (int i = 0; i < k; i++)
            {
                var c = clusters[rng.Next(k)];
                sumHit += c.Hit;
                sumTot += c.Total;
            }
            samples[b] = sumTot > 0 ? sumHit / (double)sumTot : 0;
        }
        Array.Sort(samples);
        return (samples[(int)(ClusterBootstrapIterations * 0.025)], samples[(int)(ClusterBootstrapIterations * 0.975)]);
    }

    private static double PoissonCdf(int k, double lambda)
    {
        double logTerm = -lambda;
        double sum = Math.Exp(logTerm);
        for (int i = 1; i <= k; i++)
        {
            logTerm += Math.Log(lambda) - Math.Log(i);
            sum += Math.Exp(logTerm);
        }
        return sum;
    }

    private static void ComputeRocMetrics(
        List<double> posScores,
        List<double> negScores,
        out double eer,
        out double frrAtFar05,
        out double thAtFar05,
        out double frrAtFar10,
        out double thAtFar10,
        out double minDcf,
        out double optThAtMinDcf)
    {
        double[] pos = posScores.ToArray();
        double[] neg = negScores.ToArray();
        Array.Sort(pos);
        Array.Sort(neg);

        var thresholds = new List<double>(pos.Length + neg.Length + 2)
        {
            Math.Min(pos[0], neg[0]) - 1e-4,
        };
        thresholds.AddRange(pos);
        thresholds.AddRange(neg);
        thresholds.Add(Math.Max(pos[^1], neg[^1]) + 1e-4);
        thresholds.Sort();

        var unique = new List<double>(thresholds.Count);
        for (int i = 0; i < thresholds.Count; i++)
        {
            if (unique.Count == 0 || thresholds[i] > unique[^1] + 1e-9)
                unique.Add(thresholds[i]);
        }

        double cDef = Math.Min(MinDcfCostMiss * MinDcfPriorTarget, MinDcfCostFa * (1.0 - MinDcfPriorTarget));
        minDcf = double.PositiveInfinity;
        optThAtMinDcf = unique[0];
        frrAtFar05 = 1.0;
        thAtFar05 = unique[^1];
        frrAtFar10 = 1.0;
        thAtFar10 = unique[^1];

        double prevFar = 1.0;
        double prevFrr = 0.0;
        double bestEer = 1.0;
        bool crossed = false;

        int pi = 0;
        int ni = 0;
        int nPos = pos.Length;
        int nNeg = neg.Length;

        for (int ti = 0; ti < unique.Count; ti++)
        {
            double th = unique[ti];
            while (pi < nPos && pos[pi] < th) pi++;
            while (ni < nNeg && neg[ni] < th) ni++;

            double frr = pi / (double)nPos;
            double far = (nNeg - ni) / (double)nNeg;

            double dcf = (MinDcfCostMiss * frr * MinDcfPriorTarget + MinDcfCostFa * far * (1.0 - MinDcfPriorTarget)) / cDef;
            if (dcf < minDcf)
            {
                minDcf = dcf;
                optThAtMinDcf = th;
            }

            if (far <= 0.005 && frr < frrAtFar05)
            {
                frrAtFar05 = frr;
                thAtFar05 = th;
            }
            if (far <= 0.010 && frr < frrAtFar10)
            {
                frrAtFar10 = frr;
                thAtFar10 = th;
            }

            if (!crossed && frr >= far)
            {
                double dPrev = prevFar - prevFrr;
                double dCurr = frr - far;
                double denom = dPrev + dCurr;
                bestEer = denom > 1e-12 ? prevFrr + (dPrev / denom) * (frr - prevFrr) : 0.5 * (far + frr);
                crossed = true;
            }

            prevFar = far;
            prevFrr = frr;
        }

        eer = Math.Clamp(crossed ? bestEer : 0.5 * (prevFar + prevFrr), 0.0, 1.0);
    }

    private static double? RightCensoredQuantile(List<double> values, double q)
    {
        if (values.Count == 0)
            return null;
        double[] sorted = values.ToArray();
        Array.Sort(sorted);
        int idx = Math.Clamp((int)Math.Ceiling(q * sorted.Length) - 1, 0, sorted.Length - 1);
        double v = sorted[idx];
        return double.IsFinite(v) ? v : null;
    }

    private static double? FiniteQuantile(List<double> values, double q)
    {
        if (values.Count == 0)
            return null;
        double[] sorted = values.ToArray();
        Array.Sort(sorted);
        double pos = (sorted.Length - 1) * q;
        int lo = (int)Math.Floor(pos);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        double frac = pos - lo;
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac;
    }

    private static void AddCrossCut(List<SpeakerSliceMetrics> target, string name, List<SpeakerTrialResult> subset)
    {
        if (subset.Count > 0)
            target.Add(Compute(name, subset));
    }
}
