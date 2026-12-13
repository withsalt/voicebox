using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Policies;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwareSequentialDecisionTests
{
    [Fact]
    public void BargeInDecisionAccumulator_PreOnsetEchoFrames_DoNotDelayCleanSpeechOnset()
    {
        var accumulator = new BargeInDecisionAccumulator(capacity: 18);
        long sample = 0;

        // 9 pre-onset pure echo frames (180 ms) fill the first half of the 360 ms window.
        for (int i = 0; i < 9; i++)
        {
            accumulator.Add(Frame(sample, accepted: false, echoLike: true, captureRms: 0.15, postAecRms: 0.01));
            sample += 320;
        }

        // 9 consecutive clean near-end frames (180 ms) must confirm immediately without waiting
        // an extra 60 ms to evict pre-onset echo frames from the 360 ms window.
        for (int i = 0; i < 9; i++)
        {
            accumulator.Add(Frame(sample, accepted: true, echoLike: false, captureRms: 0.15, postAecRms: 0.12));
            sample += 320;
        }

        BargeInDecision decision = accumulator.AggregateRecent(windowMs: 360, requiredDurationMs: 180, minRms: 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Interrupt, decision.Action);
        Assert.Equal("confirmed-nearend-window", decision.Reason);
    }

    [Fact]
    public void BargeInDecisionAccumulator_MidCandidateEcho_StillTriggersTooMuchCausalEchoEvidence()
    {
        var accumulator = new BargeInDecisionAccumulator(capacity: 18);
        long sample = 0;

        // Pattern inside an active candidate: 4 accepted (+80 ms), 1 echo (-20 ms => 60), 2 accepted (100),
        // 3 echoes (40), 2 accepted (80), 3 echoes (20), 3 accepted (80) — 7 echoes out of 18 candidate frames (38.9% > 33.3%).
        bool[] echoPattern = [false, false, false, false, true, false, false, true, true, true, false, false, true, true, true, false, false, false];
        for (int i = 0; i < echoPattern.Length; i++)
        {
            bool isEcho = echoPattern[i];
            accumulator.Add(Frame(sample, accepted: !isEcho, echoLike: isEcho, captureRms: 0.15, postAecRms: 0.10, weight: 1.35));
            sample += 320;
        }

        BargeInDecision decision = accumulator.AggregateRecent(windowMs: 360, requiredDurationMs: 180, minRms: 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Continue, decision.Action);
        Assert.Equal("too-much-causal-echo-evidence", decision.Reason);
    }

    [Fact]
    public void BargeInDecisionAccumulator_BoundedCusumWeighting_ConfirmsStrongSpeechFasterAndRejectsBorderlineJitter()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var unreliable = default(RuntimeEchoProfileSnapshot);

        // Strong unambiguous speech (p=0.98) should confirm in 7 hops (140 ms).
        var strongAcc = new BargeInDecisionAccumulator(capacity: 18);
        for (int i = 0; i < 7; i++)
        {
            var ev = Evidence(prob: 0.98f, smoothed: 0.96f, isNearEnd: true, captureRms: 0.15, postAecRms: 0.12);
            RenderAwareDtdEvidenceDecision d = policy.Evaluate(in ev, in unreliable);
            Assert.True(d.Accepted);
            Assert.True(d.EvidenceWeight >= 1.25);
            strongAcc.Add(Frame(i * 320L, d.Accepted, d.EchoLike, 0.15, 0.12, d.EvidenceWeight));
        }
        BargeInDecision strongDecision = strongAcc.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Interrupt, strongDecision.Action);

        // Even 18 continuous hops of weak borderline echo jitter (p=0.58) must NOT reach 180 ms score.
        var weakAcc = new BargeInDecisionAccumulator(capacity: 18);
        for (int i = 0; i < 18; i++)
        {
            var ev = Evidence(prob: 0.58f, smoothed: 0.57f, isNearEnd: true, captureRms: 0.10, postAecRms: 0.04);
            RenderAwareDtdEvidenceDecision d = policy.Evaluate(in ev, in unreliable);
            weakAcc.Add(Frame(i * 320L, d.Accepted, d.EchoLike, 0.10, 0.04, d.EvidenceWeight));
        }
        BargeInDecision weakDecision = weakAcc.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Continue, weakDecision.Action);
    }

    [Theory]
    [InlineData(0.40, 0.05, 0.05, true)]
    [InlineData(0.39, 0.05, 0.05, false)]
    [InlineData(0.60, 0.15, 0.05, false)]
    [InlineData(0.60, 0.05, 0.15, false)]
    [InlineData(0.60, double.NaN, 0.05, false)]
    [InlineData(0.60, 0.05, double.NaN, false)]
    public void SustainedSpeechRequiresWeightAndLowAbsoluteCorrelationOnBothSignals(double weight, double input, double output, bool expected)
    {
        var accumulator = new BargeInDecisionAccumulator(18);
        for (int i = 0; i < 9; i++)
        {
            double sign = i % 2 == 0 ? 1 : -1;
            accumulator.Add(Frame(i * 320L, true, false, 0.10, 0.04, weight) with
            {
                RenderCorrelation = sign * input,
                PostAecRenderCorrelation = sign * output,
            });
        }

        BargeInDecision decision = accumulator.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(expected ? BargeInAction.Interrupt : BargeInAction.Continue, decision.Action);
        Assert.Equal(expected ? 180 : 180 * weight, decision.ScoreDurationMs, precision: 6);
        Assert.Equal(decision.ScoreDurationMs, decision.PeakScoreDurationMs);
    }

    [Fact]
    public void SustainedSpeechUsesWindowMeansWithoutAllocatingOrBridgingDiscontinuities()
    {
        var accumulator = new BargeInDecisionAccumulator(18);
        accumulator.Add(Frame(0, true, false, 0.10, 0.04, weight: 0.35) with
        {
            RenderCorrelation = 0.25,
        });
        for (int i = 1; i < 9; i++)
            accumulator.Add(Frame(i * 320L, true, false, 0.10, 0.04, weight: 0.6));

        Assert.Equal(BargeInAction.Interrupt, accumulator.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default).Action);
        long before = GC.GetAllocatedBytesForCurrentThread();
        BargeInDecision confirmed = accumulator.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(0, bytes);
        Assert.Equal(180, confirmed.ScoreDurationMs);

        accumulator.Add(Frame(10 * 320L, true, false, 0.10, 0.04, weight: 0.6));
        BargeInDecision broken = accumulator.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.True(broken.HasDiscontinuity);
        Assert.Equal(BargeInAction.Continue, broken.Action);
    }

    [Fact]
    public void SustainedSpeechRequiresCompleteEvidenceInTheCurrentWindow()
    {
        var accumulator = new BargeInDecisionAccumulator(18);
        accumulator.Add(Frame(0, true, false, 0.10, double.NaN, weight: 0.6));
        for (int i = 1; i <= 9; i++)
            accumulator.Add(Frame(i * 320L, true, false, 0.10, 0.04, weight: 0.6));

        BargeInDecision incomplete = accumulator.AggregateRecent(200, 180, 0.03f, BargeInDecisionParameters.Default);
        BargeInDecision complete = accumulator.AggregateRecent(180, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Continue, incomplete.Action);
        Assert.Equal(BargeInAction.Interrupt, complete.Action);
    }

    [Fact]
    public void SustainedSpeechPaysTheSameEchoPenaltyBeforeConfirming()
    {
        var accumulator = new BargeInDecisionAccumulator(18);
        for (int i = 0; i < 10; i++)
            accumulator.Add(Frame(i * 320L, accepted: i != 5, echoLike: i == 5, captureRms: 0.10, postAecRms: 0.04, weight: 0.6));

        BargeInDecision shortRun = accumulator.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(180, shortRun.AcceptedDurationMs);
        Assert.Equal(BargeInAction.Continue, shortRun.Action);

        accumulator.Add(Frame(3200, true, false, 0.10, 0.04, weight: 0.6));
        BargeInDecision recovered = accumulator.AggregateRecent(360, 180, 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Interrupt, recovered.Action);
        Assert.Equal(180, recovered.ScoreDurationMs);
    }

    [Fact]
    public void RenderAwareDtdEvidencePolicy_StrongOnsetBypassesBoxcarLag_WhileIsolatedSpikeStaysRejected()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var unreliable = default(RuntimeEchoProfileSnapshot);

        // First onset hop after silence: raw p=0.92, 3-hop smoothed=(0.05+0.05+0.92)/3=0.34 -> accepted immediately!
        var onset = Evidence(prob: 0.92f, smoothed: 0.34f, isNearEnd: false, captureRms: 0.15, postAecRms: 0.12);
        Assert.True(policy.Evaluate(in onset, in unreliable).Accepted);

        // Isolated weak glitch: raw p=0.70, 3-hop smoothed=0.25 (< 0.55 * 0.60 = 0.33) -> rejected.
        var glitch = Evidence(prob: 0.70f, smoothed: 0.25f, isNearEnd: false, captureRms: 0.15, postAecRms: 0.12);
        Assert.False(policy.Evaluate(in glitch, in unreliable).Accepted);
    }

    [Fact]
    public void AdaptivePostAecNoiseFloorEstimator_TracksDownFastAndIgnoresNearEndSpeech()
    {
        var floor = new AdaptivePostAecNoiseFloorEstimator();
        // Speech before initialization must not seed the noise floor.
        floor.Observe(postAecRms: 0.20, nearEndLikely: true);
        Assert.False(floor.IsInitialized);

        // Initialize on stationary room noise (0.02), then drop rapidly to quieter floor (0.002).
        floor.Observe(postAecRms: 0.02, nearEndLikely: false);
        Assert.True(floor.IsInitialized);
        for (int i = 0; i < 15; i++)
            floor.Observe(postAecRms: 0.002, nearEndLikely: false);
        Assert.InRange(floor.NoiseFloorRms, 0.0018, 0.0030);

        // Loud near-end speech bursts must NOT inflate the noise floor.
        double beforeSpeech = floor.NoiseFloorRms;
        for (int i = 0; i < 30; i++)
            floor.Observe(postAecRms: 0.25, nearEndLikely: true);
        Assert.Equal(beforeSpeech, floor.NoiseFloorRms);
    }

    [Fact]
    public void BargeInDecisionAccumulator_AdaptivePostAecEnergyGate_AdmitsQuietHighSnrSpeechAndBlocksSilentCancelledEcho()
    {
        // Case A: Loud echo completely cancelled by AEC3 (CaptureRms=0.35, PostAecRms=0.003) -> BLOCKED!
        var cancelledEchoAcc = new BargeInDecisionAccumulator(capacity: 18);
        for (int i = 0; i < 10; i++)
            cancelledEchoAcc.Add(Frame(i * 320L, accepted: true, echoLike: false, captureRms: 0.35, postAecRms: 0.003, weight: 1.0, requiredRms: 0.004));
        BargeInDecision echoDecision = cancelledEchoAcc.AggregateRecent(360, 180, minRms: 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Continue, echoDecision.Action);

        // Case B: Quiet low-gain microphone with clean high-SNR speech (CaptureRms=0.011, PostAecRms=0.010, noiseFloor->req=0.002) -> ADMITTED!
        var quietSpeechAcc = new BargeInDecisionAccumulator(capacity: 18);
        for (int i = 0; i < 10; i++)
            quietSpeechAcc.Add(Frame(i * 320L, accepted: true, echoLike: false, captureRms: 0.011, postAecRms: 0.010, weight: 1.0, requiredRms: 0.002));
        BargeInDecision quietDecision = quietSpeechAcc.AggregateRecent(360, 180, minRms: 0.03f, BargeInDecisionParameters.Default);
        Assert.Equal(BargeInAction.Interrupt, quietDecision.Action);
    }

    private static NearEndFrameDecision Frame(
        long startSample,
        bool accepted,
        bool echoLike,
        double captureRms,
        double postAecRms,
        double weight = 1.0,
        double requiredRms = 0.0)
        => new(
            TimestampTicks: 0,
            DurationMs: 20.0,
            Accepted: accepted,
            EchoLike: echoLike,
            RenderActive: true,
            CaptureRms: captureRms,
            RequiredRms: requiredRms,
            RejectDecay: echoLike ? 1.0 : 0.35,
            Reason: accepted ? "render-aware-dtd-causal" : "rejected",
            StreamEpoch: 1,
            StartSample: startSample,
            EndSampleExclusive: startSample + 320,
            HasDiscontinuity: false,
            PostAecResidualRatio: captureRms > 1e-4 ? postAecRms / captureRms : double.NaN,
            RenderCorrelation: 0.05,
            PostAecRenderCorrelation: 0.05,
            PostAecRms: postAecRms,
            FrameEvidenceWeight: weight);

    private static RenderAwareDtdFrameEvidence Evidence(float prob, float smoothed, bool isNearEnd, double captureRms, double postAecRms)
        => new(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: isNearEnd,
            Probability: prob,
            SmoothedProbability: smoothed,
            CaptureRms: captureRms,
            RenderRms: 0.12,
            RenderCorrelation: 0.10,
            AlignmentConfidence: 0.90,
            HasPostAecEvidence: true,
            PostAecRms: postAecRms,
            PostAecResidualRatio: postAecRms / captureRms,
            PostAecRenderCorrelation: 0.08);
}
