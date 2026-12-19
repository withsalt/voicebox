using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies
{
    /// <summary>
    /// Allocation-free time-window accumulator that converts frame evidence into the
    /// module's only public behavior: continue playback or interrupt playback.
    /// </summary>
    internal sealed class BargeInDecisionAccumulator
    {
        private const double ConfirmationTailMs = 80;
        private const double ConfirmationTailMinAcceptedFraction = 0.50;
        private const double ModelEvidenceMinRmsFraction = 0.50;
        private const double PostAecAbsoluteMinRmsFraction = 0.20;

        private readonly NearEndFrameDecision[] _frames;
        private readonly SpeakerConditionedGateThresholds _speakerGate;
        private int _writeIndex;
        private bool _cacheValid;
        private double _cachedWindowMs;
        private double _cachedRequiredDurationMs;
        private float _cachedMinRms;
        private BargeInDecisionParameters _cachedParameters;
        private BargeInDecision _cachedDecision;

        public BargeInDecisionAccumulator(int capacity, SpeakerConditionedGateThresholds? speakerGate = null)
        {
            _frames = new NearEndFrameDecision[Math.Max(1, capacity)];
            _speakerGate = speakerGate ?? SpeakerConditionedGateThresholds.Default;
        }

        public int Count { get; private set; }

        public void Reset()
        {
            Array.Clear(_frames);
            _writeIndex = 0;
            Count = 0;
            _cacheValid = false;
        }

        public void Add(NearEndFrameDecision frame)
        {
            _frames[_writeIndex] = frame;
            if (++_writeIndex == _frames.Length)
                _writeIndex = 0;
            if (Count < _frames.Length)
                Count++;
            _cacheValid = false;
        }

        public BargeInDecision AggregateRecent(
            double windowMs,
            double requiredDurationMs,
            float minRms,
            BargeInDecisionParameters parameters)
        {
            if (_cacheValid &&
                windowMs == _cachedWindowMs &&
                requiredDurationMs == _cachedRequiredDurationMs &&
                minRms == _cachedMinRms &&
                parameters.MinNearendFraction == _cachedParameters.MinNearendFraction &&
                parameters.MaxEchoFraction == _cachedParameters.MaxEchoFraction &&
                parameters.MinContiguousNearendFraction == _cachedParameters.MinContiguousNearendFraction)
            {
                return _cachedDecision;
            }

            int length = _frames.Length;
            int scanned = 0;
            int included = 0;
            double selectedDurationMs = 0;
            int oldestScannedIndex = 0;
            if (windowMs > 0 && Count > 0)
            {
                double accumulatedMs = 0;
                int index = _writeIndex == 0 ? length - 1 : _writeIndex - 1;
                for (int i = 0; i < Count; i++)
                {
                    oldestScannedIndex = index;
                    scanned = i + 1;
                    double frameDurationMs = _frames[index].DurationMs;
                    if (frameDurationMs > 0)
                    {
                        accumulatedMs += frameDurationMs;
                        included++;
                        if (accumulatedMs >= windowMs)
                            break;
                    }
                    if (--index < 0)
                        index = length - 1;
                }

                selectedDurationMs = accumulatedMs;
            }

            if (included == 0)
            {
                BargeInDecision empty = new(
                    BargeInAction.Continue,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    requiredDurationMs,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    "no-recent-frames");
                StoreCache(windowMs, requiredDurationMs, minRms, parameters, in empty);
                return empty;
            }

            int acceptedFrames = 0;
            int rejectedFrames = 0;
            int echoFrames = 0;
            double totalMs = 0;
            double acceptedMs = 0;
            double echoMs = 0;
            double candidateTotalMs = 0;
            double candidateEchoMs = 0;
            bool candidateActive = false;
            var sustainedSpeech = new SustainedSpeechScore();
            double scoreMs = 0;
            double peakScoreMs = 0;
            double lastRms = 0;
            double lastRequired = 0;
            double minRequired = double.PositiveInfinity;
            double maxRequired = 0;
            int postAecEvidenceFrameCount = 0;
            double minPostAecResidualRatio = double.PositiveInfinity;
            double maxPostAecResidualRatio = 0;
            double postAecResidualRatioSum = 0;
            int renderCorrelationCount = 0;
            double renderCorrelationSum = 0;
            int postAecRenderCorrelationCount = 0;
            double postAecRenderCorrelationSum = 0;
            double tailDurationMs = 0;
            double tailAcceptedMs = 0;
            double contiguousAcceptedMs = 0;
            double longestContiguousAcceptedMs = 0;
            bool latestFrameAccepted = false;
            long streamEpoch = 0;
            long startSample = 0;
            long endSample = 0;
            bool hasTimeline = false;
            bool hasDiscontinuity = false;
            long firstAcceptedStartSample = -1;
            bool hasAcceptedTimeline = false;
            bool anySpeakerConditioning = false;
            int candidateAcceptedFrames = 0;
            int candidateTargetConfirmedFrames = 0;
            float candidatePeakSmoothedTarget = 0f;
            float latestTargetProb = 0f;
            float latestSmoothedTargetProb = 0f;
            string reason = "none";

            // Replay selected frames from oldest to newest so duration scoring and
            // capture-timeline validation have deterministic order.
            int replayIndex = oldestScannedIndex;
            for (int i = 0; i < scanned; i++)
            {
                ref readonly NearEndFrameDecision frame = ref _frames[replayIndex];
                if (++replayIndex == length)
                    replayIndex = 0;
                double durationMs = frame.DurationMs;
                if (durationMs <= 0)
                    continue;

                if (frame.StreamEpoch > 0)
                {
                    if (!hasTimeline)
                    {
                        hasTimeline = true;
                        streamEpoch = frame.StreamEpoch;
                        startSample = frame.StartSample;
                    }
                    else if (streamEpoch != frame.StreamEpoch || endSample != frame.StartSample)
                    {
                        hasDiscontinuity = true;
                    }

                    endSample = frame.EndSampleExclusive;
                    hasDiscontinuity |= frame.HasDiscontinuity;
                }

                bool accepted = frame.Accepted;
                double rejectDecay = frame.RejectDecay;
                string frameReason = frame.Reason;
                if (minRms > 0 && accepted)
                {
                    if (frame.RenderActive && double.IsFinite(frame.PostAecRms) && frame.PostAecRms >= 0)
                    {
                        // Gate on post-AEC residual energy relative to the adaptive noise floor
                        // (bounded between 20% and 100% of minRms) so quiet high-SNR speakers pass
                        // while near-silent cancelled-echo residuals are rejected.
                        double adaptiveFloor = double.IsFinite(frame.RequiredRms) && frame.RequiredRms > 0 ? frame.RequiredRms : 0;
                        double effectivePostAecMin = Math.Clamp(adaptiveFloor, minRms * PostAecAbsoluteMinRmsFraction, minRms);
                        if (frame.PostAecRms < effectivePostAecMin)
                        {
                            accepted = false;
                            rejectDecay = Math.Max(rejectDecay, 0.22);
                            frameReason = "below-post-aec-min-rms";
                        }
                    }
                    else
                    {
                        double effectiveMinRms = frame.RenderActive ? minRms * ModelEvidenceMinRmsFraction : minRms;
                        if (frame.CaptureRms < effectiveMinRms)
                        {
                            accepted = false;
                            rejectDecay = Math.Max(rejectDecay, 0.22);
                            frameReason = frame.RenderActive ? "below-model-backed-min-rms" : "below-min-rms";
                        }
                    }
                }

                double frameStartMs = totalMs;
                totalMs += durationMs;
                lastRms = frame.CaptureRms;
                lastRequired = frame.RequiredRms;
                minRequired = Math.Min(minRequired, frame.RequiredRms);
                maxRequired = Math.Max(maxRequired, frame.RequiredRms);

                if (frame.HasSpeakerConditioning)
                {
                    anySpeakerConditioning = true;
                    latestTargetProb = float.IsFinite(frame.TargetProbability) ? Math.Clamp(frame.TargetProbability, 0f, 1f) : 0f;
                    latestSmoothedTargetProb = float.IsFinite(frame.SmoothedTargetProbability) ? Math.Clamp(frame.SmoothedTargetProbability, 0f, 1f) : 0f;
                }

                if (accepted)
                {
                    double weight = double.IsFinite(frame.FrameEvidenceWeight) && frame.FrameEvidenceWeight > 0 ? frame.FrameEvidenceWeight : 1.0;
                    acceptedFrames++;
                    acceptedMs += durationMs;
                    scoreMs += durationMs * weight;
                    sustainedSpeech.Accept(in frame);
                    contiguousAcceptedMs += durationMs;
                    longestContiguousAcceptedMs = Math.Max(longestContiguousAcceptedMs, contiguousAcceptedMs);
                    candidateActive = true;
                    candidateTotalMs += durationMs;
                    candidateAcceptedFrames++;
                    if (frame.HasSpeakerConditioning)
                    {
                        if (latestSmoothedTargetProb > candidatePeakSmoothedTarget)
                            candidatePeakSmoothedTarget = latestSmoothedTargetProb;
                        if (latestSmoothedTargetProb >= _speakerGate.FastConfirmThreshold)
                            candidateTargetConfirmedFrames++;
                    }
                    if (frame.EchoLike)
                        candidateEchoMs += durationMs;
                    if (!hasAcceptedTimeline && frame.StreamEpoch > 0 && frame.StartSample >= 0)
                    {
                        firstAcceptedStartSample = frame.StartSample;
                        hasAcceptedTimeline = true;
                    }
                }
                else
                {
                    rejectedFrames++;
                    contiguousAcceptedMs = 0;
                    double penaltyMs = durationMs * rejectDecay;
                    scoreMs = Math.Max(0, scoreMs - penaltyMs);
                    sustainedSpeech.Reject(penaltyMs);
                    reason = frameReason;
                    if (scoreMs <= 1e-9)
                    {
                        candidateActive = false;
                        candidateTotalMs = 0;
                        candidateEchoMs = 0;
                        candidateAcceptedFrames = 0;
                        candidateTargetConfirmedFrames = 0;
                        candidatePeakSmoothedTarget = 0f;
                    }
                    else if (candidateActive)
                    {
                        candidateTotalMs += durationMs;
                        if (frame.EchoLike)
                            candidateEchoMs += durationMs;
                    }
                }

                double tailStartMs = Math.Max(0, selectedDurationMs - ConfirmationTailMs);
                double tailOverlapMs = Math.Max(0, Math.Min(totalMs, selectedDurationMs) - Math.Max(frameStartMs, tailStartMs));
                tailDurationMs += tailOverlapMs;
                if (accepted)
                    tailAcceptedMs += tailOverlapMs;
                latestFrameAccepted = accepted;

                if (frame.EchoLike)
                {
                    echoFrames++;
                    echoMs += durationMs;
                }

                if (double.IsFinite(frame.PostAecResidualRatio) && frame.PostAecResidualRatio >= 0)
                {
                    postAecEvidenceFrameCount++;
                    minPostAecResidualRatio = Math.Min(minPostAecResidualRatio, frame.PostAecResidualRatio);
                    maxPostAecResidualRatio = Math.Max(maxPostAecResidualRatio, frame.PostAecResidualRatio);
                    postAecResidualRatioSum += frame.PostAecResidualRatio;
                }

                if (double.IsFinite(frame.RenderCorrelation))
                {
                    renderCorrelationCount++;
                    renderCorrelationSum += Math.Abs(frame.RenderCorrelation);
                }

                if (double.IsFinite(frame.PostAecRenderCorrelation))
                {
                    postAecRenderCorrelationCount++;
                    postAecRenderCorrelationSum += Math.Abs(frame.PostAecRenderCorrelation);
                }

                peakScoreMs = Math.Max(peakScoreMs, scoreMs);
            }

            // Require a continuous speech-like run as well as accumulated evidence; isolated
            // near-end spikes do not qualify.
            bool hasEnoughNearEnd =
                acceptedMs >= requiredDurationMs * parameters.MinNearendFraction &&
                longestContiguousAcceptedMs >=
                    requiredDurationMs * parameters.MinContiguousNearendFraction;
            // Scope echo-fraction guard to the active candidate segment (since scoreMs rose above
            // zero) so pre-onset pure echo frames do not impose an artificial latency penalty.
            bool echoWithinLimit = candidateTotalMs <= 0 || candidateEchoMs <= candidateTotalMs * parameters.MaxEchoFraction;
            bool tailStillNearEnd =
                latestFrameAccepted &&
                tailDurationMs > 0 &&
                tailAcceptedMs >= tailDurationMs * ConfirmationTailMinAcceptedFraction;

            // Preserve fast confirmation for strong speech. A low-correlation window can
            // also qualify on actual speech duration, subject to the same temporal guards.
            if (scoreMs < requiredDurationMs && sustainedSpeech.Qualifies(requiredDurationMs))
            {
                scoreMs = sustainedSpeech.DurationMs;
                peakScoreMs = Math.Max(peakScoreMs, scoreMs);
            }

            bool shouldInterrupt =
                scoreMs >= requiredDurationMs &&
                hasEnoughNearEnd &&
                echoWithinLimit &&
                tailStillNearEnd &&
                !hasDiscontinuity;

            if (hasDiscontinuity)
                reason = "capture-timeline-discontinuity";
            else if (shouldInterrupt)
                reason = "confirmed-nearend-window";
            else if (acceptedMs < requiredDurationMs * parameters.MinNearendFraction)
                reason = "insufficient-nearend-duration";
            else if (!hasEnoughNearEnd)
                reason = "insufficient-contiguous-nearend-evidence";
            else if (!echoWithinLimit)
                reason = "too-much-causal-echo-evidence";
            else if (scoreMs < requiredDurationMs)
                reason = "insufficient-score-duration";
            else if (!tailStillNearEnd)
                reason = "insufficient-recent-nearend-evidence";

            SpeakerConditionedDtdTier speakerTier = SpeakerConditionedDtdTier.Unavailable;
            if (anySpeakerConditioning && !hasDiscontinuity)
            {
                if (tailStillNearEnd &&
                    echoWithinLimit &&
                    candidateTargetConfirmedFrames >= _speakerGate.FastConfirmMinHops &&
                    latestSmoothedTargetProb >= _speakerGate.FastConfirmThreshold * 0.80f)
                {
                    speakerTier = SpeakerConditionedDtdTier.FastConfirm;
                }
                else if (latestFrameAccepted &&
                    echoWithinLimit &&
                    (latestSmoothedTargetProb >= _speakerGate.SpeculativeDuckThreshold ||
                     latestTargetProb >= _speakerGate.SpeculativeDuckThreshold ||
                     candidatePeakSmoothedTarget >= _speakerGate.SpeculativeDuckThreshold))
                {
                    speakerTier = SpeakerConditionedDtdTier.SpeculativeDuck;
                }
                else if (candidateAcceptedFrames >= _speakerGate.ImpostorRejectMinHops &&
                    candidatePeakSmoothedTarget < _speakerGate.ImpostorRejectThreshold &&
                    latestTargetProb < _speakerGate.SpeculativeDuckThreshold &&
                    latestSmoothedTargetProb < _speakerGate.ImpostorRejectThreshold)
                {
                    speakerTier = SpeakerConditionedDtdTier.RejectImpostor;
                }
                else
                {
                    speakerTier = SpeakerConditionedDtdTier.Neutral;
                }
            }

            var decision = new BargeInDecision(
                shouldInterrupt ? BargeInAction.Interrupt : BargeInAction.Continue,
                included,
                acceptedFrames,
                rejectedFrames,
                echoFrames,
                totalMs,
                acceptedMs,
                requiredDurationMs,
                scoreMs,
                peakScoreMs,
                lastRms,
                lastRequired,
                double.IsPositiveInfinity(minRequired) ? 0 : minRequired,
                maxRequired,
                reason,
                streamEpoch,
                startSample,
                endSample,
                hasDiscontinuity,
                latestFrameAccepted,
                postAecEvidenceFrameCount,
                double.IsPositiveInfinity(minPostAecResidualRatio) ? double.PositiveInfinity : minPostAecResidualRatio,
                maxPostAecResidualRatio,
                postAecEvidenceFrameCount > 0 ? postAecResidualRatioSum / postAecEvidenceFrameCount : double.NaN,
                renderCorrelationCount > 0 ? renderCorrelationSum / renderCorrelationCount : double.NaN,
                postAecRenderCorrelationCount > 0 ? postAecRenderCorrelationSum / postAecRenderCorrelationCount : double.NaN,
                firstAcceptedStartSample,
                anySpeakerConditioning,
                latestTargetProb,
                candidatePeakSmoothedTarget,
                candidateTargetConfirmedFrames,
                speakerTier);
            StoreCache(windowMs, requiredDurationMs, minRms, parameters, in decision);
            return decision;
        }

        private void StoreCache(double windowMs, double requiredDurationMs, float minRms, BargeInDecisionParameters parameters, in BargeInDecision decision)
        {
            _cachedWindowMs = windowMs;
            _cachedRequiredDurationMs = requiredDurationMs;
            _cachedMinRms = minRms;
            _cachedParameters = parameters;
            _cachedDecision = decision;
            _cacheValid = true;
        }
    }
}
