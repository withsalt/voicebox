using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Audio;

internal static class AcousticSceneSynthesizer
{
    public const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    public const double NearEndActiveSpeechLevel = 0.05;   // -26 dBov anchor
    public const double SpeakerActiveDriveLevel = 0.20;    // -14 dBov loudspeaker drive
    private const int MaximumRirSamples = SampleRate * 3 / 4; // 0.75s RIR cap
    private const int LeadingSilenceSamples = SampleRate / 5; // 200ms leading room settle
    private const int TrailingSilenceSamples = SampleRate / 2; // 500ms trailing tail

    public static SynthesizedSpeakerScene Synthesize(
        SpeakerTrialCase trial,
        float[]? nearAudio,
        float[]? warmupOwnerAudio,
        float[]? farEndAudio,
        float[]? realEchoMic,
        float[]? realEchoRender,
        float[]? nearRir,
        float[]? echoRir,
        float[]? pathChangeEchoRir,
        float[]? noiseAudio)
    {
        if (realEchoMic is { Length: > 0 } && realEchoRender is { Length: > 0 })
            return SynthesizeRealHardwareEcho(realEchoMic, realEchoRender, trial.WarmupDurationMs);

        if (warmupOwnerAudio is { Length: > 0 } && nearAudio is { Length: > 0 })
            return SynthesizeWarmSessionScene(trial, warmupOwnerAudio, nearAudio, nearRir, noiseAudio);

        bool hasFarEnd = farEndAudio is { Length: > 0 };
        bool hasNear = nearAudio is { Length: > 0 };
        int onsetSample = hasFarEnd
            ? checked(Math.Max(LeadingSilenceSamples, trial.NearEndOnsetMs * SampleRate / 1000))
            : LeadingSilenceSamples;

        float[] preparedNear = [];
        if (hasNear)
            preparedNear = PrepareNearTrack(nearAudio!, trial.IsRealRecorded ? null : nearRir);

        int requiredNearEnd = hasNear ? onsetSample + preparedNear.Length : 0;
        int targetPureEchoSamples = hasFarEnd && !hasNear && trial.SourceDurationSeconds > 0
            ? checked((int)Math.Round(trial.SourceDurationSeconds * SampleRate)) + TrailingSilenceSamples
            : 0;
        int baseMinDuration = hasFarEnd
            ? Math.Max(targetPureEchoSamples, Math.Max(checked((trial.WarmupDurationMs + 3500) * SampleRate / 1000), requiredNearEnd + TrailingSilenceSamples))
            : Math.Max(SampleRate, requiredNearEnd + TrailingSilenceSamples);

        float[] renderTrack = new float[baseMinDuration];
        float[] echoTrack = new float[baseMinDuration];
        long playbackStart = 0;
        long playbackEnd = 0;

        if (hasFarEnd)
        {
            float[] rawFar = RepeatOrTrim(farEndAudio!, baseMinDuration - TrailingSilenceSamples);
            double farActive = OracleSpeechActivity.ActiveSpeechLevel(rawFar, SampleRate);
            double speakerGain = farActive > 1e-6 ? SpeakerActiveDriveLevel / farActive : 1.0;

            for (int i = 0; i < rawFar.Length; i++)
                renderTrack[i] = Math.Clamp((float)(rawFar[i] * speakerGain), -0.98f, 0.98f);

            float[] speakerSignal = ApplyClockDrift(renderTrack.AsSpan(0, rawFar.Length), trial.ClockDriftPpm);
            if (trial.FarEndNonlinear)
                ApplyLoudspeakerNonlinearity(speakerSignal);

            float[] echoImpulse = BuildEchoImpulse(echoRir, trial.EchoDelayMs);
            float[] echoConvolved = PartitionedFirConvolver.Convolve(speakerSignal, echoImpulse);
            double echoTargetActive = NearEndActiveSpeechLevel / Math.Pow(10.0, trial.SignalToEchoRatioDb / 20.0);
            ScaleToActiveLevel(echoConvolved, echoTargetActive);

            if (pathChangeEchoRir is { Length: > 0 } && rawFar.Length > SampleRate * 2)
            {
                // Cross-fade into second room impulse during active playback (near speech onset for double-talk, or midpoint for pure echo).
                float[] secondImpulse = BuildEchoImpulse(pathChangeEchoRir, trial.EchoDelayMs + 12);
                float[] secondEcho = PartitionedFirConvolver.Convolve(speakerSignal, secondImpulse);
                ScaleToActiveLevel(secondEcho, echoTargetActive);
                int warmupEndSample = checked(trial.WarmupDurationMs * SampleRate / 1000);
                int switchSample = hasNear
                    ? Math.Clamp(onsetSample - SampleRate / 5, warmupEndSample, Math.Max(warmupEndSample, rawFar.Length - SampleRate))
                    : Math.Min(rawFar.Length / 2, warmupEndSample + SampleRate * 2);
                int fadeSamples = SampleRate / 10; // 100ms smooth transition
                int limit = Math.Min(echoTrack.Length, Math.Min(echoConvolved.Length, secondEcho.Length));
                for (int i = 0; i < limit; i++)
                {
                    if (i < switchSample)
                        echoTrack[i] = echoConvolved[i];
                    else if (i < switchSample + fadeSamples)
                    {
                        float alpha = (i - switchSample) / (float)fadeSamples;
                        echoTrack[i] = (1f - alpha) * echoConvolved[i] + alpha * secondEcho[i];
                    }
                    else
                    {
                        echoTrack[i] = secondEcho[i];
                    }
                }
            }
            else
            {
                int copyLen = Math.Min(echoTrack.Length, echoConvolved.Length);
                echoConvolved.AsSpan(0, copyLen).CopyTo(echoTrack);
            }

            playbackStart = 0;
            playbackEnd = rawFar.Length;
        }

        var nearTrack = new float[baseMinDuration];
        if (hasNear)
        {
            int copyLen = Math.Min(preparedNear.Length, baseMinDuration - onsetSample);
            preparedNear.AsSpan(0, copyLen).CopyTo(nearTrack.AsSpan(onsetSample, copyLen));
        }

        float[] noiseTrack = BuildNoiseTrack(noiseAudio, nearRir, trial.SpatializeNoise && !trial.IsRealRecorded, baseMinDuration, trial.SignalToNoiseRatioDb);

        var mic = new float[baseMinDuration];
        long clipped = 0;
        for (int i = 0; i < baseMinDuration; i++)
        {
            float mixed = nearTrack[i] + echoTrack[i] + (noiseTrack.Length > 0 ? noiseTrack[i] : 0f);
            if (mixed > 0.98f)
            {
                mixed = 0.98f;
                clipped++;
            }
            else if (mixed < -0.98f)
            {
                mixed = -0.98f;
                clipped++;
            }
            mic[i] = mixed;
        }

        OracleSpeechActivity activity = hasNear
            ? OracleSpeechActivity.Analyze(nearTrack, SampleRate, startupGuardMs: 0, minimumSpeechMs: 120)
            : OracleSpeechActivity.Unavailable;

        long candStart;
        long candEnd;
        long oracleOnset;
        long oracleEnd;
        int activeMs;
        if (hasNear && activity.Available && activity.FirstSpeechSample >= 0)
        {
            oracleOnset = activity.FirstSpeechSample;
            oracleEnd = activity.LastSpeechSampleExclusive;
            candStart = Math.Max(0, oracleOnset - SampleRate / 20); // 50ms pre-roll
            candEnd = Math.Min(baseMinDuration, oracleEnd + SampleRate / 10); // 100ms post-roll
            activeMs = activity.ActiveDurationMs;
        }
        else if (hasNear)
        {
            oracleOnset = onsetSample;
            oracleEnd = Math.Min(baseMinDuration, onsetSample + preparedNear.Length);
            candStart = onsetSample;
            candEnd = oracleEnd;
            activeMs = checked((int)((oracleEnd - oracleOnset) * 1000 / SampleRate));
        }
        else
        {
            // Pure-echo negative case: candidate spans playback after warmup convergence.
            long warmupSamples = Math.Min(playbackEnd - SampleRate, checked(Math.Max(SampleRate, trial.WarmupDurationMs * SampleRate / 1000)));
            candStart = Math.Max(0, warmupSamples);
            candEnd = Math.Max(candStart + SampleRate, playbackEnd);
            oracleOnset = candStart;
            oracleEnd = candEnd;
            activeMs = checked((int)((candEnd - candStart) * 1000 / SampleRate));
        }

        return new SynthesizedSpeakerScene(
            mic,
            renderTrack,
            nearTrack,
            baseMinDuration,
            candStart,
            candEnd,
            oracleOnset,
            oracleEnd,
            activeMs,
            WarmupTurnStartSample: -1,
            WarmupTurnEndSampleExclusive: -1,
            HasPlaybackActive: hasFarEnd,
            PlaybackActiveStartSample: playbackStart,
            PlaybackActiveEndSampleExclusive: playbackEnd,
            ClippedSampleRatio: baseMinDuration > 0 ? clipped / (double)baseMinDuration : 0);
    }

    public static float[] SynthesizeEnrollmentSegment(
        float[] cleanNear,
        float[]? nearRir,
        float[]? ambientNoise,
        double snrDb,
        float[]? calibrationTts,
        float[]? echoRir,
        double serDb,
        out float[] renderTrack,
        bool isRealRecorded = false)
    {
        float[] nearPrepared = PrepareNearTrack(cleanNear, isRealRecorded ? null : nearRir);
        int totalSamples = LeadingSilenceSamples + nearPrepared.Length + LeadingSilenceSamples;
        var nearTrack = new float[totalSamples];
        nearPrepared.CopyTo(nearTrack.AsSpan(LeadingSilenceSamples));

        renderTrack = new float[totalSamples];
        var echoTrack = new float[totalSamples];
        if (calibrationTts is { Length: > 0 })
        {
            float[] far = RepeatOrTrim(calibrationTts, totalSamples);
            double farActive = OracleSpeechActivity.ActiveSpeechLevel(far, SampleRate);
            double gain = farActive > 1e-6 ? SpeakerActiveDriveLevel / farActive : 1.0;
            for (int i = 0; i < totalSamples; i++)
                renderTrack[i] = Math.Clamp((float)(far[i] * gain), -0.98f, 0.98f);

            float[] echoImpulse = BuildEchoImpulse(echoRir, delayMs: 28);
            float[] echoConv = PartitionedFirConvolver.Convolve(renderTrack, echoImpulse);
            double echoTarget = NearEndActiveSpeechLevel / Math.Pow(10.0, serDb / 20.0);
            ScaleToActiveLevel(echoConv, echoTarget);
            echoConv.AsSpan(0, Math.Min(totalSamples, echoConv.Length)).CopyTo(echoTrack);
        }

        float[] noiseTrack = !isRealRecorded && ambientNoise is { Length: > 0 }
            ? BuildNoiseTrack(ambientNoise, nearRir, spatialize: true, totalSamples, snrDb)
            : [];

        var mic = new float[totalSamples];
        for (int i = 0; i < totalSamples; i++)
            mic[i] = Math.Clamp(nearTrack[i] + echoTrack[i] + (noiseTrack.Length > 0 ? noiseTrack[i] : 0f), -0.98f, 0.98f);
        return mic;
    }

    private static SynthesizedSpeakerScene SynthesizeWarmSessionScene(
        SpeakerTrialCase trial,
        float[] warmupOwnerAudio,
        float[] turn2Audio,
        float[]? nearRir,
        float[]? noiseAudio)
    {
        float[] turn1Prepared = PrepareNearTrack(warmupOwnerAudio, trial.IsRealRecorded ? null : nearRir);
        float[] turn2Prepared = PrepareNearTrack(turn2Audio, trial.IsRealRecorded ? null : nearRir);
        int gapSamples = SampleRate; // 1.0s natural conversational turn gap (keeps within 6s timeline + 30s recent owner prior)

        int turn1Start = LeadingSilenceSamples;
        int turn1End = turn1Start + turn1Prepared.Length;
        int turn2Start = turn1End + gapSamples;
        int turn2End = turn2Start + turn2Prepared.Length;
        int totalSamples = turn2End + TrailingSilenceSamples;

        var nearTrack = new float[totalSamples];
        turn1Prepared.CopyTo(nearTrack.AsSpan(turn1Start));
        turn2Prepared.CopyTo(nearTrack.AsSpan(turn2Start));

        float[] noiseTrack = BuildNoiseTrack(noiseAudio, nearRir, trial.SpatializeNoise && !trial.IsRealRecorded, totalSamples, trial.SignalToNoiseRatioDb);
        var mic = new float[totalSamples];
        long clipped = 0;
        for (int i = 0; i < totalSamples; i++)
        {
            float v = nearTrack[i] + (noiseTrack.Length > 0 ? noiseTrack[i] : 0f);
            if (v > 0.98f || v < -0.98f)
            {
                v = Math.Clamp(v, -0.98f, 0.98f);
                clipped++;
            }
            mic[i] = v;
        }

        OracleSpeechActivity turn2Activity = OracleSpeechActivity.Analyze(turn2Prepared, SampleRate, startupGuardMs: 0, minimumSpeechMs: 120);
        long oracleOnset = turn2Activity.Available && turn2Activity.FirstSpeechSample >= 0 ? turn2Start + turn2Activity.FirstSpeechSample : turn2Start;
        long oracleEnd = turn2Activity.Available && turn2Activity.LastSpeechSampleExclusive >= 0 ? turn2Start + turn2Activity.LastSpeechSampleExclusive : turn2End;
        long candStart = Math.Max(turn1End + SampleRate / 4, oracleOnset - SampleRate / 20);
        long candEnd = Math.Min(totalSamples, oracleEnd + SampleRate / 10);
        int activeMs = turn2Activity.Available ? turn2Activity.ActiveDurationMs : checked((int)(turn2Prepared.Length * 1000L / SampleRate));

        return new SynthesizedSpeakerScene(
            mic,
            new float[totalSamples],
            nearTrack,
            totalSamples,
            candStart,
            candEnd,
            oracleOnset,
            oracleEnd,
            activeMs,
            WarmupTurnStartSample: turn1Start,
            WarmupTurnEndSampleExclusive: turn1End,
            HasPlaybackActive: false,
            PlaybackActiveStartSample: 0,
            PlaybackActiveEndSampleExclusive: 0,
            ClippedSampleRatio: totalSamples > 0 ? clipped / (double)totalSamples : 0);
    }

    private static SynthesizedSpeakerScene SynthesizeRealHardwareEcho(float[] realMic, float[] realRender, int warmupDurationMs)
    {
        int totalSamples = Math.Min(realMic.Length, realRender.Length);
        var mic = new float[totalSamples];
        var render = new float[totalSamples];
        realMic.AsSpan(0, totalSamples).CopyTo(mic);
        realRender.AsSpan(0, totalSamples).CopyTo(render);

        int warmupSamples = Math.Min(totalSamples / 3, checked(Math.Max(SampleRate, warmupDurationMs * SampleRate / 1000)));
        long candStart = Math.Max(0, warmupSamples);
        long candEnd = Math.Max(candStart + SampleRate / 2, totalSamples);

        return new SynthesizedSpeakerScene(
            mic,
            render,
            new float[totalSamples],
            totalSamples,
            candStart,
            candEnd,
            candStart,
            candEnd,
            checked((int)((candEnd - candStart) * 1000 / SampleRate)),
            WarmupTurnStartSample: -1,
            WarmupTurnEndSampleExclusive: -1,
            HasPlaybackActive: true,
            PlaybackActiveStartSample: 0,
            PlaybackActiveEndSampleExclusive: totalSamples,
            ClippedSampleRatio: 0);
    }

    private static float[] PrepareNearTrack(float[] nearAudio, float[]? nearRir)
    {
        float[] processed = nearRir is { Length: > 1 }
            ? PartitionedFirConvolver.Convolve(nearAudio, PrepareImpulse(nearRir))
            : (float[])nearAudio.Clone();
        ScaleToActiveLevel(processed, NearEndActiveSpeechLevel);
        return processed;
    }

    private static float[] BuildNoiseTrack(float[]? noiseAudio, float[]? nearRir, bool spatialize, int totalSamples, double snrDb)
    {
        if (noiseAudio is not { Length: > 0 } || !double.IsFinite(snrDb) || snrDb >= 60.0)
            return [];

        float[] repeated = RepeatOrTrim(noiseAudio, totalSamples);
        if (spatialize && nearRir is { Length: > 1 })
        {
            float[] conv = PartitionedFirConvolver.Convolve(repeated, PrepareImpulse(nearRir));
            repeated = conv.Length >= totalSamples ? conv[..totalSamples] : conv;
        }

        double desiredNoiseRms = NearEndActiveSpeechLevel / Math.Pow(10.0, snrDb / 20.0);
        double currentRms = OracleSpeechActivity.ComputeRms(repeated);
        if (currentRms > 1e-9)
        {
            double scale = desiredNoiseRms / currentRms;
            for (int i = 0; i < repeated.Length; i++)
                repeated[i] = (float)(repeated[i] * scale);
        }
        return repeated;
    }

    private static float[] BuildEchoImpulse(float[]? echoRir, int delayMs)
    {
        float[] baseImpulse = echoRir is { Length: > 0 } ? PrepareImpulse(echoRir) : [1f];
        int delaySamples = Math.Max(0, checked(delayMs * SampleRate / 1000));
        if (delaySamples == 0)
            return baseImpulse;
        var delayed = new float[delaySamples + baseImpulse.Length];
        baseImpulse.CopyTo(delayed.AsSpan(delaySamples));
        return delayed;
    }

    public static double ComputeDrrDb(ReadOnlySpan<float> rir)
    {
        if (rir.IsEmpty)
            return 20.0;
        int peakIdx = 0;
        float peak = 0;
        for (int i = 0; i < rir.Length; i++)
        {
            float abs = MathF.Abs(rir[i]);
            if (abs > peak)
            {
                peak = abs;
                peakIdx = i;
            }
        }
        if (peak <= 1e-9f)
            return 20.0;

        int directOnset = FindDirectOnset(rir, peakIdx, peak);
        int dirStart = Math.Max(0, directOnset - 16);
        int dirEnd = Math.Min(rir.Length, directOnset + 160); // 10ms direct-path window
        double eDir = 0;
        double eTot = 0;
        for (int i = dirStart; i < rir.Length; i++)
        {
            double e = (double)rir[i] * rir[i];
            eTot += e;
            if (i < dirEnd)
                eDir += e;
        }
        double eRev = Math.Max(1e-12, eTot - eDir);
        return 10.0 * Math.Log10(Math.Max(1e-12, eDir) / eRev);
    }

    private static int FindDirectOnset(ReadOnlySpan<float> rir, int peakIdx, float peak)
    {
        float threshold = peak * 0.15f;
        for (int i = 0; i <= peakIdx; i++)
        {
            if (MathF.Abs(rir[i]) >= threshold)
                return i;
        }
        return peakIdx;
    }

    private static float[] PrepareImpulse(float[] rir)
    {
        int peakIdx = 0;
        float peak = 0;
        for (int i = 0; i < rir.Length; i++)
        {
            float abs = MathF.Abs(rir[i]);
            if (abs > peak)
            {
                peak = abs;
                peakIdx = i;
            }
        }
        if (peak <= 1e-9f)
            return [1f];

        int onset = FindDirectOnset(rir, peakIdx, peak);
        int start = Math.Max(0, onset - 16);
        int length = Math.Min(MaximumRirSamples, rir.Length - start);
        var trimmed = new float[length];
        double energy = 0;
        for (int i = 0; i < length; i++)
        {
            float v = rir[start + i];
            trimmed[i] = v;
            energy += (double)v * v;
        }
        double norm = Math.Sqrt(energy);
        if (norm > 1e-9)
        {
            float inv = (float)(1.0 / norm);
            for (int i = 0; i < length; i++)
                trimmed[i] *= inv;
        }
        return trimmed;
    }

    private static void ScaleToActiveLevel(float[] samples, double targetActiveLevel)
    {
        double active = OracleSpeechActivity.ActiveSpeechLevel(samples, SampleRate);
        if (active <= 1e-9)
            active = OracleSpeechActivity.ComputeRms(samples);
        if (active <= 1e-9)
            return;
        double scale = targetActiveLevel / active;
        for (int i = 0; i < samples.Length; i++)
            samples[i] = (float)(samples[i] * scale);
    }

    private static float[] RepeatOrTrim(float[] source, int targetLength)
    {
        var result = new float[targetLength];
        if (source.Length == 0)
            return result;
        int offset = 0;
        while (offset < targetLength)
        {
            int copy = Math.Min(source.Length, targetLength - offset);
            source.AsSpan(0, copy).CopyTo(result.AsSpan(offset, copy));
            offset += copy;
        }
        return result;
    }

    private static float[] ApplyClockDrift(ReadOnlySpan<float> input, int driftPpm)
    {
        var output = new float[input.Length];
        if (driftPpm == 0 || input.Length < 2)
        {
            input.CopyTo(output);
            return output;
        }

        double ratio = 1.0 + driftPpm / 1_000_000.0;
        for (int i = 0; i < output.Length; i++)
        {
            double srcPos = i * ratio;
            int idx = (int)Math.Floor(srcPos);
            if (idx < 0 || idx >= input.Length - 1)
                break;
            double frac = srcPos - idx;
            output[i] = (float)(input[idx] * (1.0 - frac) + input[idx + 1] * frac);
        }
        return output;
    }

    private static void ApplyLoudspeakerNonlinearity(float[] samples)
    {
        const double drive = 1.8;
        double invNorm = 1.0 / Math.Tanh(drive);
        for (int i = 0; i < samples.Length; i++)
        {
            double x = samples[i];
            double warped = Math.Tanh(drive * x) * invNorm;
            samples[i] = (float)(0.85 * warped + 0.15 * x * x * Math.Sign(x));
        }
    }
}
