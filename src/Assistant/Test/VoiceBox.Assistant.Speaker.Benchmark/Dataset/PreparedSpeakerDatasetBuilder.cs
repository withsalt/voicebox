using System.Collections.Concurrent;
using System.Text.Json;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal static class PreparedSpeakerDatasetBuilder
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
    };

    public static SpeakerDatasetSummary Build(SpeakerBenchmarkOptions options, string gitCommit)
    {
        ArgumentNullException.ThrowIfNull(options);
        string outDir = Path.GetFullPath(options.PreparedOutputDir);
        Directory.CreateDirectory(outDir);

        Console.WriteLine($"[Prepare] Scanning source corpora (speakerRoot={options.SpeakerDatasetsRoot}, kwsRoot={options.KwsDatasetsRoot})...");
        ScannedDatasetPool pool = DatasetCorpusScanner.Scan(options);
        Console.WriteLine(
            $"[Prepare] Scanned test-only pools: speakers={pool.Speakers.Count}, butRirs={pool.ButTestRirs.Count}, " +
            $"dnsRirs={pool.DnsTestRirs.Count}, dnsNoises={pool.DnsTestNoises.Count}, musanNoise={pool.MusanTestNoises.Count}, " +
            $"musanMusic={pool.MusanTestMusic.Count}, wenetFarEnd={pool.WenetTestFarEnd.Count}, aecRealEcho={pool.AecRealEchoPairs.Count}.");

        var rng = new Random(options.PrepareSeed);
        var materializer = new AssetMaterializer(outDir, options.MaterializationMode, options.FfmpegPath);

        // 1. Materialize shared acoustic assets (RIRs, noises, music, far-end TTS, synthesized Chinese babble, real AEC echo).
        List<string> butRirRel = pool.ButTestRirs.Select((p, i) => materializer.AddDirectWave(p, $"assets/rirs/but_{i:D3}.wav")).ToList();
        List<string> dnsRirRel = pool.DnsTestRirs.Take(50).Select((p, i) => materializer.AddDirectWave(p, $"assets/rirs/dns_{i:D3}.wav")).ToList();
        List<string> allRirs = [.. butRirRel, .. dnsRirRel];
        if (allRirs.Count == 0)
            throw new InvalidOperationException("No test RIR files found in BUT_ReverbDB or DNS SLR26.");

        // Classify RIRs by measured Direct-to-Reverberant Ratio (DRR) so desktop near-field trials never use cathedral hall RIRs!
        var nearFieldRirs = new List<string>();
        var echoRirs = new List<string>();
        var farFieldRirs = new List<string>();
        foreach (string rel in allRirs)
        {
            string srcPath = rel.StartsWith("assets/rirs/but_", StringComparison.Ordinal)
                ? pool.ButTestRirs[int.Parse(rel["assets/rirs/but_".Length..^4])]
                : pool.DnsTestRirs[int.Parse(rel["assets/rirs/dns_".Length..^4])];
            try
            {
                float[] irSamples = WaveAudioCodec.LoadMono(srcPath, SampleRate).Samples;
                double drr = AcousticSceneSynthesizer.ComputeDrrDb(irSamples);
                if (drr >= 3.0)
                    nearFieldRirs.Add(rel);
                if (drr is >= -3.5 and <= 8.0)
                    echoRirs.Add(rel);
                if (drr is >= -6.5 and <= 2.5)
                    farFieldRirs.Add(rel);
            }
            catch
            {
                // Skip unreadable RIR
            }
        }
        if (nearFieldRirs.Count == 0) nearFieldRirs.AddRange(dnsRirRel.Count > 0 ? dnsRirRel : allRirs);
        if (echoRirs.Count == 0) echoRirs.AddRange(allRirs);
        if (farFieldRirs.Count == 0) farFieldRirs.AddRange(allRirs);
        Console.WriteLine($"[Prepare] Stratified RIRs by DRR: nearField(>=+3dB)={nearFieldRirs.Count}, echo(-3.5..+8dB)={echoRirs.Count}, farField(-6.5..+2.5dB)={farFieldRirs.Count}.");

        List<string> dnsNoiseRel = pool.DnsTestNoises.Take(70).Select((p, i) => materializer.AddDirectWave(p, $"assets/noises/dns_{i:D3}.wav")).ToList();
        List<string> musanNoiseRel = pool.MusanTestNoises.Take(35).Select((p, i) => materializer.AddDirectWave(p, $"assets/noises/musan_n_{i:D3}.wav")).ToList();
        List<string> envNoises = [.. dnsNoiseRel, .. musanNoiseRel];
        List<string> musicNoises = pool.MusanTestMusic.Take(35).Select((p, i) => materializer.AddDirectWave(p, $"assets/noises/musan_m_{i:D3}.wav")).ToList();
        List<string> farEndRel = pool.WenetTestFarEnd.Take(100).Select((p, i) => materializer.AddDirectWave(p, $"assets/farend_tts/wenet_{i:D3}.wav")).ToList();

        // Synthesize 28 multi-talker Chinese babble background tracks from held-out WenetSpeech4TTS clips (strictly separate from farEndRel[0..99]).
        List<string> chineseBabbleRel = BuildChineseBabbleTracks(pool.WenetTestFarEnd.Skip(100).ToList(), outDir, count: 28, rng);

        // Real hardware pure-echo pairs from AEC-Challenge.
        var realEchoRel = new List<(string PairId, string SubSet, string MicRel, string RenderRel, double Duration)>();
        for (int i = 0; i < Math.Min(150, pool.AecRealEchoPairs.Count); i++)
        {
            ScannedRealEchoPair pair = pool.AecRealEchoPairs[i];
            string micRel = materializer.AddDirectWave(pair.MicPath, $"assets/real_echo/aec_{i:D3}_mic.wav");
            string renRel = materializer.AddDirectWave(pair.RenderPath, $"assets/real_echo/aec_{i:D3}_lpb.wav");
            realEchoRel.Add((pair.PairId, pair.CorpusSubSet, micRel, renRel, pair.DurationSeconds));
        }

        // 2. Partition test speakers by corpus and select balanced owners + impostor pools.
        List<ScannedSpeaker> cnSpks = SelectSpeakers(pool, "cnceleb1", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> ramcSpks = SelectSpeakers(pool, "magicdata_ramc", minUtts: 14, options.PrepareSeed);
        List<ScannedSpeaker> aishell1Spks = SelectSpeakers(pool, "aishell1", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> aishell3Spks = SelectSpeakers(pool, "aishell3", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> thchsSpks = SelectSpeakers(pool, "thchs30", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> mobvoiSpks = SelectSpeakers(pool, "mobvoi_ptest", minUtts: 20, options.PrepareSeed);
        List<ScannedSpeaker> threeDSpks = SelectSpeakers(pool, "3dspeaker_test", minUtts: 12, options.PrepareSeed);
        List<ScannedSpeaker> aliSpks = SelectSpeakers(pool, "alimeeting_test", minUtts: 7, options.PrepareSeed);

        var owners = new List<SpeakerOwnerEntry>();
        var ownerTestUtts = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        var ownerShortUtts = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        var ownerMeta = new Dictionary<string, ScannedSpeaker>(StringComparer.Ordinal);
        var usedAsEnrollOrTest = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        // --- General multi-scenario owners (S1, S2, S3, S4, S5, S7): 30 CN-Celeb1 + 30 RAMC + 10 AISHELL-1 + 10 AISHELL-3 = 80 owners ---
        var generalOwnerIds = new List<string>();
        var cnOwnerIds = new List<string>();
        var ramcOwnerIds = new List<string>();
        var cleanReadOwnerIds = new List<string>();

        List<ScannedSpeaker> cnOwners = cnSpks.Where(s => s.NormalUtterances.Select(u => u.Genre).Distinct().Count() >= 2).Take(30).ToList();
        List<ScannedSpeaker> ramcOwners = ramcSpks.Where(s => s.ShortUtterances.Count >= 6 && s.PartnerSpeakerKeys.Count >= 1).Take(30).ToList();
        List<ScannedSpeaker> a1Owners = aishell1Spks.Take(10).ToList();
        List<ScannedSpeaker> a3Owners = aishell3Spks.Take(10).ToList();

        void RegisterGeneralOwner(ScannedSpeaker spk, List<string> groupList)
        {
            string ownerId = SanitizeId(spk.SpeakerKey);
            ownerMeta[ownerId] = spk;

            List<ScannedUtterance> ordered = OrderForEnrollAndTest(spk);
            List<ScannedUtterance> cleanEnroll = ordered.Take(5).ToList();
            List<ScannedUtterance> dtEnroll = ordered.Skip(5).Take(2).ToList();
            List<ScannedUtterance> testPool = ordered.Skip(7).Take(20).ToList();
            List<ScannedUtterance> shortPool = spk.ShortUtterances.Take(14).ToList();

            var cleanPaths = cleanEnroll.Select((u, idx) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/enroll_clean_{idx:D2}.wav")).ToList();
            var dtPaths = dtEnroll.Select((u, idx) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/enroll_dt_{idx:D2}.wav")).ToList();
            var testPaths = testPool.Select((u, idx) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/test_{idx:D2}.wav")).ToList();
            var shortPaths = shortPool.Select((u, idx) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/short_{idx:D2}.wav")).ToList();

            foreach (ScannedUtterance u in cleanEnroll.Concat(dtEnroll).Concat(testPool).Concat(shortPool))
                usedAsEnrollOrTest.Add(u.UtteranceId);

            string baseNearRir = Pick(nearFieldRirs, rng);
            string baseEchoRir = Pick(echoRirs, rng);
            string baseAmbient = Pick(envNoises, rng);
            string calTts = Pick(farEndRel, rng);
            string baseRoom = ExtractRoomTag(baseNearRir);

            owners.Add(new SpeakerOwnerEntry(
                ownerId,
                spk.Corpus,
                spk.RawSpeakerId,
                spk.Gender,
                "general",
                IsRealRecordedNoExtraRir: false,
                baseRoom,
                baseNearRir,
                baseEchoRir,
                baseAmbient,
                calTts,
                cleanPaths,
                dtPaths,
                WakeupEnrollPaths: [],
                SessionId: spk.Sessions.FirstOrDefault()));
            ownerTestUtts[ownerId] = testPaths;
            ownerShortUtts[ownerId] = shortPaths;
            generalOwnerIds.Add(ownerId);
            groupList.Add(ownerId);
        }

        foreach (ScannedSpeaker s in cnOwners) RegisterGeneralOwner(s, cnOwnerIds);
        foreach (ScannedSpeaker s in ramcOwners) RegisterGeneralOwner(s, ramcOwnerIds);
        foreach (ScannedSpeaker s in a1Owners) RegisterGeneralOwner(s, cleanReadOwnerIds);
        foreach (ScannedSpeaker s in a3Owners) RegisterGeneralOwner(s, cleanReadOwnerIds);

        // Build disjoint impostor pool for S1–S5 & S7 from non-owner test speakers + partner speakers.
        var generalImpostorAssets = new List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)>();
        var ownerKeysSet = new HashSet<string>(owners.Select(o => o.Corpus + ":" + o.RawSpeakerId), StringComparer.Ordinal);
        IEnumerable<ScannedSpeaker> generalImpostorSpks = cnSpks.Skip(30).Take(45)
            .Concat(ramcSpks.Where(s => !ownerKeysSet.Contains(s.SpeakerKey)).Take(35))
            .Concat(aishell1Spks.Skip(10).Take(10))
            .Concat(aishell3Spks.Skip(10).Take(20))
            .Concat(thchsSpks.Take(10));

        // Also include RAMC partners (even if one is an owner, its utterances can act as partner impostor for the OTHER speaker — zero self-overlap!).
        var ramcPartnerRelMap = new Dictionary<string, (List<string> Normals, List<string> Shorts, string Gender)>(StringComparer.Ordinal);
        foreach (ScannedSpeaker spk in ramcSpks.Take(65))
        {
            string sid = SanitizeId(spk.SpeakerKey);
            var nPaths = spk.NormalUtterances.Skip(7).Take(6).Select((u, i) => materializer.AddUtterance(u, $"assets/impostors/{sid}/norm_{i:D2}.wav")).ToList();
            var sPaths = spk.ShortUtterances.Take(8).Select((u, i) => materializer.AddUtterance(u, $"assets/impostors/{sid}/short_{i:D2}.wav")).ToList();
            ramcPartnerRelMap[spk.SpeakerKey] = (nPaths, sPaths, spk.Gender);
        }

        foreach (ScannedSpeaker spk in generalImpostorSpks)
        {
            string sid = SanitizeId(spk.SpeakerKey);
            foreach ((ScannedUtterance u, int idx) in spk.NormalUtterances.Take(5).Select((u, i) => (u, i)))
            {
                string rel = materializer.AddUtterance(u, $"assets/impostors/{sid}/imp_{idx:D2}.wav");
                generalImpostorAssets.Add((spk.SpeakerKey, spk.Corpus, spk.Gender, rel, false, spk.Sessions.FirstOrDefault()));
            }
            foreach ((ScannedUtterance u, int idx) in spk.ShortUtterances.Take(4).Select((u, i) => (u, i)))
            {
                string rel = materializer.AddUtterance(u, $"assets/impostors/{sid}/imp_short_{idx:D2}.wav");
                generalImpostorAssets.Add((spk.SpeakerKey, spk.Corpus, spk.Gender, rel, true, spk.Sessions.FirstOrDefault()));
            }
        }

        // --- S6 Wakeup Same-Word Owners (Mobvoi p_test: 60 gender-balanced owners) ---
        var mobvoiOwners = new List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<(string Rel, int Kw)>> TestBuckets)>();
        List<ScannedSpeaker> mobMale = mobvoiSpks.Where(s => s.Gender == "M").Take(30).ToList();
        List<ScannedSpeaker> mobFemale = mobvoiSpks.Where(s => s.Gender == "F").Take(30).ToList();
        foreach (ScannedSpeaker spk in mobMale.Concat(mobFemale))
        {
            List<ScannedUtterance> clean1m = spk.NormalUtterances
                .Where(u => u.Distance == "1m" && u.NoiseVolume == "00db")
                .ToList();
            if (clean1m.Count < 6)
                clean1m = spk.NormalUtterances.Where(u => u.Distance == "1m").ToList();
            if (clean1m.Count < 6)
                continue;

            string ownerId = SanitizeId(spk.SpeakerKey);
            ownerMeta[ownerId] = spk;
            List<ScannedUtterance> kw0Enroll = clean1m.Where(u => u.KeywordId == 0).Take(3).ToList();
            List<ScannedUtterance> kw1Enroll = clean1m.Where(u => u.KeywordId == 1).Take(3).ToList();
            List<ScannedUtterance> enrollAll = [.. kw0Enroll, .. kw1Enroll];
            if (enrollAll.Count < 4)
                enrollAll = clean1m.Take(6).ToList();

            var enrollIds = enrollAll.Select(static u => u.UtteranceId).ToHashSet(StringComparer.Ordinal);
            List<string> cleanEnrollPaths = enrollAll.Take(5).Select((u, i) => materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/enroll_c_{i:D2}.wav")).ToList();
            List<string> wakeEnrollPaths = enrollAll.Take(3).Select((u, i) => materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/enroll_w_{i:D2}.wav")).ToList();

            var buckets = new Dictionary<string, List<(string Rel, int Kw)>>(StringComparer.Ordinal)
            {
                ["near_1m_quiet"] = [],
                ["mid_3m_tv"] = [],
                ["far_5m_music"] = [],
            };
            int testCounter = 0;
            foreach (ScannedUtterance u in spk.NormalUtterances)
            {
                if (enrollIds.Contains(u.UtteranceId))
                    continue;
                int kw = u.KeywordId ?? 0;
                if (u.Distance == "1m" && u.NoiseVolume == "00db" && buckets["near_1m_quiet"].Count < 4)
                    buckets["near_1m_quiet"].Add((materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/t_{testCounter++:D2}.wav"), kw));
                else if (u.Distance == "3m" && string.Equals(u.NoiseType, "TV", StringComparison.OrdinalIgnoreCase) && buckets["mid_3m_tv"].Count < 4)
                    buckets["mid_3m_tv"].Add((materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/t_{testCounter++:D2}.wav"), kw));
                else if (u.Distance == "5m" && string.Equals(u.NoiseType, "music", StringComparison.OrdinalIgnoreCase) && buckets["far_5m_music"].Count < 4)
                    buckets["far_5m_music"].Add((materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/t_{testCounter++:D2}.wav"), kw));
            }
            if (buckets.Values.Sum(static l => l.Count) < 4)
                continue;

            owners.Add(new SpeakerOwnerEntry(
                ownerId,
                spk.Corpus,
                spk.RawSpeakerId,
                spk.Gender,
                "wakeup_mobvoi",
                IsRealRecordedNoExtraRir: true,
                BaseRoomId: "mobvoi_real_room",
                BaseNearRirPath: null,
                BaseEchoRirPath: null,
                BaseAmbientNoisePath: null,
                CalibrationTtsPath: null,
                CleanEnrollPaths: cleanEnrollPaths,
                DoubleTalkEnrollPaths: [],
                WakeupEnrollPaths: wakeEnrollPaths));
            mobvoiOwners.Add((ownerId, spk, buckets));
        }

        // Mobvoi impostor utterances from non-owner p_test speakers (same keywords 0 & 1!).
        var mobvoiOwnerKeys = mobvoiOwners.Select(static x => x.Spk.SpeakerKey).ToHashSet(StringComparer.Ordinal);
        var mobvoiImpostors = new List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)>();
        foreach (ScannedSpeaker spk in mobvoiSpks.Where(s => !mobvoiOwnerKeys.Contains(s.SpeakerKey)).Take(80))
        {
            string sid = SanitizeId(spk.SpeakerKey);
            int idx = 0;
            foreach (ScannedUtterance u in spk.NormalUtterances.Where(u => u.Distance is "1m" or "3m").Take(6))
            {
                string bucket = u.Distance == "1m" && u.NoiseVolume == "00db" ? "near_1m_quiet" : "mid_3m_noisy";
                string rel = materializer.AddUtterance(u, $"assets/wakeups/imp_{sid}_{idx++:D2}.wav");
                mobvoiImpostors.Add((spk.SpeakerKey, spk.Gender, u.KeywordId ?? 0, bucket, rel));
            }
        }

        // --- S8a 3D-Speaker Multi-Device / Multi-Distance / Multi-Dialect (40 owners) ---
        var threeDOwners = new List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<string>> Buckets)>();
        var threeDImpostors = new List<(string SpkKey, string Rel)>();
        List<ScannedSpeaker> threeDCandidates = threeDSpks
            .OrderByDescending(s => s.NormalUtterances.Select(u => u.Distance).Distinct().Count() + s.NormalUtterances.Select(u => u.Dialect).Distinct().Count())
            .ThenBy(static s => s.SpeakerKey, StringComparer.Ordinal)
            .ToList();
        foreach (ScannedSpeaker spk in threeDCandidates.Take(40))
        {
            var groupedByDev = spk.NormalUtterances
                .GroupBy(u => (Dev: u.Device ?? "Device00", Dist: u.Distance ?? "Distance00", Dial: u.Dialect ?? "Dialect00"))
                .OrderByDescending(g => g.Key.Dist == "Distance00" && g.Key.Dial == "Dialect00" ? 1000 + g.Count() : g.Count())
                .ToList();
            if (groupedByDev.Count == 0 || groupedByDev[0].Count() < 5)
                continue;

            var enrollGroup = groupedByDev[0];
            List<ScannedUtterance> enrollUtts = enrollGroup.Take(5).ToList();
            var enrollIds = enrollUtts.Select(static u => u.UtteranceId).ToHashSet(StringComparer.Ordinal);
            string ownerId = SanitizeId(spk.SpeakerKey);
            ownerMeta[ownerId] = spk;

            List<string> enrollPaths = enrollUtts.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/enroll_{i:D2}.wav")).ToList();
            var buckets = new Dictionary<string, List<string>>(StringComparer.Ordinal)
            {
                ["cross_device"] = [],
                ["cross_distance"] = [],
                ["cross_dialect"] = [],
                ["same_condition"] = [],
            };
            int tc = 0;
            foreach (ScannedUtterance u in spk.NormalUtterances)
            {
                if (enrollIds.Contains(u.UtteranceId))
                    continue;
                bool diffDev = u.Device != enrollGroup.Key.Dev;
                bool diffDist = u.Distance != enrollGroup.Key.Dist;
                bool diffDial = u.Dialect != enrollGroup.Key.Dial;
                if (diffDial && buckets["cross_dialect"].Count < 4)
                    buckets["cross_dialect"].Add(materializer.AddUtterance(u, $"assets/owners/{ownerId}/t_{tc++:D2}.wav"));
                else if (diffDist && buckets["cross_distance"].Count < 4)
                    buckets["cross_distance"].Add(materializer.AddUtterance(u, $"assets/owners/{ownerId}/t_{tc++:D2}.wav"));
                else if (diffDev && buckets["cross_device"].Count < 4)
                    buckets["cross_device"].Add(materializer.AddUtterance(u, $"assets/owners/{ownerId}/t_{tc++:D2}.wav"));
                else if (!diffDev && !diffDist && !diffDial && buckets["same_condition"].Count < 2)
                    buckets["same_condition"].Add(materializer.AddUtterance(u, $"assets/owners/{ownerId}/t_{tc++:D2}.wav"));
            }
            if (buckets.Values.Sum(static l => l.Count) < 3)
                continue;

            owners.Add(new SpeakerOwnerEntry(
                ownerId,
                spk.Corpus,
                spk.RawSpeakerId,
                spk.Gender,
                "3dspeaker_real",
                IsRealRecordedNoExtraRir: true,
                BaseRoomId: "3dspeaker_real",
                BaseNearRirPath: null,
                BaseEchoRirPath: null,
                BaseAmbientNoisePath: null,
                CalibrationTtsPath: null,
                CleanEnrollPaths: enrollPaths,
                DoubleTalkEnrollPaths: [],
                WakeupEnrollPaths: [],
                PrimaryEnrollDevice: enrollGroup.Key.Dev,
                PrimaryEnrollDistance: enrollGroup.Key.Dist,
                PrimaryEnrollDialect: enrollGroup.Key.Dial));
            threeDOwners.Add((ownerId, spk, buckets));
        }

        var threeDOwnerKeys = threeDOwners.Select(static x => x.Spk.SpeakerKey).ToHashSet(StringComparer.Ordinal);
        foreach (ScannedSpeaker spk in threeDSpks.Where(s => !threeDOwnerKeys.Contains(s.SpeakerKey)).Take(70))
        {
            string sid = SanitizeId(spk.SpeakerKey);
            int idx = 0;
            foreach (ScannedUtterance u in spk.NormalUtterances.Take(4))
                threeDImpostors.Add((spk.SpeakerKey, materializer.AddUtterance(u, $"assets/impostors/{sid}/t_{idx++:D2}.wav")));
        }

        // --- S8b AliMeeting Real Far-Field Meeting & Real Overlap (up to 30 owners) ---
        var aliOwners = new List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)>();
        foreach (ScannedSpeaker spk in aliSpks.Take(32))
        {
            List<ScannedUtterance> nearEnroll = spk.NormalUtterances.Where(u => u.Genre == "meeting_near").Take(5).ToList();
            List<ScannedUtterance> farClean = spk.NormalUtterances.Where(u => u.Genre == "meeting_far_clean").Take(5).ToList();
            List<ScannedUtterance> farOverlap = spk.NormalUtterances.Where(u => u.Genre == "meeting_far_overlap").Take(4).ToList();
            if (nearEnroll.Count < 5 || (farClean.Count + farOverlap.Count) < 2)
                continue;

            string ownerId = SanitizeId(spk.SpeakerKey);
            ownerMeta[ownerId] = spk;
            List<string> enrollPaths = nearEnroll.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/near_enroll_{i:D2}.wav")).ToList();
            List<string> cleanPaths = farClean.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/far_clean_{i:D2}.wav")).ToList();
            List<string> ovPaths = farOverlap.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/far_ov_{i:D2}.wav")).ToList();

            owners.Add(new SpeakerOwnerEntry(
                ownerId,
                spk.Corpus,
                spk.RawSpeakerId,
                spk.Gender,
                "alimeeting_real",
                IsRealRecordedNoExtraRir: true,
                BaseRoomId: spk.Sessions.FirstOrDefault(),
                BaseNearRirPath: null,
                BaseEchoRirPath: null,
                BaseAmbientNoisePath: null,
                CalibrationTtsPath: null,
                CleanEnrollPaths: enrollPaths,
                DoubleTalkEnrollPaths: [],
                WakeupEnrollPaths: [],
                SessionId: spk.Sessions.FirstOrDefault()));
            aliOwners.Add((ownerId, spk, cleanPaths, ovPaths));
        }

        // --- S9 CustomReal optional home recordings ---
        var customOwners = new List<(string OwnerId, List<string> Pos, List<string> Neg)>();
        foreach (ScannedSpeaker spk in pool.Speakers.Values.Where(s => s.Corpus == "custom_real").OrderBy(static s => s.SpeakerKey, StringComparer.Ordinal))
        {
            List<ScannedUtterance> en = spk.NormalUtterances.Where(u => u.Genre == "enroll").ToList();
            List<ScannedUtterance> pos = spk.NormalUtterances.Where(u => u.Genre == "positive").ToList();
            List<ScannedUtterance> neg = spk.NormalUtterances.Where(u => u.Genre == "negative").ToList();
            if (en.Count < 2 || (pos.Count + neg.Count) == 0)
                continue;
            string ownerId = SanitizeId(spk.SpeakerKey);
            List<string> enPaths = en.Select((u, i) => materializer.AddUtterance(u, $"assets/custom/{ownerId}/enroll_{i:D2}.wav")).ToList();
            List<string> posPaths = pos.Select((u, i) => materializer.AddUtterance(u, $"assets/custom/{ownerId}/pos_{i:D2}.wav")).ToList();
            List<string> negPaths = neg.Select((u, i) => materializer.AddUtterance(u, $"assets/custom/{ownerId}/neg_{i:D2}.wav")).ToList();
            owners.Add(new SpeakerOwnerEntry(
                ownerId,
                "custom_real",
                spk.RawSpeakerId,
                "U",
                "custom_real",
                IsRealRecordedNoExtraRir: true,
                BaseRoomId: "custom_home",
                BaseNearRirPath: null,
                BaseEchoRirPath: null,
                BaseAmbientNoisePath: null,
                CalibrationTtsPath: null,
                CleanEnrollPaths: enPaths,
                DoubleTalkEnrollPaths: [],
                WakeupEnrollPaths: []));
            customOwners.Add((ownerId, posPaths, negPaths));
        }

        // 3. Execute parallel asset materialization (hardlinks + ffmpeg flac transcode + wav slicing).
        Console.WriteLine($"[Prepare] Materializing {materializer.PendingCount} audio assets ({options.MaterializationMode})...");
        materializer.ExecuteAll();
        Console.WriteLine($"[Prepare] Materialized {materializer.CompletedCount} assets.");

        var ownerById = owners.ToDictionary(static o => o.OwnerId, StringComparer.Ordinal);

        // 4. Construct all 8 (+ optional S9) realistic trial scenarios!
        var trials = new List<SpeakerTrialCase>(5200);
        int trialSeq = 0;

        // ==================== S1: SingleTalkCore (~800: 320 pos / 480 neg) ====================
        AddS1SingleTalkCore(trials, ref trialSeq, generalOwnerIds, cnOwnerIds, ownerById, ownerTestUtts, generalImpostorAssets, envNoises, rng);

        // ==================== S2: SingleTalkShort (~650: 300 pos / 350 neg) ====================
        AddS2SingleTalkShort(trials, ref trialSeq, ramcOwnerIds, ownerById, ownerMeta, ownerShortUtts, ramcPartnerRelMap, generalImpostorAssets, envNoises, rng);

        // ==================== S3: NoisyReverb (~900: 450 pos / 450 neg) ====================
        AddS3NoisyReverb(trials, ref trialSeq, generalOwnerIds, ownerById, ownerTestUtts, generalImpostorAssets, farFieldRirs, envNoises, musicNoises, chineseBabbleRel, rng);

        // ==================== S4: BargeInDoubleTalk (~750: 400 pos / 350 neg) ====================
        AddS4BargeInDoubleTalk(trials, ref trialSeq, generalOwnerIds, ramcOwnerIds, ownerById, ownerTestUtts, ownerShortUtts, generalImpostorAssets, echoRirs, envNoises, farEndRel, rng);

        // ==================== S5: BargeInPureEcho (~350 neg, >= 1.8h exposure) ====================
        AddS5BargeInPureEcho(trials, ref trialSeq, generalOwnerIds, ownerById, echoRirs, envNoises, farEndRel, realEchoRel, rng);

        // ==================== S6: WakeupSameWord (~700: 350 pos / 350 neg) ====================
        AddS6WakeupSameWord(trials, ref trialSeq, mobvoiOwners, mobvoiImpostors, rng);

        // ==================== S7: WarmSessionSecurity (~350: 150 pos / 200 neg) ====================
        AddS7WarmSessionSecurity(trials, ref trialSeq, generalOwnerIds, ramcOwnerIds, ownerById, ownerMeta, ownerTestUtts, ownerShortUtts, ramcPartnerRelMap, generalImpostorAssets, envNoises, rng);

        // ==================== S8a: RealMultiDomain3DSpeaker (~420: 210 pos / 210 neg) ====================
        AddS8aThreeDSpeaker(trials, ref trialSeq, threeDOwners, threeDImpostors, rng);

        // ==================== S8b: RealMeetingAliMeeting (~220: 110 pos / 110 neg) ====================
        AddS8bAliMeeting(trials, ref trialSeq, aliOwners, rng);

        // ==================== S9: CustomRealHome (optional) ====================
        foreach ((string ownerId, List<string> pos, List<string> neg) in customOwners)
        {
            foreach (string p in pos)
            {
                trials.Add(MakeRealTrial(NextTrialId("S9", ref trialSeq), SpeakerScenarioCategory.CustomRealHome, "custom_home_positive", "SingleTalk", ownerId, $"{ownerId}:pos:{Path.GetFileNameWithoutExtension(p)}", true, "none", ownerId, "U", "custom_real", p, false));
            }
            foreach (string n in neg)
            {
                trials.Add(MakeRealTrial(NextTrialId("S9", ref trialSeq), SpeakerScenarioCategory.CustomRealHome, "custom_home_negative", "SingleTalk", ownerId, $"{ownerId}:neg:{Path.GetFileNameWithoutExtension(n)}", false, "custom_impostor", "custom_impostor", "U", "custom_real", n, false));
            }
        }

        // Tag stratified smoke suite (~200 trials balanced across every scenario & polarity).
        List<SpeakerTrialCase> taggedTrials = TagSmokeSuite(trials, options.PrepareSeed);

        // 5. Compute SHA-256 for every materialized asset referenced by owners or trials.
        Console.WriteLine("[Prepare] Computing SHA-256 digests and verifying zero enroll/test overlap...");
        VerifyZeroEnrollTestOverlap(owners, taggedTrials);
        Dictionary<string, string> assetDigests = ComputeReferencedAssetSha256(outDir, owners, taggedTrials);

        // 6. Write manifest.json, eval_exclusion_manifest.json, dataset_summary.json.
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string datasetName = "VoiceBox-Speaker-Evaluation-v1";
        var manifest = new SpeakerDatasetManifest(
            SchemaVersion: "1.0",
            DatasetName: datasetName,
            CreatedAtUtc: now,
            Seed: options.PrepareSeed,
            GeneratorGitCommit: gitCommit,
            SampleRate: SampleRate,
            MaterializationMode: options.MaterializationMode,
            Owners: owners,
            Trials: taggedTrials,
            AssetSha256: assetDigests);

        File.WriteAllText(Path.Combine(outDir, "manifest.json"), JsonSerializer.Serialize(manifest, JsonOptions));

        var exclusion = BuildExclusionManifest(datasetName, now, pool, options);
        File.WriteAllText(Path.Combine(outDir, "eval_exclusion_manifest.json"), JsonSerializer.Serialize(exclusion, JsonOptions));

        SpeakerDatasetSummary summary = BuildSummary(datasetName, now, owners, taggedTrials, outDir);
        File.WriteAllText(Path.Combine(outDir, "dataset_summary.json"), JsonSerializer.Serialize(summary, JsonOptions));

        Console.WriteLine(
            $"[Prepare] Completed '{datasetName}': owners={summary.TotalOwners}, fullTrials={summary.TotalFullTrials}, " +
            $"smokeTrials={summary.TotalSmokeTrials}, pureEchoHours={summary.PureEchoTotalHours:F2}h.");
        return summary;
    }

    private static string NextTrialId(string prefix, ref int trialSeq) => $"{prefix}-{++trialSeq:D5}";

    private static void AddS1SingleTalkCore(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        List<string> cnOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, List<string>> ownerTestUtts,
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> impostors,
        List<string> envNoises,
        Random rng)
    {
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> normalImps =
            impostors.Where(static i => !i.IsShort).ToList();

        // Positives: 4 per general owner = 320 (CN-Celeb cross-genre marked explicitly).
        foreach (string ownerId in generalOwnerIds)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            List<string> utts = ownerTestUtts[ownerId];
            bool isCn = cnOwnerIds.Contains(ownerId);
            for (int i = 0; i < Math.Min(4, utts.Count); i++)
            {
                string sub = isCn ? "cnceleb_cross_genre" : "clean_normal";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S1", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.SingleTalkCore,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s1:pos:{i}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.RawSpeakerId,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: utts[i],
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: 28.0,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }
        }

        // Negatives: 6 per general owner = 480 (3 random + 3 same-gender hard impostor).
        foreach (string ownerId in generalOwnerIds)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            for (int i = 0; i < 6; i++)
            {
                bool wantSameGender = i >= 3 && owner.Gender is "M" or "F";
                var imp = PickImpostor(normalImps, owner, wantSameGender, rng);
                string sub = wantSameGender ? "impostor_same_gender" : "impostor_random";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S1", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.SingleTalkCore,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s1:neg:{imp.SpeakerKey}:{i}",
                    IsTargetOwner: false,
                    NegativeKind: wantSameGender ? "same_gender_impostor" : "random_impostor",
                    imp.SpeakerKey,
                    imp.Gender,
                    imp.Corpus,
                    NearAudioPath: imp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: 28.0,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }
        }
    }

    private static void AddS2SingleTalkShort(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> ramcOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, ScannedSpeaker> ownerMeta,
        Dictionary<string, List<string>> ownerShortUtts,
        Dictionary<string, (List<string> Normals, List<string> Shorts, string Gender)> ramcPartners,
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> impostors,
        List<string> envNoises,
        Random rng)
    {
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> shortImps =
            impostors.Where(static i => i.IsShort).ToList();
        if (shortImps.Count == 0)
            shortImps = impostors;

        // 30 RAMC owners * 10 short positives = 300 positives; 30 * ~11-12 negatives = ~350 negatives (heavy on same-room partner impostors).
        foreach (string ownerId in ramcOwnerIds)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            List<string> shorts = ownerShortUtts[ownerId];
            for (int i = 0; i < Math.Min(10, shorts.Count); i++)
            {
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S2", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.SingleTalkShort,
                    i < 5 ? "short_ultra_250_450ms" : "short_450_800ms",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s2:pos:{i}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.RawSpeakerId,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: shorts[i],
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: 26.0,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }

            // Partner impostors from the exact same recording room/session!
            ScannedSpeaker spk = ownerMeta[ownerId];
            int negAdded = 0;
            foreach (string partnerKey in spk.PartnerSpeakerKeys)
            {
                if (!ramcPartners.TryGetValue(partnerKey, out var pData))
                    continue;
                List<string> partnerPool = pData.Shorts.Count > 0 ? pData.Shorts : pData.Normals;
                for (int k = 0; k < Math.Min(6, partnerPool.Count) && negAdded < 6; k++)
                {
                    bool sameGender = owner.Gender == pData.Gender && owner.Gender is "M" or "F";
                    trials.Add(new SpeakerTrialCase(
                        NextTrialId("S2", ref trialSeq),
                        "full",
                        SpeakerScenarioCategory.SingleTalkShort,
                        sameGender ? "short_partner_same_gender" : "short_partner_room",
                        "SingleTalk",
                        ownerId,
                        $"{ownerId}:s2:partner:{partnerKey}:{k}",
                        IsTargetOwner: false,
                        NegativeKind: sameGender ? "partner_same_gender" : "partner_impostor",
                        partnerKey,
                        pData.Gender,
                        "magicdata_ramc",
                        NearAudioPath: partnerPool[k],
                        WarmupOwnerAudioPath: null,
                        FarEndAudioPath: null,
                        RealEchoMicPath: null,
                        RealEchoRenderPath: null,
                        NearRirPath: owner.BaseNearRirPath,
                        EchoRirPath: null,
                        PathChangeEchoRirPath: null,
                        NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                        NoiseType: "ambient",
                        IsRealRecorded: false,
                        SpatializeNoise: true,
                        FarEndNonlinear: false,
                        SignalToNoiseRatioDb: 26.0,
                        SignalToEchoRatioDb: 99.0,
                        EchoDelayMs: 0,
                        ClockDriftPpm: 0,
                        NearEndOnsetMs: 200,
                        WarmupDurationMs: 0,
                        StrongUpstreamEvidence: false,
                        SourceDurationSeconds: 0));
                    negAdded++;
                }
            }

            while (negAdded < 12)
            {
                var imp = PickImpostor(shortImps, owner, wantSameGender: negAdded % 2 == 0, rng);
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S2", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.SingleTalkShort,
                    "short_impostor_other",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s2:neg:{imp.SpeakerKey}:{negAdded}",
                    IsTargetOwner: false,
                    NegativeKind: imp.Gender == owner.Gender && owner.Gender is "M" or "F" ? "same_gender_impostor" : "random_impostor",
                    imp.SpeakerKey,
                    imp.Gender,
                    imp.Corpus,
                    NearAudioPath: imp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: 26.0,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
                negAdded++;
            }
        }
    }

    private static void AddS3NoisyReverb(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, List<string>> ownerTestUtts,
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> impostors,
        List<string> allRirs,
        List<string> envNoises,
        List<string> musicNoises,
        List<string> chineseBabble,
        Random rng)
    {
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> normalImps =
            impostors.Where(static i => !i.IsShort).ToList();

        (double Snr, string NoiseKind)[] grid =
        [
            (15.0, "env_noise"),
            (5.0, "env_noise"),
            (0.0, "env_noise"),
            (5.0, "music"),
            (5.0, "chinese_babble"),
            (0.0, "chinese_babble"),
        ];

        // 75 owners * 6 conditions = 450 pos + 450 neg = 900 trials.
        List<string> selectedOwners = generalOwnerIds.Take(75).ToList();
        for (int oi = 0; oi < selectedOwners.Count; oi++)
        {
            string ownerId = selectedOwners[oi];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            List<string> utts = ownerTestUtts[ownerId];
            for (int ci = 0; ci < grid.Length; ci++)
            {
                (double snr, string noiseKind) = grid[ci];
                string noisePath = noiseKind switch
                {
                    "music" when musicNoises.Count > 0 => Pick(musicNoises, rng),
                    "chinese_babble" when chineseBabble.Count > 0 => Pick(chineseBabble, rng),
                    _ => Pick(envNoises, rng),
                };
                // Pick a different RIR from enrollment to test room/position change & far-field reverb.
                string farRir = PickDifferent(allRirs, owner.BaseNearRirPath, rng);
                string sub = $"reverb_{noiseKind}_snr{(int)snr}db";

                string posAudio = utts[(4 + ci) % utts.Count];
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S3", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.NoisyReverb,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s3:pos:{ci}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.RawSpeakerId,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: posAudio,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: farRir,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: noisePath,
                    NoiseType: noiseKind,
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: snr,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));

                var imp = PickImpostor(normalImps, owner, wantSameGender: ci % 2 == 0, rng);
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S3", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.NoisyReverb,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s3:neg:{imp.SpeakerKey}:{ci}",
                    IsTargetOwner: false,
                    NegativeKind: imp.Gender == owner.Gender && owner.Gender is "M" or "F" ? "same_gender_impostor" : "random_impostor",
                    imp.SpeakerKey,
                    imp.Gender,
                    imp.Corpus,
                    NearAudioPath: imp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: farRir,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: noisePath,
                    NoiseType: noiseKind,
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: snr,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }
        }
    }

    private static void AddS4BargeInDoubleTalk(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        List<string> ramcOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, List<string>> ownerTestUtts,
        Dictionary<string, List<string>> ownerShortUtts,
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> impostors,
        List<string> allRirs,
        List<string> envNoises,
        List<string> farEndRel,
        Random rng)
    {
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> normalImps =
            impostors.Where(static i => !i.IsShort).ToList();

        (double Ser, bool Nonlinear, bool UseShort, string Sub)[] posSpecs =
        [
            (6.0, false, false, "dt_ser_p6db_normal"),
            (0.0, false, false, "dt_ser_0db_normal"),
            (0.0, true, false, "dt_ser_0db_nonlinear"),
            (-6.0, true, false, "dt_ser_m6db_hard"),
            (0.0, false, true, "dt_ser_0db_short"),
        ];

        // 80 owners * 5 pos = 400 pos; 70 owners * 5 neg = 350 neg -> 750 double-talk trials.
        for (int oi = 0; oi < generalOwnerIds.Count; oi++)
        {
            string ownerId = generalOwnerIds[oi];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            List<string> utts = ownerTestUtts[ownerId];
            List<string> shorts = ownerShortUtts[ownerId];

            for (int si = 0; si < posSpecs.Length; si++)
            {
                (double ser, bool nl, bool useShort, string sub) = posSpecs[si];
                string audio = useShort && shorts.Count > 0 ? shorts[si % shorts.Count] : utts[(10 + si) % utts.Count];
                string subActual = useShort && shorts.Count == 0 ? "dt_ser_0db_normal" : sub;
                string farEnd = Pick(farEndRel, rng);
                string echoRir = owner.BaseEchoRirPath ?? Pick(allRirs, rng);
                int delayMs = 20 + (oi * 7 + si * 11) % 55;
                int driftPpm = (si % 3 == 2) ? 50 : 0;

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S4", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.BargeInDoubleTalk,
                    subActual,
                    "BargeInCommand",
                    ownerId,
                    $"{ownerId}:s4:pos:{si}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.RawSpeakerId,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: audio,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: farEnd,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: echoRir,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: nl,
                    SignalToNoiseRatioDb: 20.0,
                    SignalToEchoRatioDb: ser,
                    EchoDelayMs: delayMs,
                    ClockDriftPpm: driftPpm,
                    NearEndOnsetMs: 2800,
                    WarmupDurationMs: 2500,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }

            if (oi >= 70)
                continue;

            double[] negSers = [6.0, 0.0, 0.0, -6.0, -3.0];
            for (int ni = 0; ni < negSers.Length; ni++)
            {
                var imp = PickImpostor(normalImps, owner, wantSameGender: ni % 2 == 0, rng);
                string farEnd = Pick(farEndRel, rng);
                string echoRir = owner.BaseEchoRirPath ?? Pick(allRirs, rng);
                int delayMs = 20 + (oi * 5 + ni * 13) % 55;
                double ser = negSers[ni];
                string sub = ser >= 3 ? "dt_impostor_ser_p6db" : (ser >= -1 ? "dt_impostor_ser_0db" : "dt_impostor_ser_m6db");

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S4", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.BargeInDoubleTalk,
                    sub,
                    "BargeInCommand",
                    ownerId,
                    $"{ownerId}:s4:neg:{imp.SpeakerKey}:{ni}",
                    IsTargetOwner: false,
                    NegativeKind: "doubletalk_impostor",
                    imp.SpeakerKey,
                    imp.Gender,
                    imp.Corpus,
                    NearAudioPath: imp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: farEnd,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: echoRir,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: ni % 2 == 1,
                    SignalToNoiseRatioDb: 20.0,
                    SignalToEchoRatioDb: ser,
                    EchoDelayMs: delayMs,
                    ClockDriftPpm: ni == 3 ? -50 : 0,
                    NearEndOnsetMs: 2800,
                    WarmupDurationMs: 2500,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }
        }
    }

    private static void AddS5BargeInPureEcho(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        List<string> allRirs,
        List<string> envNoises,
        List<string> farEndRel,
        List<(string PairId, string SubSet, string MicRel, string RenderRel, double Duration)> realEchoRel,
        Random rng)
    {
        // 200 synthetic high-stress pure echo trials (each ~12–16s total -> ~0.8h) + 150 real hardware AEC-Challenge pure echo trials (~0.5-1.2h).
        for (int i = 0; i < 200; i++)
        {
            string ownerId = generalOwnerIds[i % generalOwnerIds.Count];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            bool pathChange = i % 3 == 0;
            bool nonlinear = i % 2 == 0;
            double ser = (i % 3) switch { 0 => -6.0, 1 => 0.0, _ => -9.0 };
            string echoRir = Pick(allRirs, rng);
            string? secondRir = pathChange ? PickDifferent(allRirs, echoRir, rng) : null;
            string sub = pathChange ? "pure_echo_path_change" : (nonlinear ? "pure_echo_nonlinear" : "pure_echo_linear");

            trials.Add(new SpeakerTrialCase(
                NextTrialId("S5", ref trialSeq),
                "full",
                SpeakerScenarioCategory.BargeInPureEcho,
                sub,
                "BargeInCommand",
                ownerId,
                $"echo_synth:{i:D3}",
                IsTargetOwner: false,
                NegativeKind: "pure_echo_synth",
                "tts_farend",
                "U",
                "wenetspeech4tts",
                NearAudioPath: null,
                WarmupOwnerAudioPath: null,
                FarEndAudioPath: farEndRel[i % farEndRel.Count],
                RealEchoMicPath: null,
                RealEchoRenderPath: null,
                NearRirPath: null,
                EchoRirPath: echoRir,
                PathChangeEchoRirPath: secondRir,
                NoiseAudioPath: Pick(envNoises, rng),
                NoiseType: "ambient",
                IsRealRecorded: false,
                SpatializeNoise: true,
                FarEndNonlinear: nonlinear,
                SignalToNoiseRatioDb: 22.0,
                SignalToEchoRatioDb: ser,
                EchoDelayMs: 25 + (i * 9) % 55,
                ClockDriftPpm: i % 4 == 0 ? 50 : 0,
                NearEndOnsetMs: 0,
                WarmupDurationMs: 2000,
                StrongUpstreamEvidence: false,
                SourceDurationSeconds: 12.0));
        }

        for (int i = 0; i < realEchoRel.Count; i++)
        {
            var pair = realEchoRel[i];
            string ownerId = generalOwnerIds[i % generalOwnerIds.Count];
            trials.Add(new SpeakerTrialCase(
                NextTrialId("S5", ref trialSeq),
                "full",
                SpeakerScenarioCategory.BargeInPureEcho,
                "pure_echo_real_hardware",
                "BargeInCommand",
                ownerId,
                $"echo_real:{pair.PairId}",
                IsTargetOwner: false,
                NegativeKind: "pure_echo_real",
                "aec_challenge_farend",
                "U",
                pair.SubSet,
                NearAudioPath: null,
                WarmupOwnerAudioPath: null,
                FarEndAudioPath: null,
                RealEchoMicPath: pair.MicRel,
                RealEchoRenderPath: pair.RenderRel,
                NearRirPath: null,
                EchoRirPath: null,
                PathChangeEchoRirPath: null,
                NoiseAudioPath: null,
                NoiseType: "real",
                IsRealRecorded: true,
                SpatializeNoise: false,
                FarEndNonlinear: false,
                SignalToNoiseRatioDb: 99.0,
                SignalToEchoRatioDb: 0.0,
                EchoDelayMs: 0,
                ClockDriftPpm: 0,
                NearEndOnsetMs: 0,
                WarmupDurationMs: 1500,
                StrongUpstreamEvidence: false,
                SourceDurationSeconds: pair.Duration));
        }
    }

    private static void AddS6WakeupSameWord(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<(string Rel, int Kw)>> TestBuckets)> mobvoiOwners,
        List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)> mobvoiImpostors,
        Random rng)
    {
        string[] bucketNames = ["near_1m_quiet", "mid_3m_tv", "far_5m_music"];
        foreach (var (ownerId, spk, buckets) in mobvoiOwners)
        {
            int posForOwner = 0;
            foreach (string bName in bucketNames)
            {
                List<(string Rel, int Kw)> list = buckets[bName];
                for (int i = 0; i < Math.Min(2, list.Count); i++)
                {
                    bool strongKws = i % 2 == 1;
                    string sub = $"{bName}_{(strongKws ? "strong_kws" : "normal_kws")}";
                    trials.Add(MakeRealTrial(
                        NextTrialId("S6", ref trialSeq),
                        SpeakerScenarioCategory.WakeupSameWord,
                        sub,
                        "Wakeup",
                        ownerId,
                        $"{ownerId}:s6:pos:{bName}:{i}",
                        isTarget: true,
                        negativeKind: "none",
                        spk.RawSpeakerId,
                        spk.Gender,
                        "mobvoi_ptest",
                        list[i].Rel,
                        strongKws,
                        tag: $"kw{list[i].Kw}"));
                    posForOwner++;
                }
            }

            // Same-word, same-gender impostor attacks matching strong vs normal KWS!
            List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)> sameGenderImps =
                mobvoiImpostors.Where(x => x.Gender == spk.Gender).ToList();
            if (sameGenderImps.Count == 0)
                sameGenderImps = mobvoiImpostors;

            int negCount = Math.Max(6, posForOwner);
            for (int n = 0; n < negCount; n++)
            {
                bool strongKws = n % 2 == 1;
                bool useSameGender = n < negCount - 1;
                var poolList = useSameGender ? sameGenderImps : mobvoiImpostors;
                var imp = poolList[rng.Next(poolList.Count)];
                string sub = $"{(useSameGender ? "sameword_same_gender" : "sameword_random")}_{(strongKws ? "strong_kws" : "normal_kws")}";
                trials.Add(MakeRealTrial(
                    NextTrialId("S6", ref trialSeq),
                    SpeakerScenarioCategory.WakeupSameWord,
                    sub,
                    "Wakeup",
                    ownerId,
                    $"{ownerId}:s6:neg:{imp.SpkKey}:{n}",
                    isTarget: false,
                    negativeKind: useSameGender ? "wakeup_sameword_same_gender" : "wakeup_sameword_random",
                    imp.SpkKey,
                    imp.Gender,
                    "mobvoi_ptest",
                    imp.Rel,
                    strongKws,
                    tag: $"kw{imp.Kw}"));
            }
        }
    }

    private static void AddS7WarmSessionSecurity(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        List<string> ramcOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, ScannedSpeaker> ownerMeta,
        Dictionary<string, List<string>> ownerTestUtts,
        Dictionary<string, List<string>> ownerShortUtts,
        Dictionary<string, (List<string> Normals, List<string> Shorts, string Gender)> ramcPartners,
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> impostors,
        List<string> envNoises,
        Random rng)
    {
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> normalImps =
            impostors.Where(static i => !i.IsShort).ToList();
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> shortImps =
            impostors.Where(static i => i.IsShort).ToList();

        // 50 owners (30 RAMC + 20 others): 3 pos (short follow-up after owner turn) + 4 neg (impostor hijack after owner turn) = 350 trials.
        List<string> selected = ramcOwnerIds.Concat(generalOwnerIds.Where(id => !ramcOwnerIds.Contains(id))).Take(50).ToList();
        foreach (string ownerId in selected)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            List<string> utts = ownerTestUtts[ownerId];
            List<string> shorts = ownerShortUtts[ownerId];
            if (utts.Count < 4)
                continue;

            for (int p = 0; p < 3; p++)
            {
                string warmupTurn = utts[p % utts.Count];
                string followUp = shorts.Count > 0 ? shorts[(p + 2) % shorts.Count] : utts[(p + 3) % utts.Count];
                string sub = shorts.Count > 0 ? "warm_owner_short_followup" : "warm_owner_followup";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S7", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.WarmSessionSecurity,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s7:pos:{p}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.RawSpeakerId,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: followUp,
                    WarmupOwnerAudioPath: warmupTurn,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: 26.0,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }

            for (int n = 0; n < 4; n++)
            {
                string warmupTurn = utts[(n + 1) % utts.Count];
                bool wantShort = n < 2 && shortImps.Count > 0;
                string impPath;
                string impSpk;
                string impGender;
                string impCorpus;
                string negKind;

                ScannedSpeaker spk = ownerMeta[ownerId];
                if (n == 0 && spk.PartnerSpeakerKeys.Count > 0 && ramcPartners.TryGetValue(spk.PartnerSpeakerKeys[0], out var pData) && (pData.Shorts.Count > 0 || pData.Normals.Count > 0))
                {
                    impPath = pData.Shorts.Count > 0 ? pData.Shorts[0] : pData.Normals[0];
                    impSpk = spk.PartnerSpeakerKeys[0];
                    impGender = pData.Gender;
                    impCorpus = "magicdata_ramc";
                    negKind = "warm_hijack_partner";
                }
                else
                {
                    var imp = PickImpostor(wantShort ? shortImps : normalImps, owner, wantSameGender: n % 2 == 0, rng);
                    impPath = imp.RelPath;
                    impSpk = imp.SpeakerKey;
                    impGender = imp.Gender;
                    impCorpus = imp.Corpus;
                    negKind = wantShort ? "warm_hijack_short_impostor" : "warm_hijack_normal_impostor";
                }

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S7", ref trialSeq),
                    "full",
                    SpeakerScenarioCategory.WarmSessionSecurity,
                    negKind,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s7:neg:{impSpk}:{n}",
                    IsTargetOwner: false,
                    NegativeKind: negKind,
                    impSpk,
                    impGender,
                    impCorpus,
                    NearAudioPath: impPath,
                    WarmupOwnerAudioPath: warmupTurn,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: owner.BaseNearRirPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: owner.BaseAmbientNoisePath ?? Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: 26.0,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: 0));
            }
        }
    }

    private static void AddS8aThreeDSpeaker(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<string>> Buckets)> threeDOwners,
        List<(string SpkKey, string Rel)> threeDImpostors,
        Random rng)
    {
        if (threeDOwners.Count == 0 || threeDImpostors.Count == 0)
            return;

        string[] subOrder = ["cross_device", "cross_distance", "cross_dialect", "same_condition"];
        foreach (var (ownerId, spk, buckets) in threeDOwners)
        {
            int posCount = 0;
            foreach (string sub in subOrder)
            {
                List<string> list = buckets[sub];
                int cap = sub == "same_condition" ? 1 : 2;
                for (int i = 0; i < Math.Min(cap, list.Count); i++)
                {
                    trials.Add(MakeRealTrial(
                        NextTrialId("S8A", ref trialSeq),
                        SpeakerScenarioCategory.RealMultiDomain3DSpeaker,
                        $"3dspeaker_{sub}",
                        "SingleTalk",
                        ownerId,
                        $"{ownerId}:s8a:pos:{sub}:{i}",
                        isTarget: true,
                        negativeKind: "none",
                        spk.RawSpeakerId,
                        spk.Gender,
                        "3dspeaker_test",
                        list[i],
                        strongUpstream: false));
                    posCount++;
                }
            }

            for (int n = 0; n < Math.Max(4, posCount); n++)
            {
                var imp = threeDImpostors[rng.Next(threeDImpostors.Count)];
                trials.Add(MakeRealTrial(
                    NextTrialId("S8A", ref trialSeq),
                    SpeakerScenarioCategory.RealMultiDomain3DSpeaker,
                    "3dspeaker_impostor",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8a:neg:{imp.SpkKey}:{n}",
                    isTarget: false,
                    negativeKind: "3dspeaker_impostor",
                    imp.SpkKey,
                    "U",
                    "3dspeaker_test",
                    imp.Rel,
                    strongUpstream: false));
            }
        }
    }

    private static void AddS8bAliMeeting(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)> aliOwners,
        Random rng)
    {
        if (aliOwners.Count < 2)
            return;

        for (int oi = 0; oi < aliOwners.Count; oi++)
        {
            var (ownerId, spk, farClean, farOverlap) = aliOwners[oi];
            for (int i = 0; i < Math.Min(2, farClean.Count); i++)
            {
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_far_single",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:clean:{i}",
                    isTarget: true,
                    negativeKind: "none",
                    spk.RawSpeakerId,
                    "U",
                    "alimeeting_test",
                    farClean[i],
                    strongUpstream: false));
            }
            for (int i = 0; i < Math.Min(2, farOverlap.Count); i++)
            {
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_far_overlap",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:ov:{i}",
                    isTarget: true,
                    negativeKind: "none",
                    spk.RawSpeakerId,
                    "U",
                    "alimeeting_test",
                    farOverlap[i],
                    strongUpstream: false));
            }

            // Impostors: prefer same-meeting participants (same room & mic array!), fallback to other meetings.
            List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)> sameMeeting =
                aliOwners.Where(x => x.OwnerId != ownerId && x.Spk.Sessions.SequenceEqual(spk.Sessions) && x.FarClean.Count > 0).ToList();
            List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)> otherMeeting =
                aliOwners.Where(x => x.OwnerId != ownerId && x.FarClean.Count > 0).ToList();

            int negTarget = Math.Max(3, Math.Min(2, farClean.Count) + Math.Min(2, farOverlap.Count));
            for (int n = 0; n < negTarget; n++)
            {
                bool useSameMeeting = n < 2 && sameMeeting.Count > 0;
                var impEntry = useSameMeeting ? sameMeeting[n % sameMeeting.Count] : otherMeeting[rng.Next(otherMeeting.Count)];
                string impAudio = impEntry.FarClean[rng.Next(impEntry.FarClean.Count)];
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    useSameMeeting ? "alimeeting_same_room_impostor" : "alimeeting_other_room_impostor",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:neg:{impEntry.OwnerId}:{n}",
                    isTarget: false,
                    negativeKind: useSameMeeting ? "meeting_same_room_impostor" : "meeting_other_room_impostor",
                    impEntry.Spk.SpeakerKey,
                    "U",
                    "alimeeting_test",
                    impAudio,
                    strongUpstream: false));
            }
        }
    }

    private static SpeakerTrialCase MakeRealTrial(
        string id,
        SpeakerScenarioCategory scenario,
        string subScenario,
        string purpose,
        string ownerId,
        string clusterId,
        bool isTarget,
        string negativeKind,
        string trialSpk,
        string trialGender,
        string corpus,
        string nearAudioRel,
        bool strongUpstream,
        string? tag = null)
        => new(
            id,
            "full",
            scenario,
            subScenario,
            purpose,
            ownerId,
            clusterId,
            isTarget,
            negativeKind,
            trialSpk,
            trialGender,
            corpus,
            NearAudioPath: nearAudioRel,
            WarmupOwnerAudioPath: null,
            FarEndAudioPath: null,
            RealEchoMicPath: null,
            RealEchoRenderPath: null,
            NearRirPath: null,
            EchoRirPath: null,
            PathChangeEchoRirPath: null,
            NoiseAudioPath: null,
            NoiseType: "real",
            IsRealRecorded: true,
            SpatializeNoise: false,
            FarEndNonlinear: false,
            SignalToNoiseRatioDb: 99.0,
            SignalToEchoRatioDb: 99.0,
            EchoDelayMs: 0,
            ClockDriftPpm: 0,
            NearEndOnsetMs: 200,
            WarmupDurationMs: 0,
            StrongUpstreamEvidence: strongUpstream,
            SourceDurationSeconds: 0,
            Tag: tag);

    private static List<string> BuildChineseBabbleTracks(List<string> sourceWavs, string outDir, int count, Random rng)
    {
        var results = new List<string>();
        if (sourceWavs.Count < 3)
            return results;

        int length = SampleRate * 10; // 10s Chinese multi-talker babble tracks
        for (int b = 0; b < count; b++)
        {
            string rel = $"assets/noises/cn_babble_{b:D2}.wav";
            string dest = Path.Combine(outDir, rel);
            if (!File.Exists(dest))
            {
                var mix = new float[length];
                int talkers = 2 + (b % 2); // 2 or 3 simultaneous Chinese talkers
                for (int t = 0; t < talkers; t++)
                {
                    string src = sourceWavs[(b * 3 + t) % sourceWavs.Count];
                    try
                    {
                        WaveAudioData loaded = WaveAudioCodec.LoadMono(src, SampleRate);
                        if (loaded.Samples.Length == 0)
                            continue;
                        double rms = OracleSpeechActivity.ActiveSpeechLevel(loaded.Samples, SampleRate);
                        float scale = rms > 1e-6 ? (float)(0.05 / rms / Math.Sqrt(talkers)) : 0.25f;
                        int offset = rng.Next(length);
                        for (int i = 0; i < length; i++)
                            mix[i] += loaded.Samples[(i + offset) % loaded.Samples.Length] * scale;
                    }
                    catch
                    {
                        // Skip unreadable clip
                    }
                }
                for (int i = 0; i < length; i++)
                    mix[i] = Math.Clamp(mix[i], -0.95f, 0.95f);
                WaveAudioCodec.WritePcm16Mono(dest, mix, SampleRate);
            }
            results.Add(rel);
        }
        return results;
    }

    private static List<SpeakerTrialCase> TagSmokeSuite(List<SpeakerTrialCase> trials, int seed)
    {
        // Concentrate smoke trials on a stratified ~36-owner subset so enrollment overhead stays small (~45s total)
        // while preserving full multi-corpus diversity across every scenario and polarity.
        var smokeIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (IGrouping<SpeakerScenarioCategory, SpeakerTrialCase> group in trials.GroupBy(static t => t.Scenario))
        {
            List<string> ownersInScenario = DeterministicHash.StableShuffle(
                group.Select(static t => t.OwnerId).Distinct(StringComparer.Ordinal).OrderBy(static x => x, StringComparer.Ordinal),
                DeterministicHash.StableSeed(seed, $"smoke_owners_{group.Key}"));
            int ownerCap = group.Key == SpeakerScenarioCategory.BargeInPureEcho ? 6 : 6;
            HashSet<string> chosenOwners = ownersInScenario.Take(ownerCap).ToHashSet(StringComparer.Ordinal);

            List<SpeakerTrialCase> pos = DeterministicHash.StableShuffle(
                group.Where(t => t.IsTargetOwner && chosenOwners.Contains(t.OwnerId)),
                DeterministicHash.StableSeed(seed, $"smoke_pos_{group.Key}"));
            List<SpeakerTrialCase> neg = DeterministicHash.StableShuffle(
                group.Where(t => !t.IsTargetOwner && chosenOwners.Contains(t.OwnerId)),
                DeterministicHash.StableSeed(seed, $"smoke_neg_{group.Key}"));

            int targetPos = group.Key == SpeakerScenarioCategory.BargeInPureEcho ? 0 : 12;
            int targetNeg = group.Key == SpeakerScenarioCategory.BargeInPureEcho ? 20 : 12;
            foreach (SpeakerTrialCase t in pos.Take(targetPos))
                smokeIds.Add(t.TrialId);
            foreach (SpeakerTrialCase t in neg.Take(targetNeg))
                smokeIds.Add(t.TrialId);

            // Top up from remaining owners only if chosen owners had fewer than target trials.
            if (pos.Count < targetPos)
            {
                foreach (SpeakerTrialCase t in DeterministicHash.StableShuffle(group.Where(t => t.IsTargetOwner && !smokeIds.Contains(t.TrialId)), DeterministicHash.StableSeed(seed, $"smoke_pos_extra_{group.Key}")).Take(targetPos - pos.Count))
                    smokeIds.Add(t.TrialId);
            }
            if (neg.Count < targetNeg)
            {
                foreach (SpeakerTrialCase t in DeterministicHash.StableShuffle(group.Where(t => !t.IsTargetOwner && !smokeIds.Contains(t.TrialId)), DeterministicHash.StableSeed(seed, $"smoke_neg_extra_{group.Key}")).Take(targetNeg - neg.Count))
                    smokeIds.Add(t.TrialId);
            }
        }

        return trials.Select(t => smokeIds.Contains(t.TrialId) ? t with { SuiteTags = "full,smoke" } : t).ToList();
    }

    private static void VerifyZeroEnrollTestOverlap(IReadOnlyList<SpeakerOwnerEntry> owners, IReadOnlyList<SpeakerTrialCase> trials)
    {
        var enrollByOwner = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        foreach (SpeakerOwnerEntry owner in owners)
        {
            var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string p in owner.CleanEnrollPaths.Concat(owner.DoubleTalkEnrollPaths).Concat(owner.WakeupEnrollPaths))
                set.Add(p);
            enrollByOwner[owner.OwnerId] = set;
        }

        foreach (SpeakerTrialCase trial in trials)
        {
            if (!enrollByOwner.TryGetValue(trial.OwnerId, out HashSet<string>? set))
                throw new InvalidOperationException($"Trial '{trial.TrialId}' references unknown owner '{trial.OwnerId}'.");
            if (trial.NearAudioPath is not null && set.Contains(trial.NearAudioPath))
                throw new InvalidOperationException($"Leakage detected: trial '{trial.TrialId}' reuses owner enrollment file '{trial.NearAudioPath}'.");
            if (trial.WarmupOwnerAudioPath is not null && set.Contains(trial.WarmupOwnerAudioPath))
                throw new InvalidOperationException($"Leakage detected: trial '{trial.TrialId}' warmup reuses owner enrollment file '{trial.WarmupOwnerAudioPath}'.");
        }
    }

    private static Dictionary<string, string> ComputeReferencedAssetSha256(
        string outDir,
        IReadOnlyList<SpeakerOwnerEntry> owners,
        IReadOnlyList<SpeakerTrialCase> trials)
    {
        var relPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void AddIfNotNull(string? p)
        {
            if (!string.IsNullOrWhiteSpace(p))
                relPaths.Add(p);
        }

        foreach (SpeakerOwnerEntry o in owners)
        {
            AddIfNotNull(o.BaseNearRirPath);
            AddIfNotNull(o.BaseEchoRirPath);
            AddIfNotNull(o.BaseAmbientNoisePath);
            AddIfNotNull(o.CalibrationTtsPath);
            foreach (string p in o.CleanEnrollPaths) AddIfNotNull(p);
            foreach (string p in o.DoubleTalkEnrollPaths) AddIfNotNull(p);
            foreach (string p in o.WakeupEnrollPaths) AddIfNotNull(p);
        }
        foreach (SpeakerTrialCase t in trials)
        {
            AddIfNotNull(t.NearAudioPath);
            AddIfNotNull(t.WarmupOwnerAudioPath);
            AddIfNotNull(t.FarEndAudioPath);
            AddIfNotNull(t.RealEchoMicPath);
            AddIfNotNull(t.RealEchoRenderPath);
            AddIfNotNull(t.NearRirPath);
            AddIfNotNull(t.EchoRirPath);
            AddIfNotNull(t.PathChangeEchoRirPath);
            AddIfNotNull(t.NoiseAudioPath);
        }

        var digests = new ConcurrentDictionary<string, string>(StringComparer.Ordinal);
        Parallel.ForEach(relPaths, rel =>
        {
            string full = Path.Combine(outDir, rel);
            if (!File.Exists(full))
                throw new FileNotFoundException($"Referenced prepared benchmark asset is missing: '{full}'.");
            digests[rel] = DeterministicHash.ComputeFileSha256(full);
        });
        return digests.OrderBy(static kv => kv.Key, StringComparer.Ordinal).ToDictionary(static kv => kv.Key, static kv => kv.Value, StringComparer.Ordinal);
    }

    private static SpeakerExclusionManifest BuildExclusionManifest(
        string datasetName,
        DateTimeOffset now,
        ScannedDatasetPool pool,
        SpeakerBenchmarkOptions options)
    {
        Dictionary<string, IReadOnlyList<string>> spksByCorpus = pool.Speakers.Values
            .GroupBy(static s => s.Corpus, StringComparer.Ordinal)
            .OrderBy(static g => g.Key, StringComparer.Ordinal)
            .ToDictionary(
                static g => g.Key,
                static g => (IReadOnlyList<string>)g.Select(static s => s.RawSpeakerId).OrderBy(static x => x, StringComparer.Ordinal).ToList(),
                StringComparer.Ordinal);

        string Rel(string full, string baseRoot) => Path.GetRelativePath(baseRoot, full).Replace('\\', '/');
        string spkRoot = Path.GetFullPath(options.SpeakerDatasetsRoot);
        string kwsRoot = Path.GetFullPath(options.KwsDatasetsRoot);

        List<string> noises = pool.DnsTestNoises.Select(p => Rel(p, kwsRoot))
            .Concat(pool.MusanTestNoises.Select(p => Rel(p, kwsRoot)))
            .Concat(pool.MusanTestMusic.Select(p => Rel(p, kwsRoot)))
            .OrderBy(static x => x, StringComparer.Ordinal)
            .ToList();
        List<string> rirs = pool.ButTestRirs.Select(p => Rel(p, spkRoot))
            .Concat(pool.DnsTestRirs.Select(p => Rel(p, kwsRoot)))
            .OrderBy(static x => x, StringComparer.Ordinal)
            .ToList();
        List<string> farEnds = pool.WenetTestFarEnd.Select(p => Rel(p, spkRoot)).OrderBy(static x => x, StringComparer.Ordinal).ToList();
        List<string> aecFiles = pool.AecRealEchoPairs.SelectMany(p => new[] { Rel(p.MicPath, spkRoot), Rel(p.RenderPath, spkRoot) }).OrderBy(static x => x, StringComparer.Ordinal).ToList();

        return new SpeakerExclusionManifest(
            SchemaVersion: "1.0",
            DatasetName: datasetName,
            CreatedAtUtc: now,
            ExcludedSpeakersByCorpus: spksByCorpus,
            ExcludedRamcSessions: pool.ExcludedRamcSessions,
            ExcludedButRooms: pool.ButTestRooms,
            ExcludedAliMeetingSessions: pool.ExcludedAliMeetingSessions,
            ExcludedNoiseRelativePaths: noises,
            ExcludedRirRelativePaths: rirs,
            ExcludedFarEndRelativePaths: farEnds,
            ExcludedAecChallengeRelativePaths: aecFiles);
    }

    private static SpeakerDatasetSummary BuildSummary(
        string datasetName,
        DateTimeOffset now,
        IReadOnlyList<SpeakerOwnerEntry> owners,
        IReadOnlyList<SpeakerTrialCase> trials,
        string outDir)
    {
        double pureEchoSeconds = 0;
        foreach (SpeakerTrialCase t in trials.Where(static t => t.Scenario == SpeakerScenarioCategory.BargeInPureEcho))
        {
            if (t.SourceDurationSeconds > 0)
            {
                pureEchoSeconds += Math.Max(0, t.SourceDurationSeconds - t.WarmupDurationMs / 1000.0);
            }
            else if (t.RealEchoMicPath is not null && WaveAudioCodec.TryGetWaveInfo(Path.Combine(outDir, t.RealEchoMicPath), out _, out _, out double dur))
            {
                pureEchoSeconds += Math.Max(0, dur - t.WarmupDurationMs / 1000.0);
            }
        }

        var externalIncluded = new List<string>();
        if (owners.Any(static o => o.Corpus == "3dspeaker_test")) externalIncluded.Add("3dspeaker_test");
        if (owners.Any(static o => o.Corpus == "alimeeting_test")) externalIncluded.Add("alimeeting_test");
        if (owners.Any(static o => o.Corpus == "custom_real")) externalIncluded.Add("custom_real");

        return new SpeakerDatasetSummary(
            DatasetName: datasetName,
            CreatedAtUtc: now,
            TotalOwners: owners.Count,
            TotalFullTrials: trials.Count,
            TotalSmokeTrials: trials.Count(static t => t.SuiteTags.Contains("smoke", StringComparison.Ordinal)),
            PureEchoTotalHours: Math.Round(pureEchoSeconds / 3600.0, 3),
            OwnersByCorpus: owners.GroupBy(static o => o.Corpus).OrderBy(static g => g.Key, StringComparer.Ordinal).ToDictionary(static g => g.Key, static g => g.Count()),
            TrialsByScenario: trials.GroupBy(static t => t.Scenario.ToString()).OrderBy(static g => g.Key, StringComparer.Ordinal).ToDictionary(static g => g.Key, static g => g.Count()),
            TrialsBySubScenario: trials.GroupBy(static t => t.SubScenario).OrderBy(static g => g.Key, StringComparer.Ordinal).ToDictionary(static g => g.Key, static g => g.Count()),
            PositiveByScenario: trials.Where(static t => t.IsTargetOwner).GroupBy(static t => t.Scenario.ToString()).OrderBy(static g => g.Key, StringComparer.Ordinal).ToDictionary(static g => g.Key, static g => g.Count()),
            NegativeByScenario: trials.Where(static t => !t.IsTargetOwner).GroupBy(static t => t.Scenario.ToString()).OrderBy(static g => g.Key, StringComparer.Ordinal).ToDictionary(static g => g.Key, static g => g.Count()),
            IncludedExternalCorpora: externalIncluded,
            ZeroOverlapVerified: true);
    }

    private static List<ScannedSpeaker> SelectSpeakers(ScannedDatasetPool pool, string corpus, int minUtts, int seed)
        => DeterministicHash.StableShuffle(
            pool.Speakers.Values.Where(s => s.Corpus == corpus && s.NormalUtterances.Count >= minUtts).OrderBy(static s => s.SpeakerKey, StringComparer.Ordinal),
            DeterministicHash.StableSeed(seed, corpus));

    private static List<ScannedUtterance> OrderForEnrollAndTest(ScannedSpeaker spk)
    {
        if (spk.Corpus != "cnceleb1")
            return spk.NormalUtterances.ToList();

        // For CN-Celeb1, prefer interview/speech/recitation for enrollment so test utterances genuinely stress cross-genre!
        static int EnrollPriority(string? genre) => genre switch
        {
            "interview" => 0,
            "speech" => 1,
            "recitation" => 2,
            "vlog" => 3,
            "live_broadcast" => 4,
            _ => 5,
        };
        return spk.NormalUtterances.OrderBy(u => EnrollPriority(u.Genre)).ThenBy(static u => u.UtteranceId, StringComparer.Ordinal).ToList();
    }

    private static (string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId) PickImpostor(
        List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> pool,
        SpeakerOwnerEntry owner,
        bool wantSameGender,
        Random rng)
    {
        string ownerKey = $"{owner.Corpus}:{owner.RawSpeakerId}";
        if (wantSameGender && owner.Gender is "M" or "F")
        {
            List<(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId)> sameGender =
                pool.Where(x => x.SpeakerKey != ownerKey && x.Gender == owner.Gender).ToList();
            if (sameGender.Count > 0)
                return sameGender[rng.Next(sameGender.Count)];
        }

        for (int tries = 0; tries < 20; tries++)
        {
            var candidate = pool[rng.Next(pool.Count)];
            if (candidate.SpeakerKey != ownerKey)
                return candidate;
        }
        return pool[0];
    }

    private static T Pick<T>(IReadOnlyList<T> list, Random rng) => list[rng.Next(list.Count)];

    private static string PickDifferent(IReadOnlyList<string> list, string? exclude, Random rng)
    {
        if (list.Count <= 1 || exclude is null)
            return list[rng.Next(list.Count)];
        for (int tries = 0; tries < 10; tries++)
        {
            string chosen = list[rng.Next(list.Count)];
            if (!string.Equals(chosen, exclude, StringComparison.OrdinalIgnoreCase))
                return chosen;
        }
        return list[0];
    }

    private static string ExtractRoomTag(string rirRelPath) => Path.GetFileNameWithoutExtension(rirRelPath);

    private static string SanitizeId(string key) => key.Replace(':', '_').Replace('/', '_').Replace('\\', '_');

    private sealed class AssetMaterializer
    {
        private readonly string _outDir;
        private readonly string _mode;
        private readonly string _ffmpegPath;
        private readonly Dictionary<string, MaterializeWorkItem> _items = new(StringComparer.OrdinalIgnoreCase);
        private int _completed;

        public AssetMaterializer(string outDir, string mode, string ffmpegPath)
        {
            _outDir = outDir;
            _mode = mode;
            _ffmpegPath = ffmpegPath;
        }

        public int PendingCount => _items.Count;
        public int CompletedCount => Volatile.Read(ref _completed);

        public string AddDirectWave(string sourcePath, string relativeDest)
        {
            string normalized = relativeDest.Replace('\\', '/');
            _items.TryAdd(normalized, new MaterializeWorkItem(sourcePath, Path.Combine(_outDir, normalized), 0, -1, -1));
            return normalized;
        }

        public string AddUtterance(ScannedUtterance utt, string relativeDest)
        {
            string normalized = relativeDest.Replace('\\', '/');
            _items.TryAdd(normalized, new MaterializeWorkItem(utt.SourcePath, Path.Combine(_outDir, normalized), utt.StartSeconds, utt.EndSeconds, utt.ChannelIndex));
            return normalized;
        }

        public void ExecuteAll()
        {
            var parallelOptions = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(2, Math.Min(12, Environment.ProcessorCount / 2)),
            };
            Parallel.ForEach(_items.Values, parallelOptions, item =>
            {
                if (!File.Exists(item.DestinationPath))
                {
                    if (item.EndSeconds > item.StartSeconds)
                    {
                        WaveAudioData sliced = WaveAudioCodec.LoadMonoSlice(item.SourcePath, item.StartSeconds, item.EndSeconds, SampleRate, Math.Max(0, item.ChannelIndex));
                        WaveAudioCodec.WritePcm16Mono(item.DestinationPath, sliced.Samples, SampleRate);
                    }
                    else
                    {
                        WaveAudioCodec.MaterializeWaveOrTranscode(item.SourcePath, item.DestinationPath, _mode, _ffmpegPath, SampleRate);
                    }
                }
                Interlocked.Increment(ref _completed);
            });
        }

        private readonly record struct MaterializeWorkItem(string SourcePath, string DestinationPath, double StartSeconds, double EndSeconds, int ChannelIndex);
    }
}
