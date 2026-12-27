using System.Collections.Concurrent;
using System.Globalization;
using System.Text.Json;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal static class PreparedSpeakerDatasetBuilder
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    private const double MaxTestCommandSeconds = 4.8;
    private const double PureEchoSynthDurationSeconds = 20.0;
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
            $"musanMusic={pool.MusanTestMusic.Count}, wenetFarEnd={pool.WenetTestFarEnd.Count}, aecRealEcho={pool.AecRealEchoPairs.Count}, " +
            $"aliMultiOverlap={pool.AliMeetingMultiOverlap.Count}.");

        // Enforce canonical speaker key invariant across every scanned corpus before building anything.
        foreach (ScannedSpeaker spk in pool.Speakers.Values)
        {
            string expectedKey = $"{spk.Corpus}:{spk.RawSpeakerId}";
            if (!string.Equals(spk.SpeakerKey, expectedKey, StringComparison.Ordinal))
                throw new InvalidOperationException($"Non-canonical SpeakerKey '{spk.SpeakerKey}'; expected '{expectedKey}'.");
        }

        var rng = new Random(options.PrepareSeed);
        var materializer = new AssetMaterializer(outDir, options.MaterializationMode, options.FfmpegPath);
        string spkRoot = Path.GetFullPath(options.SpeakerDatasetsRoot);
        string kwsRoot = Path.GetFullPath(options.KwsDatasetsRoot);

        // 1. Materialize shared acoustic assets with exact physical RoomId and measured DRR metadata.
        var rirCatalog = new List<RirDescriptor>();
        for (int i = 0; i < pool.ButTestRirs.Count; i++)
        {
            string src = pool.ButTestRirs[i];
            string rel = materializer.AddDirectWave(src, $"assets/rirs/but_{i:D3}.wav");
            string roomId = DatasetCorpusScanner.ExtractPhysicalRoomId(src, spkRoot, kwsRoot);
            if (TryComputeDrr(src, out double drr))
                rirCatalog.Add(new RirDescriptor(rel, roomId, drr));
        }
        for (int i = 0; i < Math.Min(60, pool.DnsTestRirs.Count); i++)
        {
            string src = pool.DnsTestRirs[i];
            string rel = materializer.AddDirectWave(src, $"assets/rirs/dns_{i:D3}.wav");
            string roomId = DatasetCorpusScanner.ExtractPhysicalRoomId(src, spkRoot, kwsRoot);
            if (TryComputeDrr(src, out double drr))
                rirCatalog.Add(new RirDescriptor(rel, roomId, drr));
        }
        if (rirCatalog.Count == 0)
            throw new InvalidOperationException("No valid test RIR files found in BUT_ReverbDB or DNS SLR26.");

        List<RirDescriptor> nearFieldRirs = rirCatalog.Where(static r => r.DrrDb >= 3.0).ToList();
        List<RirDescriptor> echoRirs = rirCatalog.Where(static r => r.DrrDb is >= -3.5 and <= 8.0).ToList();
        List<RirDescriptor> farFieldRirs = rirCatalog.Where(static r => r.DrrDb is >= -6.5 and <= 2.5).ToList();
        if (nearFieldRirs.Count == 0) nearFieldRirs = rirCatalog;
        if (echoRirs.Count == 0) echoRirs = rirCatalog;
        if (farFieldRirs.Count == 0) farFieldRirs = rirCatalog;

        Console.WriteLine(
            $"[Prepare] Stratified RIRs by DRR: nearField(>=+3dB)={nearFieldRirs.Count} ({nearFieldRirs.Select(static r => r.RoomId).Distinct().Count()} rooms), " +
            $"echo(-3.5..+8dB)={echoRirs.Count}, farField(-6.5..+2.5dB)={farFieldRirs.Count} ({farFieldRirs.Select(static r => r.RoomId).Distinct().Count()} rooms).");

        List<string> dnsNoiseRel = pool.DnsTestNoises.Take(70).Select((p, i) => materializer.AddDirectWave(p, $"assets/noises/dns_{i:D3}.wav")).ToList();
        List<string> musanNoiseRel = pool.MusanTestNoises.Take(35).Select((p, i) => materializer.AddDirectWave(p, $"assets/noises/musan_n_{i:D3}.wav")).ToList();
        List<string> envNoises = [.. dnsNoiseRel, .. musanNoiseRel];
        List<string> musicNoises = pool.MusanTestMusic.Take(35).Select((p, i) => materializer.AddDirectWave(p, $"assets/noises/musan_m_{i:D3}.wav")).ToList();
        List<string> farEndRel = pool.WenetTestFarEnd.Take(180).Select((p, i) => materializer.AddDirectWave(p, $"assets/farend_tts/wenet_{i:D3}.wav")).ToList();
        List<string> chineseBabbleRel = BuildChineseBabbleTracks(pool.WenetTestFarEnd.Skip(180).ToList(), outDir, count: 32, rng);

        var realEchoRel = new List<(string PairId, string SubSet, string MicRel, string RenderRel, double Duration)>();
        for (int i = 0; i < Math.Min(300, pool.AecRealEchoPairs.Count); i++)
        {
            ScannedRealEchoPair pair = pool.AecRealEchoPairs[i];
            string micRel = materializer.AddDirectWave(pair.MicPath, $"assets/real_echo/aec_{i:D3}_mic.wav");
            string renRel = materializer.AddDirectWave(pair.RenderPath, $"assets/real_echo/aec_{i:D3}_lpb.wav");
            realEchoRel.Add((pair.PairId, pair.CorpusSubSet, micRel, renRel, pair.DurationSeconds));
        }

        // 2. Select balanced speakers per corpus and assign session/component-disjoint dev (~30%) vs test (~70%) splits.
        List<ScannedSpeaker> cnSpks = SelectSpeakers(pool, "cnceleb1", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> ramcSpks = SelectSpeakers(pool, "magicdata_ramc", minUtts: 14, options.PrepareSeed);
        List<ScannedSpeaker> aishell1Spks = SelectSpeakers(pool, "aishell1", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> aishell3Spks = SelectSpeakers(pool, "aishell3", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> thchsSpks = SelectSpeakers(pool, "thchs30", minUtts: 15, options.PrepareSeed);
        List<ScannedSpeaker> mobvoiSpks = SelectSpeakers(pool, "mobvoi_ptest", minUtts: 20, options.PrepareSeed);
        List<ScannedSpeaker> threeDSpks = SelectSpeakers(pool, "3dspeaker_test", minUtts: 12, options.PrepareSeed);
        List<ScannedSpeaker> aliSpks = SelectSpeakers(pool, "alimeeting_test", minUtts: 7, options.PrepareSeed);

        Dictionary<string, string> splitBySpeakerKey = AssignDisjointDevTestSplits(pool.Speakers, options.PrepareSeed);

        var owners = new List<SpeakerOwnerEntry>();
        var ownerById = new Dictionary<string, SpeakerOwnerEntry>(StringComparer.Ordinal);
        var ownerMeta = new Dictionary<string, ScannedSpeaker>(StringComparer.Ordinal);
        var ownerEnrollGenres = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        var ownerTestAssets = new Dictionary<string, List<MaterializedUtteranceInfo>>(StringComparer.Ordinal);
        var ownerShortAssets = new Dictionary<string, List<MaterializedUtteranceInfo>>(StringComparer.Ordinal);
        var ownerBaseNearRir = new Dictionary<string, RirDescriptor>(StringComparer.Ordinal);
        var ownerBaseEchoRir = new Dictionary<string, RirDescriptor>(StringComparer.Ordinal);

        var generalOwnerIds = new List<string>();
        var cnOwnerIds = new List<string>();
        var ramcOwnerIds = new List<string>();
        var cleanReadOwnerIds = new List<string>();

        List<ScannedSpeaker> cnOwners = cnSpks
            .Where(static s => HasStrictCnCelebCrossGenreCapacity(s))
            .Take(30)
            .ToList();
        List<ScannedSpeaker> ramcOwners = ramcSpks
            .Where(static s => s.ShortUtterances.Count >= 6 && s.PartnerSpeakerKeys.Count >= 1)
            .Take(30)
            .ToList();
        List<ScannedSpeaker> a1Owners = aishell1Spks.Take(10).ToList();
        List<ScannedSpeaker> a3Owners = aishell3Spks.Take(10).ToList();

        void RegisterGeneralOwner(ScannedSpeaker spk, List<string> groupList)
        {
            string ownerId = SanitizeId(spk.SpeakerKey);
            string split = splitBySpeakerKey.GetValueOrDefault(spk.SpeakerKey, "test");
            ownerMeta[ownerId] = spk;

            (List<ScannedUtterance> cleanEnroll, List<ScannedUtterance> dtEnroll, List<ScannedUtterance> testPool, HashSet<string> enrollGenres) =
                PartitionOwnerUtterances(spk);
            ownerEnrollGenres[ownerId] = enrollGenres;

            List<ScannedUtterance> shortPool = spk.ShortUtterances.Take(16).ToList();

            var cleanPaths = cleanEnroll.Select((u, idx) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/enroll_clean_{idx:D2}.wav")).ToList();
            var dtPaths = dtEnroll.Select((u, idx) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/enroll_dt_{idx:D2}.wav")).ToList();
            var testInfos = testPool.Select((u, idx) => new MaterializedUtteranceInfo(
                materializer.AddUtterance(u, $"assets/owners/{ownerId}/test_{idx:D2}.wav", maxDurationSeconds: MaxTestCommandSeconds),
                u)).ToList();
            var shortInfos = shortPool.Select((u, idx) => new MaterializedUtteranceInfo(
                materializer.AddUtterance(u, $"assets/owners/{ownerId}/short_{idx:D2}.wav"),
                u)).ToList();

            RirDescriptor baseNear = Pick(nearFieldRirs, rng);
            RirDescriptor baseEcho = Pick(echoRirs, rng);
            string baseAmbient = Pick(envNoises, rng);
            string calTts = Pick(farEndRel, rng);

            var entry = new SpeakerOwnerEntry(
                ownerId,
                spk.Corpus,
                spk.RawSpeakerId,
                spk.Gender,
                "general",
                IsRealRecordedNoExtraRir: false,
                BaseRoomId: baseNear.RoomId,
                BaseNearRirPath: baseNear.RelPath,
                BaseEchoRirPath: baseEcho.RelPath,
                BaseAmbientNoisePath: baseAmbient,
                CalibrationTtsPath: calTts,
                CleanEnrollPaths: cleanPaths,
                DoubleTalkEnrollPaths: dtPaths,
                WakeupEnrollPaths: [],
                SessionId: spk.Sessions.FirstOrDefault(),
                CanonicalSpeakerKey: spk.SpeakerKey,
                Split: split);

            owners.Add(entry);
            ownerById[ownerId] = entry;
            ownerBaseNearRir[ownerId] = baseNear;
            ownerBaseEchoRir[ownerId] = baseEcho;
            ownerTestAssets[ownerId] = testInfos;
            ownerShortAssets[ownerId] = shortInfos;
            generalOwnerIds.Add(ownerId);
            groupList.Add(ownerId);
        }

        foreach (ScannedSpeaker s in cnOwners) RegisterGeneralOwner(s, cnOwnerIds);
        foreach (ScannedSpeaker s in ramcOwners) RegisterGeneralOwner(s, ramcOwnerIds);
        foreach (ScannedSpeaker s in a1Owners) RegisterGeneralOwner(s, cleanReadOwnerIds);
        foreach (ScannedSpeaker s in a3Owners) RegisterGeneralOwner(s, cleanReadOwnerIds);

        // Strictly exclude every owner's canonical SpeakerKey from the general impostor pool.
        var ownerCanonicalKeys = owners.Select(static o => o.CanonicalSpeakerKey).ToHashSet(StringComparer.Ordinal);
        var generalImpostorAssets = new List<ImpostorAsset>();
        IEnumerable<ScannedSpeaker> generalImpostorSpks = cnSpks.Where(s => !ownerCanonicalKeys.Contains(s.SpeakerKey)).Take(45)
            .Concat(ramcSpks.Where(s => !ownerCanonicalKeys.Contains(s.SpeakerKey)).Take(40))
            .Concat(aishell1Spks.Where(s => !ownerCanonicalKeys.Contains(s.SpeakerKey)).Take(10))
            .Concat(aishell3Spks.Where(s => !ownerCanonicalKeys.Contains(s.SpeakerKey)).Take(25))
            .Concat(thchsSpks.Where(s => !ownerCanonicalKeys.Contains(s.SpeakerKey)).Take(10));

        // Partner utterances for RAMC owners (only ever used as impostor for a DIFFERENT speaker!).
        var ramcPartnerMap = new Dictionary<string, (List<MaterializedUtteranceInfo> Normals, List<MaterializedUtteranceInfo> Shorts, string Gender)>(StringComparer.Ordinal);
        foreach (ScannedSpeaker spk in ramcSpks.Take(75))
        {
            string sid = SanitizeId(spk.SpeakerKey);
            var nInfos = spk.NormalUtterances.Skip(7).Take(6)
                .Select((u, i) => new MaterializedUtteranceInfo(materializer.AddUtterance(u, $"assets/partners/{sid}/norm_{i:D2}.wav", maxDurationSeconds: MaxTestCommandSeconds), u))
                .ToList();
            var sInfos = spk.ShortUtterances.Take(10)
                .Select((u, i) => new MaterializedUtteranceInfo(materializer.AddUtterance(u, $"assets/partners/{sid}/short_{i:D2}.wav"), u))
                .ToList();
            ramcPartnerMap[spk.SpeakerKey] = (nInfos, sInfos, spk.Gender);
        }

        foreach (ScannedSpeaker spk in generalImpostorSpks)
        {
            string sid = SanitizeId(spk.SpeakerKey);
            foreach ((ScannedUtterance u, int idx) in spk.NormalUtterances.Take(5).Select((u, i) => (u, i)))
            {
                string rel = materializer.AddUtterance(u, $"assets/impostors/{sid}/imp_{idx:D2}.wav", maxDurationSeconds: MaxTestCommandSeconds);
                generalImpostorAssets.Add(new ImpostorAsset(spk.SpeakerKey, spk.Corpus, spk.Gender, rel, IsShort: false, spk.Sessions.FirstOrDefault(), u.DurationSeconds));
            }
            foreach ((ScannedUtterance u, int idx) in spk.ShortUtterances.Take(5).Select((u, i) => (u, i)))
            {
                string rel = materializer.AddUtterance(u, $"assets/impostors/{sid}/imp_short_{idx:D2}.wav");
                generalImpostorAssets.Add(new ImpostorAsset(spk.SpeakerKey, spk.Corpus, spk.Gender, rel, IsShort: true, spk.Sessions.FirstOrDefault(), u.DurationSeconds));
            }
        }

        // --- S6 Wakeup Same-Word Owners (Mobvoi p_test: 60 gender-balanced owners, balanced kw0 & kw1!) ---
        var mobvoiOwners = new List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<(string Rel, int Kw)>> TestBuckets)>();
        List<ScannedSpeaker> mobMale = mobvoiSpks.Where(static s => s.Gender == "M").Take(30).ToList();
        List<ScannedSpeaker> mobFemale = mobvoiSpks.Where(static s => s.Gender == "F").Take(30).ToList();
        foreach (ScannedSpeaker spk in mobMale.Concat(mobFemale))
        {
            List<ScannedUtterance> clean1m = spk.NormalUtterances.Where(static u => u.Distance == "1m" && u.NoiseVolume == "00db").ToList();
            if (clean1m.Count < 6)
                clean1m = spk.NormalUtterances.Where(static u => u.Distance == "1m").ToList();
            if (clean1m.Count < 6)
                continue;

            string ownerId = SanitizeId(spk.SpeakerKey);
            string split = splitBySpeakerKey.GetValueOrDefault(spk.SpeakerKey, "test");
            ownerMeta[ownerId] = spk;

            List<ScannedUtterance> kw0Enroll = clean1m.Where(static u => u.KeywordId == 0).Take(3).ToList();
            List<ScannedUtterance> kw1Enroll = clean1m.Where(static u => u.KeywordId == 1).Take(3).ToList();
            // Interleave kw0 & kw1 so BOTH cleanEnroll and wakeupEnroll cover BOTH keywords evenly!
            var enrollAll = new List<ScannedUtterance>();
            for (int k = 0; k < 3; k++)
            {
                if (k < kw0Enroll.Count) enrollAll.Add(kw0Enroll[k]);
                if (k < kw1Enroll.Count) enrollAll.Add(kw1Enroll[k]);
            }
            if (enrollAll.Count < 5)
            {
                foreach (ScannedUtterance u in clean1m)
                {
                    if (enrollAll.Count >= 6) break;
                    if (!enrollAll.Any(e => e.UtteranceId == u.UtteranceId))
                        enrollAll.Add(u);
                }
            }

            var enrollIds = enrollAll.Select(static u => u.UtteranceId).ToHashSet(StringComparer.Ordinal);
            List<string> cleanEnrollPaths = enrollAll.Take(5).Select((u, i) => materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/enroll_c_{i:D2}.wav")).ToList();
            // Take 4 interleaved (2 kw0 + 2 kw1) into WakeupEnrollPaths so neither keyword is missing from the wakeup bank!
            List<string> wakeEnrollPaths = enrollAll.Take(4).Select((u, i) => materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/enroll_w_{i:D2}.wav")).ToList();

            var buckets = new Dictionary<string, List<(string Rel, int Kw)>>(StringComparer.Ordinal)
            {
                ["near_1m_quiet"] = [],
                ["mid_3m_tv"] = [],
                ["far_5m_music"] = [],
            };
            int testCounter = 0;
            // For each bucket, balance kw0 and kw1 (up to 2 of each).
            foreach ((string bKey, int targetKw) in new[] { ("near_1m_quiet", 0), ("near_1m_quiet", 1), ("mid_3m_tv", 0), ("mid_3m_tv", 1), ("far_5m_music", 0), ("far_5m_music", 1) })
            {
                int added = 0;
                foreach (ScannedUtterance u in spk.NormalUtterances)
                {
                    if (added >= 2 || enrollIds.Contains(u.UtteranceId) || (u.KeywordId ?? 0) != targetKw)
                        continue;
                    bool matches = bKey switch
                    {
                        "near_1m_quiet" => u.Distance == "1m" && u.NoiseVolume == "00db",
                        "mid_3m_tv" => u.Distance == "3m" && string.Equals(u.NoiseType, "TV", StringComparison.OrdinalIgnoreCase),
                        "far_5m_music" => u.Distance == "5m" && string.Equals(u.NoiseType, "music", StringComparison.OrdinalIgnoreCase),
                        _ => false,
                    };
                    if (!matches)
                        continue;
                    buckets[bKey].Add((materializer.AddUtterance(u, $"assets/wakeups/{ownerId}/t_{testCounter++:D2}.wav"), targetKw));
                    added++;
                }
            }
            if (buckets.Values.Sum(static l => l.Count) < 4)
                continue;

            var entry = new SpeakerOwnerEntry(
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
                WakeupEnrollPaths: wakeEnrollPaths,
                CanonicalSpeakerKey: spk.SpeakerKey,
                Split: split);
            owners.Add(entry);
            ownerById[ownerId] = entry;
            mobvoiOwners.Add((ownerId, spk, buckets));
        }

        // Mobvoi impostors: include ALL 3 distance/noise buckets (1m quiet, 3m TV, 5m music) AND BOTH kw0 & kw1!
        var mobvoiOwnerKeys = mobvoiOwners.Select(static x => x.Spk.SpeakerKey).ToHashSet(StringComparer.Ordinal);
        var mobvoiImpostors = new List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)>();
        foreach (ScannedSpeaker spk in mobvoiSpks.Where(s => !mobvoiOwnerKeys.Contains(s.SpeakerKey)).Take(90))
        {
            string sid = SanitizeId(spk.SpeakerKey);
            int idx = 0;
            foreach ((string bKey, int targetKw) in new[] { ("near_1m_quiet", 0), ("near_1m_quiet", 1), ("mid_3m_tv", 0), ("mid_3m_tv", 1), ("far_5m_music", 0), ("far_5m_music", 1) })
            {
                ScannedUtterance? pick = spk.NormalUtterances.FirstOrDefault(u =>
                    (u.KeywordId ?? 0) == targetKw && bKey switch
                    {
                        "near_1m_quiet" => u.Distance == "1m" && u.NoiseVolume == "00db",
                        "mid_3m_tv" => u.Distance == "3m" && string.Equals(u.NoiseType, "TV", StringComparison.OrdinalIgnoreCase),
                        "far_5m_music" => u.Distance == "5m" && string.Equals(u.NoiseType, "music", StringComparison.OrdinalIgnoreCase),
                        _ => false,
                    });
                if (pick is null)
                    continue;
                string rel = materializer.AddUtterance(pick, $"assets/wakeups/imp_{sid}_{idx++:D2}.wav");
                mobvoiImpostors.Add((spk.SpeakerKey, spk.Gender, targetKw, bKey, rel));
            }
        }

        // --- S8a 3D-Speaker Single-Factor vs Multi-Factor Shifts (40 balanced owners: 20 cross-device + 20 cross-dialect) ---
        var threeDOwners = new List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<string>> Buckets)>();
        var threeDImpostors = new List<(string SpkKey, string Distance, string Rel)>();
        List<ScannedSpeaker> threeDCandidates = SelectBalancedThreeDSpeakers(threeDSpks, targetCount: 40);
        foreach (ScannedSpeaker spk in threeDCandidates)
        {
            var groupedByCond = spk.NormalUtterances
                .GroupBy(static u => (Dev: u.Device ?? "Device00", Dist: u.Distance ?? "Distance00", Dial: u.Dialect ?? "Dialect00"))
                .OrderByDescending(static g => g.Key.Dist == "Distance00" && g.Key.Dial == "Dialect00" ? 1000 + g.Count() : g.Count())
                .ToList();
            if (groupedByCond.Count == 0 || groupedByCond[0].Count() < 5)
                continue;

            var enrollGroup = groupedByCond[0];
            List<ScannedUtterance> enrollUtts = enrollGroup.Take(5).ToList();
            var enrollIds = enrollUtts.Select(static u => u.UtteranceId).ToHashSet(StringComparer.Ordinal);
            string ownerId = SanitizeId(spk.SpeakerKey);
            string split = splitBySpeakerKey.GetValueOrDefault(spk.SpeakerKey, "test");
            ownerMeta[ownerId] = spk;

            List<string> enrollPaths = enrollUtts.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/enroll_{i:D2}.wav")).ToList();
            var buckets = new Dictionary<string, List<string>>(StringComparer.Ordinal)
            {
                ["cross_device_only"] = [],
                ["cross_distance_only"] = [],
                ["cross_dialect_only"] = [],
                ["multi_factor_shift"] = [],
                ["same_condition"] = [],
            };
            int tc = 0;
            foreach (ScannedUtterance u in spk.NormalUtterances)
            {
                if (enrollIds.Contains(u.UtteranceId))
                    continue;
                bool diffDev = (u.Device ?? "Device00") != enrollGroup.Key.Dev;
                bool diffDist = (u.Distance ?? "Distance00") != enrollGroup.Key.Dist;
                bool diffDial = (u.Dialect ?? "Dialect00") != enrollGroup.Key.Dial;
                int changes = (diffDev ? 1 : 0) + (diffDist ? 1 : 0) + (diffDial ? 1 : 0);
                string bucket = changes switch
                {
                    0 => "same_condition",
                    1 when diffDev => "cross_device_only",
                    1 when diffDist => "cross_distance_only",
                    1 when diffDial => "cross_dialect_only",
                    _ => "multi_factor_shift",
                };
                int cap = bucket == "same_condition" ? 2 : 4;
                if (buckets[bucket].Count < cap)
                    buckets[bucket].Add(materializer.AddUtterance(u, $"assets/owners/{ownerId}/t_{tc++:D2}.wav", maxDurationSeconds: MaxTestCommandSeconds));
            }
            if (buckets.Values.Sum(static l => l.Count) < 3)
                continue;

            var entry = new SpeakerOwnerEntry(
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
                PrimaryEnrollDialect: enrollGroup.Key.Dial,
                CanonicalSpeakerKey: spk.SpeakerKey,
                Split: split);
            owners.Add(entry);
            ownerById[ownerId] = entry;
            threeDOwners.Add((ownerId, spk, buckets));
        }

        var threeDOwnerKeys = threeDOwners.Select(static x => x.Spk.SpeakerKey).ToHashSet(StringComparer.Ordinal);
        foreach (ScannedSpeaker spk in threeDSpks.Where(s => !threeDOwnerKeys.Contains(s.SpeakerKey)).Take(75))
        {
            string sid = SanitizeId(spk.SpeakerKey);
            int idx = 0;
            foreach (ScannedUtterance u in spk.NormalUtterances.Take(4))
            {
                string dist = u.Distance ?? "Distance00";
                threeDImpostors.Add((spk.SpeakerKey, dist, materializer.AddUtterance(u, $"assets/impostors/{sid}/t_{idx++:D2}.wav", maxDurationSeconds: MaxTestCommandSeconds)));
            }
        }

        // --- S8b AliMeeting Real Far-Field Meeting + Real Two-Impostor Overlap (up to 32 owners) ---
        var aliOwners = new List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)>();
        foreach (ScannedSpeaker spk in aliSpks.Take(32))
        {
            List<ScannedUtterance> nearEnroll = spk.NormalUtterances.Where(static u => u.Genre == "meeting_near").Take(5).ToList();
            List<ScannedUtterance> farClean = spk.NormalUtterances.Where(static u => u.Genre == "meeting_far_clean").Take(5).ToList();
            List<ScannedUtterance> farOverlap = spk.NormalUtterances.Where(static u => u.Genre == "meeting_far_overlap").Take(4).ToList();
            if (nearEnroll.Count < 5 || (farClean.Count + farOverlap.Count) < 2)
                continue;

            string ownerId = SanitizeId(spk.SpeakerKey);
            string split = splitBySpeakerKey.GetValueOrDefault(spk.SpeakerKey, "test");
            ownerMeta[ownerId] = spk;
            List<string> enrollPaths = nearEnroll.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/near_enroll_{i:D2}.wav")).ToList();
            List<string> cleanPaths = farClean.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/far_clean_{i:D2}.wav")).ToList();
            List<string> ovPaths = farOverlap.Select((u, i) => materializer.AddUtterance(u, $"assets/owners/{ownerId}/far_ov_{i:D2}.wav")).ToList();

            var entry = new SpeakerOwnerEntry(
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
                SessionId: spk.Sessions.FirstOrDefault(),
                CanonicalSpeakerKey: spk.SpeakerKey,
                Split: split);
            owners.Add(entry);
            ownerById[ownerId] = entry;
            aliOwners.Add((ownerId, spk, cleanPaths, ovPaths));
        }

        // Materialize multi-talker real meeting overlap clips for two-impostor negative tests.
        var aliMultiOverlapAssets = new List<(string Rel, string SessionId, HashSet<string> Participants)>();
        for (int i = 0; i < Math.Min(160, pool.AliMeetingMultiOverlap.Count); i++)
        {
            ScannedMeetingOverlapSegment seg = pool.AliMeetingMultiOverlap[i];
            var utt = new ScannedUtterance(seg.SegmentId, seg.FarWavPath, seg.StartSeconds, seg.EndSeconds, seg.EndSeconds - seg.StartSeconds, ChannelIndex: 0);
            string rel = materializer.AddUtterance(utt, $"assets/impostors/ali_multi_ov_{i:D3}.wav");
            aliMultiOverlapAssets.Add((rel, seg.SessionId, seg.ParticipatingSpeakerKeys.ToHashSet(StringComparer.Ordinal)));
        }

        // --- S9 CustomReal optional home recordings ---
        var customOwners = new List<(string OwnerId, List<string> Pos, List<string> Neg)>();
        foreach (ScannedSpeaker spk in pool.Speakers.Values.Where(static s => s.Corpus == "custom_real").OrderBy(static s => s.SpeakerKey, StringComparer.Ordinal))
        {
            List<ScannedUtterance> en = spk.NormalUtterances.Where(static u => u.Genre == "enroll").ToList();
            List<ScannedUtterance> pos = spk.NormalUtterances.Where(static u => u.Genre == "positive").ToList();
            List<ScannedUtterance> neg = spk.NormalUtterances.Where(static u => u.Genre == "negative").ToList();
            if (en.Count < 2 || (pos.Count + neg.Count) == 0)
                continue;
            string ownerId = SanitizeId(spk.SpeakerKey);
            List<string> enPaths = en.Select((u, i) => materializer.AddUtterance(u, $"assets/custom/{ownerId}/enroll_{i:D2}.wav")).ToList();
            List<string> posPaths = pos.Select((u, i) => materializer.AddUtterance(u, $"assets/custom/{ownerId}/pos_{i:D2}.wav")).ToList();
            List<string> negPaths = neg.Select((u, i) => materializer.AddUtterance(u, $"assets/custom/{ownerId}/neg_{i:D2}.wav")).ToList();
            var entry = new SpeakerOwnerEntry(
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
                WakeupEnrollPaths: [],
                CanonicalSpeakerKey: spk.SpeakerKey,
                Split: "test");
            owners.Add(entry);
            ownerById[ownerId] = entry;
            customOwners.Add((ownerId, posPaths, negPaths));
        }

        // 3. Execute parallel asset materialization FIRST so we can measure exact durations & decoded PCM SHA-256!
        Console.WriteLine($"[Prepare] Materializing {materializer.PendingCount} audio assets ({options.MaterializationMode})...");
        materializer.ExecuteAll();
        Console.WriteLine($"[Prepare] Materialized {materializer.CompletedCount} assets. Computing decoded PCM hashes for deduplication...");

        // Compute decoded PCM16 SHA-256 and exact duration for every materialized asset so duplicate recordings (e.g. 3D-Speaker) are blocked!
        Dictionary<string, string> allPcmHashes = materializer.ComputeAllPcmSha256();
        Dictionary<string, double> allDurations = materializer.ComputeAllDurations();

        int duplicatePcmBlocked = FilterOwnerEnrollmentPcmDuplicates(owners, ownerTestAssets, ownerShortAssets, mobvoiOwners, threeDOwners, aliOwners, allPcmHashes);
        Console.WriteLine($"[Prepare] Blocked {duplicatePcmBlocked} test utterances whose decoded PCM matched owner enrollment audio.");

        // 4. Construct all v2 trials with verified labels, cross-room RIRs, controlled S3 pairs, and balanced S6/S8!
        var trials = new List<SpeakerTrialCase>(6200);
        int trialSeq = 0;

        AddS1SingleTalkCore(trials, ref trialSeq, generalOwnerIds, cnOwnerIds, ownerById, ownerBaseNearRir, ownerEnrollGenres, ownerTestAssets, generalImpostorAssets, envNoises, allDurations, rng);
        AddS2SingleTalkShort(trials, ref trialSeq, ramcOwnerIds, ownerById, ownerBaseNearRir, ownerMeta, ownerShortAssets, ramcPartnerMap, generalImpostorAssets, envNoises, allDurations, rng);
        AddS3PairedNoisyReverb(trials, ref trialSeq, generalOwnerIds, ownerById, ownerBaseNearRir, ownerTestAssets, generalImpostorAssets, farFieldRirs, envNoises, musicNoises, chineseBabbleRel, allDurations, rng);
        AddS4BargeInDoubleTalk(trials, ref trialSeq, generalOwnerIds, ownerById, ownerBaseNearRir, ownerBaseEchoRir, ownerTestAssets, ownerShortAssets, generalImpostorAssets, echoRirs, envNoises, farEndRel, allDurations, rng);
        AddS5BargeInPureEcho(trials, ref trialSeq, generalOwnerIds, ownerById, echoRirs, envNoises, farEndRel, realEchoRel, rng);
        AddS6WakeupSameWord(trials, ref trialSeq, mobvoiOwners, ownerById, mobvoiImpostors, allDurations, rng);
        AddS7WarmSessionSecurity(trials, ref trialSeq, generalOwnerIds, ramcOwnerIds, ownerById, ownerBaseNearRir, ownerMeta, ownerTestAssets, ownerShortAssets, ramcPartnerMap, generalImpostorAssets, envNoises, allDurations, rng);
        AddS8aThreeDSpeaker(trials, ref trialSeq, threeDOwners, ownerById, threeDImpostors, allDurations, rng);
        AddS8bAliMeeting(trials, ref trialSeq, aliOwners, ownerById, aliMultiOverlapAssets, allDurations, rng);

        foreach ((string ownerId, List<string> pos, List<string> neg) in customOwners)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            foreach (string p in pos)
                trials.Add(MakeRealTrial(NextTrialId("S9", ref trialSeq), owner.Split, SpeakerScenarioCategory.CustomRealHome, "custom_home_positive", "SingleTalk", ownerId, $"{ownerId}:pos:{Path.GetFileNameWithoutExtension(p)}", true, "none", owner.CanonicalSpeakerKey, "U", "custom_real", p, false, allDurations.GetValueOrDefault(p)));
            foreach (string n in neg)
                trials.Add(MakeRealTrial(NextTrialId("S9", ref trialSeq), owner.Split, SpeakerScenarioCategory.CustomRealHome, "custom_home_negative", "SingleTalk", ownerId, $"{ownerId}:neg:{Path.GetFileNameWithoutExtension(n)}", false, "custom_impostor", "custom_real:impostor", "U", "custom_real", n, false, allDurations.GetValueOrDefault(n)));
        }

        // Tag stratified smoke suite drawn cleanly from dev split (fallback to full if a scenario has few dev items).
        List<SpeakerTrialCase> taggedTrials = TagSmokeSuite(trials, options.PrepareSeed);

        // 5. Hard-assert every integrity invariant (identity, source provenance, PCM hash, duration/SER/room/genre/split!).
        Console.WriteLine("[Prepare] Running strict v2 integrity assertions (identity, PCM hash, labels, rooms, dev/test isolation)...");
        VerifyDatasetIntegrity(owners, taggedTrials, ownerEnrollGenres, allPcmHashes, allDurations, materializer.SourceProvenance);

        Dictionary<string, string> referencedFileSha = ComputeReferencedFileSha256(outDir, owners, taggedTrials, out HashSet<string> referencedRelPaths);
        Dictionary<string, string> referencedPcmSha = referencedRelPaths
            .Where(allPcmHashes.ContainsKey)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToDictionary(static k => k, k => allPcmHashes[k], StringComparer.Ordinal);
        Dictionary<string, string> referencedProvenance = referencedRelPaths
            .Where(materializer.SourceProvenance.ContainsKey)
            .OrderBy(static k => k, StringComparer.Ordinal)
            .ToDictionary(static k => k, k => materializer.SourceProvenance[k], StringComparer.Ordinal);

        // 6. Write manifest.json, source_map.json, eval_exclusion_manifest.json, dataset_summary.json.
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string datasetName = "VoiceBox-Speaker-Evaluation-v2";
        var manifest = new SpeakerDatasetManifest(
            SchemaVersion: "2.0",
            DatasetName: datasetName,
            CreatedAtUtc: now,
            Seed: options.PrepareSeed,
            GeneratorGitCommit: gitCommit,
            SampleRate: SampleRate,
            MaterializationMode: options.MaterializationMode,
            Owners: owners,
            Trials: taggedTrials,
            AssetSha256: referencedFileSha,
            AssetPcmSha256: referencedPcmSha,
            SourceProvenance: referencedProvenance);

        File.WriteAllText(Path.Combine(outDir, "manifest.json"), JsonSerializer.Serialize(manifest, JsonOptions));
        File.WriteAllText(Path.Combine(outDir, "source_map.json"), JsonSerializer.Serialize(referencedProvenance, JsonOptions));

        SpeakerExclusionManifest exclusion = BuildExclusionManifest(datasetName, now, pool, options);
        File.WriteAllText(Path.Combine(outDir, "eval_exclusion_manifest.json"), JsonSerializer.Serialize(exclusion, JsonOptions));

        SpeakerDatasetSummary summary = BuildSummary(datasetName, now, owners, taggedTrials, outDir, duplicatePcmBlocked);
        File.WriteAllText(Path.Combine(outDir, "dataset_summary.json"), JsonSerializer.Serialize(summary, JsonOptions));

        Console.WriteLine(
            $"[Prepare] Completed '{datasetName}': owners={summary.TotalOwners} (dev={summary.DevOwners}, test={summary.TestOwners}), " +
            $"fullTrials={summary.TotalFullTrials} (dev={summary.TotalDevTrials}, test={summary.TotalTestTrials}, smoke={summary.TotalSmokeTrials}), " +
            $"pureEchoHours={summary.PureEchoTotalHours:F2}h, blockedPcmDupes={duplicatePcmBlocked}.");
        return summary;
    }

    private static string NextTrialId(string prefix, ref int trialSeq) => $"{prefix}-{++trialSeq:D5}";

    private static Dictionary<string, string> AssignDisjointDevTestSplits(IReadOnlyDictionary<string, ScannedSpeaker> speakers, int seed)
    {
        // Group speakers by connected component (partners/sessions) so room-mates never straddle dev & test!
        var visited = new HashSet<string>(StringComparer.Ordinal);
        var splits = new Dictionary<string, string>(StringComparer.Ordinal);

        foreach (string key in speakers.Keys.OrderBy(static k => k, StringComparer.Ordinal))
        {
            if (!visited.Add(key))
                continue;
            var comp = new List<string>();
            var stack = new Stack<string>();
            stack.Push(key);
            while (stack.Count > 0)
            {
                string cur = stack.Pop();
                comp.Add(cur);
                if (!speakers.TryGetValue(cur, out ScannedSpeaker? spk))
                    continue;
                foreach (string partner in spk.PartnerSpeakerKeys)
                {
                    if (speakers.ContainsKey(partner) && visited.Add(partner))
                        stack.Push(partner);
                }
            }
            comp.Sort(StringComparer.Ordinal);
            string split = DeterministicHash.StableUnitFloat($"v2_split:{seed}:{comp[0]}") < 0.30 ? "dev" : "test";
            foreach (string member in comp)
                splits[member] = split;
        }
        return splits;
    }

    private static bool HasStrictCnCelebCrossGenreCapacity(ScannedSpeaker spk)
    {
        var byGenre = spk.NormalUtterances
            .GroupBy(static u => u.Genre ?? "unknown", StringComparer.OrdinalIgnoreCase)
            .OrderByDescending(static g => g.Count())
            .ToList();
        if (byGenre.Count < 2)
            return false;
        int primaryCount = byGenre[0].Count();
        int otherGenreCount = byGenre.Skip(1).Sum(static g => g.Count());
        return primaryCount >= 7 && otherGenreCount >= 4;
    }

    private static (List<ScannedUtterance> CleanEnroll, List<ScannedUtterance> DtEnroll, List<ScannedUtterance> TestPool, HashSet<string> EnrollGenres) PartitionOwnerUtterances(ScannedSpeaker spk)
    {
        if (spk.Corpus != "cnceleb1")
        {
            List<ScannedUtterance> all = spk.NormalUtterances.ToList();
            List<ScannedUtterance> clean = all.Take(5).ToList();
            List<ScannedUtterance> dt = all.Skip(5).Take(2).ToList();
            List<ScannedUtterance> test = all.Skip(7).Take(20).ToList();
            HashSet<string> genres = clean.Concat(dt).Select(static u => u.Genre ?? "unknown").ToHashSet(StringComparer.OrdinalIgnoreCase);
            return (clean, dt, test, genres);
        }

        // For CN-Celeb1: take ALL 7 enrollment clips (5 clean + 2 DT) strictly from ONE primary genre,
        // then put genuinely OTHER genres first in TestPool so cnceleb_cross_genre is 100% authentic!
        var byGenre = spk.NormalUtterances
            .GroupBy(static u => u.Genre ?? "unknown", StringComparer.OrdinalIgnoreCase)
            .OrderByDescending(static g => g.Count())
            .ThenBy(static g => g.Key, StringComparer.OrdinalIgnoreCase)
            .ToList();
        string primaryGenre = byGenre[0].Key;
        List<ScannedUtterance> primaryUtts = byGenre[0].OrderBy(static u => u.UtteranceId, StringComparer.Ordinal).ToList();
        List<ScannedUtterance> cleanEnroll = primaryUtts.Take(5).ToList();
        List<ScannedUtterance> dtEnroll = primaryUtts.Skip(5).Take(2).ToList();
        var enrollIds = cleanEnroll.Concat(dtEnroll).Select(static u => u.UtteranceId).ToHashSet(StringComparer.Ordinal);
        var enrollGenres = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { primaryGenre };

        List<ScannedUtterance> crossGenre = spk.NormalUtterances
            .Where(u => !enrollIds.Contains(u.UtteranceId) && !enrollGenres.Contains(u.Genre ?? "unknown"))
            .OrderBy(static u => u.UtteranceId, StringComparer.Ordinal)
            .ToList();
        List<ScannedUtterance> sameGenreRest = primaryUtts.Skip(7).ToList();
        List<ScannedUtterance> testPool = crossGenre.Concat(sameGenreRest).Take(20).ToList();
        return (cleanEnroll, dtEnroll, testPool, enrollGenres);
    }

    private static int FilterOwnerEnrollmentPcmDuplicates(
        List<SpeakerOwnerEntry> owners,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerTestAssets,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerShortAssets,
        List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<(string Rel, int Kw)>> TestBuckets)> mobvoiOwners,
        List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<string>> Buckets)> threeDOwners,
        List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)> aliOwners,
        Dictionary<string, string> allPcmHashes)
    {
        int blocked = 0;
        var enrollPcmByOwner = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        foreach (SpeakerOwnerEntry o in owners)
        {
            var set = new HashSet<string>(StringComparer.Ordinal);
            foreach (string p in o.CleanEnrollPaths.Concat(o.DoubleTalkEnrollPaths).Concat(o.WakeupEnrollPaths))
            {
                if (allPcmHashes.TryGetValue(p, out string? h))
                    set.Add(h);
            }
            enrollPcmByOwner[o.OwnerId] = set;
        }

        foreach ((string ownerId, List<MaterializedUtteranceInfo> list) in ownerTestAssets)
        {
            HashSet<string> en = enrollPcmByOwner[ownerId];
            blocked += list.RemoveAll(item => allPcmHashes.TryGetValue(item.RelPath, out string? h) && en.Contains(h));
        }
        foreach ((string ownerId, List<MaterializedUtteranceInfo> list) in ownerShortAssets)
        {
            HashSet<string> en = enrollPcmByOwner[ownerId];
            blocked += list.RemoveAll(item => allPcmHashes.TryGetValue(item.RelPath, out string? h) && en.Contains(h));
        }
        foreach (var (ownerId, _, buckets) in mobvoiOwners)
        {
            HashSet<string> en = enrollPcmByOwner[ownerId];
            foreach (List<(string Rel, int Kw)> list in buckets.Values)
                blocked += list.RemoveAll(item => allPcmHashes.TryGetValue(item.Rel, out string? h) && en.Contains(h));
        }
        foreach (var (ownerId, _, buckets) in threeDOwners)
        {
            HashSet<string> en = enrollPcmByOwner[ownerId];
            foreach (List<string> list in buckets.Values)
                blocked += list.RemoveAll(rel => allPcmHashes.TryGetValue(rel, out string? h) && en.Contains(h));
        }
        foreach (var (ownerId, _, farClean, farOverlap) in aliOwners)
        {
            HashSet<string> en = enrollPcmByOwner[ownerId];
            blocked += farClean.RemoveAll(rel => allPcmHashes.TryGetValue(rel, out string? h) && en.Contains(h));
            blocked += farOverlap.RemoveAll(rel => allPcmHashes.TryGetValue(rel, out string? h) && en.Contains(h));
        }
        return blocked;
    }

    private static void AddS1SingleTalkCore(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        List<string> cnOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, RirDescriptor> ownerBaseNearRir,
        Dictionary<string, HashSet<string>> ownerEnrollGenres,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerTestAssets,
        List<ImpostorAsset> impostors,
        List<string> envNoises,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        List<ImpostorAsset> normalImps = impostors.Where(static i => !i.IsShort).ToList();

        foreach (string ownerId in generalOwnerIds)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            RirDescriptor baseRir = ownerBaseNearRir[ownerId];
            List<MaterializedUtteranceInfo> utts = ownerTestAssets[ownerId];
            bool isCn = cnOwnerIds.Contains(ownerId);
            HashSet<string> enrollGenres = ownerEnrollGenres[ownerId];

            for (int i = 0; i < Math.Min(4, utts.Count); i++)
            {
                MaterializedUtteranceInfo info = utts[i];
                string genre = info.Source.Genre ?? "unknown";
                string sub = isCn ? (enrollGenres.Contains(genre) ? "cnceleb_same_genre" : "cnceleb_cross_genre") : "clean_normal";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S1", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.SingleTalkCore,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s1:pos:{i}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: info.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: baseRir.RelPath,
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
                    SourceDurationSeconds: allDurations.GetValueOrDefault(info.RelPath),
                    Tag: genre,
                    Split: owner.Split,
                    NearRirRoomId: baseRir.RoomId,
                    NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
            }

            // 6 negatives per owner: 2 same-corpus same-gender, 2 same-corpus random, 2 cross-corpus!
            for (int i = 0; i < 6; i++)
            {
                bool preferSameCorpus = i < 4;
                bool wantSameGender = i is 0 or 1 or 4 && owner.Gender is "M" or "F";
                ImpostorAsset imp = PickImpostor(normalImps, owner, wantSameGender, preferSameCorpus, rng);
                bool sameCorpus = string.Equals(imp.Corpus, owner.Corpus, StringComparison.OrdinalIgnoreCase);
                bool sameGender = owner.Gender is "M" or "F" && imp.Gender == owner.Gender;
                string sub = sameCorpus
                    ? (sameGender ? "impostor_same_corpus_same_gender" : "impostor_same_corpus")
                    : (sameGender ? "impostor_cross_corpus_same_gender" : "impostor_cross_corpus");
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S1", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.SingleTalkCore,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s1:neg:{imp.SpeakerKey}:{i}",
                    IsTargetOwner: false,
                    NegativeKind: sameGender ? "same_gender_impostor" : "random_impostor",
                    imp.SpeakerKey,
                    imp.Gender,
                    imp.Corpus,
                    NearAudioPath: imp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: baseRir.RelPath,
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
                    SourceDurationSeconds: allDurations.GetValueOrDefault(imp.RelPath),
                    Split: owner.Split,
                    NearRirRoomId: baseRir.RoomId,
                    NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
            }
        }
    }

    private static void AddS2SingleTalkShort(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> ramcOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, RirDescriptor> ownerBaseNearRir,
        Dictionary<string, ScannedSpeaker> ownerMeta,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerShortAssets,
        Dictionary<string, (List<MaterializedUtteranceInfo> Normals, List<MaterializedUtteranceInfo> Shorts, string Gender)> ramcPartners,
        List<ImpostorAsset> impostors,
        List<string> envNoises,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        List<ImpostorAsset> shortImps = impostors.Where(static i => i.IsShort).ToList();
        if (shortImps.Count == 0)
            shortImps = impostors;

        foreach (string ownerId in ramcOwnerIds)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            RirDescriptor baseRir = ownerBaseNearRir[ownerId];
            List<MaterializedUtteranceInfo> validShorts = ownerShortAssets[ownerId]
                .Where(u => allDurations.TryGetValue(u.RelPath, out double d) && d is >= 0.25 and <= 0.80)
                .ToList();

            // Pick balanced ultra-short [250,450ms) and short [450,800ms] by MEASURED duration (never by array index!).
            List<MaterializedUtteranceInfo> ultra = validShorts.Where(u => allDurations[u.RelPath] < 0.45).Take(5).ToList();
            List<MaterializedUtteranceInfo> midShort = validShorts.Where(u => allDurations[u.RelPath] >= 0.45).Take(5).ToList();
            foreach (MaterializedUtteranceInfo info in ultra.Concat(midShort))
            {
                double dur = allDurations[info.RelPath];
                string sub = dur < 0.45 ? "short_ultra_250_450ms" : "short_450_800ms";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S2", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.SingleTalkShort,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s2:pos:{Path.GetFileNameWithoutExtension(info.RelPath)}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: info.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: baseRir.RelPath,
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
                    SourceDurationSeconds: dur,
                    Split: owner.Split,
                    NearRirRoomId: baseRir.RoomId,
                    NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
            }

            ScannedSpeaker spk = ownerMeta[ownerId];
            int negAdded = 0;
            foreach (string partnerKey in spk.PartnerSpeakerKeys)
            {
                if (string.Equals(partnerKey, owner.CanonicalSpeakerKey, StringComparison.Ordinal) || !ramcPartners.TryGetValue(partnerKey, out var pData))
                    continue;
                List<MaterializedUtteranceInfo> partnerPool = pData.Shorts.Count > 0 ? pData.Shorts : pData.Normals;
                for (int k = 0; k < Math.Min(6, partnerPool.Count) && negAdded < 6; k++)
                {
                    bool sameGender = owner.Gender == pData.Gender && owner.Gender is "M" or "F";
                    string rel = partnerPool[k].RelPath;
                    trials.Add(new SpeakerTrialCase(
                        NextTrialId("S2", ref trialSeq),
                        $"full,{owner.Split}",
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
                        NearAudioPath: rel,
                        WarmupOwnerAudioPath: null,
                        FarEndAudioPath: null,
                        RealEchoMicPath: null,
                        RealEchoRenderPath: null,
                        NearRirPath: baseRir.RelPath,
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
                        SourceDurationSeconds: allDurations.GetValueOrDefault(rel),
                        Split: owner.Split,
                        NearRirRoomId: baseRir.RoomId,
                        NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
                    negAdded++;
                }
            }

            while (negAdded < 12)
            {
                ImpostorAsset imp = PickImpostor(shortImps, owner, wantSameGender: negAdded % 2 == 0, preferSameCorpus: true, rng);
                bool sameGender = imp.Gender == owner.Gender && owner.Gender is "M" or "F";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S2", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.SingleTalkShort,
                    "short_impostor_other",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s2:neg:{imp.SpeakerKey}:{negAdded}",
                    IsTargetOwner: false,
                    NegativeKind: sameGender ? "same_gender_impostor" : "random_impostor",
                    imp.SpeakerKey,
                    imp.Gender,
                    imp.Corpus,
                    NearAudioPath: imp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: baseRir.RelPath,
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
                    SourceDurationSeconds: allDurations.GetValueOrDefault(imp.RelPath),
                    Split: owner.Split,
                    NearRirRoomId: baseRir.RoomId,
                    NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
                negAdded++;
            }
        }
    }

    private static void AddS3PairedNoisyReverb(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, RirDescriptor> ownerBaseNearRir,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerTestAssets,
        List<ImpostorAsset> impostors,
        List<RirDescriptor> farFieldRirs,
        List<string> envNoises,
        List<string> musicNoises,
        List<string> chineseBabble,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        // Controlled factorial pairing: for each owner, hold the EXACT SAME dry utterance, cross-room RIR, and noise clips fixed across all 9 conditions!
        List<ImpostorAsset> normalImps = impostors.Where(static i => !i.IsShort).ToList();
        (string Sub, bool UseFarRir, string? NoiseKind, double SnrDb)[] factorialGrid =
        [
            ("paired_clean_ref", false, "ambient", 28.0),
            ("paired_reverb_only", true, null, 99.0),
            ("paired_noise_only_snr5db", false, "env_noise", 5.0),
            ("paired_reverb_env_snr15db", true, "env_noise", 15.0),
            ("paired_reverb_env_snr5db", true, "env_noise", 5.0),
            ("paired_reverb_env_snr0db", true, "env_noise", 0.0),
            ("paired_reverb_music_snr5db", true, "music", 5.0),
            ("paired_reverb_babble_snr5db", true, "chinese_babble", 5.0),
            ("paired_reverb_babble_snr0db", true, "chinese_babble", 0.0),
        ];

        List<string> selectedOwners = generalOwnerIds.Take(60).ToList();
        for (int oi = 0; oi < selectedOwners.Count; oi++)
        {
            string ownerId = selectedOwners[oi];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            RirDescriptor baseNear = ownerBaseNearRir[ownerId];
            List<MaterializedUtteranceInfo> utts = ownerTestAssets[ownerId];
            if (utts.Count == 0)
                continue;

            // Strictly guarantee cross-room RIR has a DIFFERENT physical RoomId from enrollment!
            RirDescriptor crossRoomFarRir = PickDifferentRoom(farFieldRirs, baseNear.RoomId, rng);
            string fixedEnvNoise = Pick(envNoises, rng);
            string fixedMusic = musicNoises.Count > 0 ? Pick(musicNoises, rng) : fixedEnvNoise;
            string fixedBabble = chineseBabble.Count > 0 ? Pick(chineseBabble, rng) : fixedEnvNoise;

            string fixedPosAudio = utts[Math.Min(4, utts.Count - 1)].RelPath;
            ImpostorAsset fixedImp = PickImpostor(normalImps, owner, wantSameGender: oi % 2 == 0, preferSameCorpus: true, rng);
            string posGroupId = $"s3_pair_pos_{ownerId}";
            string negGroupId = $"s3_pair_neg_{ownerId}";

            foreach ((string sub, bool useFarRir, string? noiseKind, double snrDb) in factorialGrid)
            {
                RirDescriptor chosenRir = useFarRir ? crossRoomFarRir : baseNear;
                string? noisePath = noiseKind switch
                {
                    null => null,
                    "ambient" => owner.BaseAmbientNoisePath ?? fixedEnvNoise,
                    "music" => fixedMusic,
                    "chinese_babble" => fixedBabble,
                    _ => fixedEnvNoise,
                };

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S3", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.NoisyReverb,
                    sub,
                    "SingleTalk",
                    ownerId,
                    posGroupId,
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: fixedPosAudio,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: chosenRir.RelPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: noisePath,
                    NoiseType: noiseKind ?? "none",
                    IsRealRecorded: false,
                    SpatializeNoise: noisePath is not null,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: snrDb,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: allDurations.GetValueOrDefault(fixedPosAudio),
                    Split: owner.Split,
                    NearRirRoomId: chosenRir.RoomId,
                    NearRirDrrDb: Math.Round(chosenRir.DrrDb, 2),
                    PairedGroupId: posGroupId));

                bool sameGender = fixedImp.Gender == owner.Gender && owner.Gender is "M" or "F";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S3", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.NoisyReverb,
                    sub,
                    "SingleTalk",
                    ownerId,
                    negGroupId,
                    IsTargetOwner: false,
                    NegativeKind: sameGender ? "same_gender_impostor" : "random_impostor",
                    fixedImp.SpeakerKey,
                    fixedImp.Gender,
                    fixedImp.Corpus,
                    NearAudioPath: fixedImp.RelPath,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: chosenRir.RelPath,
                    EchoRirPath: null,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: noisePath,
                    NoiseType: noiseKind ?? "none",
                    IsRealRecorded: false,
                    SpatializeNoise: noisePath is not null,
                    FarEndNonlinear: false,
                    SignalToNoiseRatioDb: snrDb,
                    SignalToEchoRatioDb: 99.0,
                    EchoDelayMs: 0,
                    ClockDriftPpm: 0,
                    NearEndOnsetMs: 200,
                    WarmupDurationMs: 0,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: allDurations.GetValueOrDefault(fixedImp.RelPath),
                    Split: owner.Split,
                    NearRirRoomId: chosenRir.RoomId,
                    NearRirDrrDb: Math.Round(chosenRir.DrrDb, 2),
                    PairedGroupId: negGroupId));
            }
        }
    }

    private static void AddS4BargeInDoubleTalk(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, RirDescriptor> ownerBaseNearRir,
        Dictionary<string, RirDescriptor> ownerBaseEchoRir,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerTestAssets,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerShortAssets,
        List<ImpostorAsset> impostors,
        List<RirDescriptor> echoRirs,
        List<string> envNoises,
        List<string> farEndRel,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        List<ImpostorAsset> normalImps = impostors.Where(static i => !i.IsShort).ToList();

        // Varied onset (early 900ms, mid 2800ms, late 4500ms), path change, new echo room, nonlinear, and short barge-in!
        (double Ser, bool Nonlinear, bool UseShort, int OnsetMs, int WarmupMs, bool PathChange, bool NewEchoRoom, string Sub)[] posSpecs =
        [
            (6.0, false, false, 2800, 2200, false, false, "dt_ser_p6db_normal"),
            (0.0, false, false, 900, 600, false, false, "dt_ser_0db_early_onset"),
            (0.0, true, false, 2800, 2200, false, true, "dt_ser_0db_nonlinear_new_echo"),
            (0.0, false, false, 4200, 2500, true, false, "dt_ser_0db_path_change"),
            (-6.0, true, false, 2800, 2200, false, false, "dt_ser_m6db_hard"),
            (0.0, false, true, 2800, 2200, false, false, "dt_ser_0db_short"),
        ];

        for (int oi = 0; oi < generalOwnerIds.Count; oi++)
        {
            string ownerId = generalOwnerIds[oi];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            RirDescriptor baseNear = ownerBaseNearRir[ownerId];
            RirDescriptor baseEcho = ownerBaseEchoRir[ownerId];
            List<MaterializedUtteranceInfo> utts = ownerTestAssets[ownerId];
            List<MaterializedUtteranceInfo> shorts = ownerShortAssets[ownerId];

            for (int si = 0; si < posSpecs.Length; si++)
            {
                var spec = posSpecs[si];
                string audio = spec.UseShort && shorts.Count > 0 ? shorts[si % shorts.Count].RelPath : utts[(6 + si) % utts.Count].RelPath;
                string subActual = spec.UseShort && shorts.Count == 0 ? "dt_ser_0db_normal" : spec.Sub;
                string farEnd = Pick(farEndRel, rng);
                RirDescriptor chosenEcho = spec.NewEchoRoom ? PickDifferentRoom(echoRirs, baseEcho.RoomId, rng) : baseEcho;
                string? pathChangeRir = spec.PathChange ? PickDifferentRoom(echoRirs, chosenEcho.RoomId, rng).RelPath : null;
                int delayMs = 20 + (oi * 7 + si * 11) % 55;
                int driftPpm = si % 3 == 2 ? 50 : 0;

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S4", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.BargeInDoubleTalk,
                    subActual,
                    "BargeInCommand",
                    ownerId,
                    $"{ownerId}:s4:pos:{si}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: audio,
                    WarmupOwnerAudioPath: null,
                    FarEndAudioPath: farEnd,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: baseNear.RelPath,
                    EchoRirPath: chosenEcho.RelPath,
                    PathChangeEchoRirPath: pathChangeRir,
                    NoiseAudioPath: Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: spec.Nonlinear,
                    SignalToNoiseRatioDb: 20.0,
                    SignalToEchoRatioDb: spec.Ser,
                    EchoDelayMs: delayMs,
                    ClockDriftPpm: driftPpm,
                    NearEndOnsetMs: spec.OnsetMs,
                    WarmupDurationMs: spec.WarmupMs,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: allDurations.GetValueOrDefault(audio),
                    Split: owner.Split,
                    NearRirRoomId: baseNear.RoomId,
                    NearRirDrrDb: Math.Round(baseNear.DrrDb, 2),
                    EchoRirRoomId: chosenEcho.RoomId,
                    EchoRirDrrDb: Math.Round(chosenEcho.DrrDb, 2)));
            }

            if (oi >= 70)
                continue;

            // Exact SER labels matching SignalToEchoRatioDb with zero conflation (-3 dB labeled explicitly!).
            (double Ser, string Sub, int OnsetMs, int WarmupMs)[] negSpecs =
            [
                (6.0, "dt_impostor_ser_p6db", 2800, 2200),
                (0.0, "dt_impostor_ser_0db", 900, 600),
                (0.0, "dt_impostor_ser_0db", 2800, 2200),
                (-3.0, "dt_impostor_ser_m3db", 2800, 2200),
                (-6.0, "dt_impostor_ser_m6db", 2800, 2200),
            ];
            for (int ni = 0; ni < negSpecs.Length; ni++)
            {
                var nSpec = negSpecs[ni];
                ImpostorAsset imp = PickImpostor(normalImps, owner, wantSameGender: ni % 2 == 0, preferSameCorpus: true, rng);
                string farEnd = Pick(farEndRel, rng);
                RirDescriptor chosenEcho = ni == 2 ? PickDifferentRoom(echoRirs, baseEcho.RoomId, rng) : baseEcho;
                int delayMs = 20 + (oi * 5 + ni * 13) % 55;

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S4", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.BargeInDoubleTalk,
                    nSpec.Sub,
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
                    NearRirPath: baseNear.RelPath,
                    EchoRirPath: chosenEcho.RelPath,
                    PathChangeEchoRirPath: null,
                    NoiseAudioPath: Pick(envNoises, rng),
                    NoiseType: "ambient",
                    IsRealRecorded: false,
                    SpatializeNoise: true,
                    FarEndNonlinear: ni % 2 == 1,
                    SignalToNoiseRatioDb: 20.0,
                    SignalToEchoRatioDb: nSpec.Ser,
                    EchoDelayMs: delayMs,
                    ClockDriftPpm: ni == 3 ? -50 : 0,
                    NearEndOnsetMs: nSpec.OnsetMs,
                    WarmupDurationMs: nSpec.WarmupMs,
                    StrongUpstreamEvidence: false,
                    SourceDurationSeconds: allDurations.GetValueOrDefault(imp.RelPath),
                    Split: owner.Split,
                    NearRirRoomId: baseNear.RoomId,
                    NearRirDrrDb: Math.Round(baseNear.DrrDb, 2),
                    EchoRirRoomId: chosenEcho.RoomId,
                    EchoRirDrrDb: Math.Round(chosenEcho.DrrDb, 2)));
            }
        }
    }

    private static void AddS5BargeInPureEcho(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        List<RirDescriptor> echoRirs,
        List<string> envNoises,
        List<string> farEndRel,
        List<(string PairId, string SubSet, string MicRel, string RenderRel, double Duration)> realEchoRel,
        Random rng)
    {
        // 450 synthetic 20s clips (18s post-warmup each = 2.25h) + up to 320 real hardware AEC-Challenge clips (~0.90h) => >= 3.1 hours real exposure!
        for (int i = 0; i < 450; i++)
        {
            string ownerId = generalOwnerIds[i % generalOwnerIds.Count];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            bool pathChange = i % 3 == 0;
            bool nonlinear = i % 2 == 0;
            double ser = (i % 3) switch { 0 => -6.0, 1 => 0.0, _ => -9.0 };
            RirDescriptor echoRir = Pick(echoRirs, rng);
            string? secondRir = pathChange ? PickDifferentRoom(echoRirs, echoRir.RoomId, rng).RelPath : null;
            string sub = pathChange ? "pure_echo_path_change" : (nonlinear ? "pure_echo_nonlinear" : "pure_echo_linear");

            trials.Add(new SpeakerTrialCase(
                NextTrialId("S5", ref trialSeq),
                $"full,{owner.Split}",
                SpeakerScenarioCategory.BargeInPureEcho,
                sub,
                "BargeInCommand",
                ownerId,
                $"echo_synth:{i:D3}",
                IsTargetOwner: false,
                NegativeKind: "pure_echo_synth",
                "wenetspeech4tts:farend",
                "U",
                "wenetspeech4tts",
                NearAudioPath: null,
                WarmupOwnerAudioPath: null,
                FarEndAudioPath: farEndRel[i % farEndRel.Count],
                RealEchoMicPath: null,
                RealEchoRenderPath: null,
                NearRirPath: null,
                EchoRirPath: echoRir.RelPath,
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
                SourceDurationSeconds: PureEchoSynthDurationSeconds,
                Split: owner.Split,
                EchoRirRoomId: echoRir.RoomId,
                EchoRirDrrDb: Math.Round(echoRir.DrrDb, 2)));
        }

        for (int i = 0; i < realEchoRel.Count; i++)
        {
            var pair = realEchoRel[i];
            string ownerId = generalOwnerIds[i % generalOwnerIds.Count];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            bool hasMovement = pair.PairId.Contains("movement", StringComparison.OrdinalIgnoreCase);
            string sub = hasMovement ? "pure_echo_real_movement" : "pure_echo_real_static";
            trials.Add(new SpeakerTrialCase(
                NextTrialId("S5", ref trialSeq),
                $"full,{owner.Split}",
                SpeakerScenarioCategory.BargeInPureEcho,
                sub,
                "BargeInCommand",
                ownerId,
                $"echo_real:{pair.PairId}",
                IsTargetOwner: false,
                NegativeKind: "pure_echo_real",
                "aec_challenge:farend",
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
                SourceDurationSeconds: pair.Duration,
                Split: owner.Split));
        }
    }

    private static void AddS6WakeupSameWord(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<(string Rel, int Kw)>> TestBuckets)> mobvoiOwners,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)> mobvoiImpostors,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        string[] bucketNames = ["near_1m_quiet", "mid_3m_tv", "far_5m_music"];
        foreach (var (ownerId, spk, buckets) in mobvoiOwners)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            // Paired strong vs normal KWS on matched kw0 & kw1 across all 3 distance/noise tiers!
            foreach (string bName in bucketNames)
            {
                List<(string Rel, int Kw)> list = buckets[bName];
                foreach (int kw in new[] { 0, 1 })
                {
                    var sample = list.FirstOrDefault(x => x.Kw == kw);
                    if (string.IsNullOrEmpty(sample.Rel))
                        continue;
                    string pairId = $"s6_pair_pos_{ownerId}_{bName}_kw{kw}";
                    foreach (bool strongKws in new[] { false, true })
                    {
                        string sub = $"{bName}_{(strongKws ? "strong_kws" : "normal_kws")}";
                        trials.Add(MakeRealTrial(
                            NextTrialId("S6", ref trialSeq),
                            owner.Split,
                            SpeakerScenarioCategory.WakeupSameWord,
                            sub,
                            "Wakeup",
                            ownerId,
                            pairId,
                            isTarget: true,
                            negativeKind: "none",
                            owner.CanonicalSpeakerKey,
                            spk.Gender,
                            "mobvoi_ptest",
                            sample.Rel,
                            strongKws,
                            allDurations.GetValueOrDefault(sample.Rel),
                            tag: $"kw{kw}",
                            pairedGroupId: pairId));
                    }
                }
            }

            // Condition-matched impostors covering ALL 3 buckets (1m, 3m, 5m) AND BOTH kw0 & kw1, paired across normal vs strong KWS!
            foreach (string bName in bucketNames)
            {
                foreach (int kw in new[] { 0, 1 })
                {
                    List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)> matchedSameGender = mobvoiImpostors
                        .Where(x => x.SpkKey != owner.CanonicalSpeakerKey && x.Bucket == bName && x.Kw == kw && x.Gender == spk.Gender)
                        .ToList();
                    List<(string SpkKey, string Gender, int Kw, string Bucket, string Rel)> matchedAny = mobvoiImpostors
                        .Where(x => x.SpkKey != owner.CanonicalSpeakerKey && x.Bucket == bName && x.Kw == kw)
                        .ToList();
                    var poolList = matchedSameGender.Count > 0 ? matchedSameGender : (matchedAny.Count > 0 ? matchedAny : mobvoiImpostors.Where(x => x.SpkKey != owner.CanonicalSpeakerKey).ToList());
                    if (poolList.Count == 0)
                        continue;

                    var imp = poolList[rng.Next(poolList.Count)];
                    bool sameGender = imp.Gender == spk.Gender && spk.Gender is "M" or "F";
                    string pairId = $"s6_pair_neg_{ownerId}_{bName}_kw{kw}_{SanitizeId(imp.SpkKey)}";
                    foreach (bool strongKws in new[] { false, true })
                    {
                        string sub = $"{bName}_imp_{(sameGender ? "same_gender" : "random")}_{(strongKws ? "strong_kws" : "normal_kws")}";
                        trials.Add(MakeRealTrial(
                            NextTrialId("S6", ref trialSeq),
                            owner.Split,
                            SpeakerScenarioCategory.WakeupSameWord,
                            sub,
                            "Wakeup",
                            ownerId,
                            pairId,
                            isTarget: false,
                            negativeKind: sameGender ? "wakeup_sameword_same_gender" : "wakeup_sameword_random",
                            imp.SpkKey,
                            imp.Gender,
                            "mobvoi_ptest",
                            imp.Rel,
                            strongKws,
                            allDurations.GetValueOrDefault(imp.Rel),
                            tag: $"kw{imp.Kw}",
                            pairedGroupId: pairId));
                    }
                }
            }
        }
    }

    private static void AddS7WarmSessionSecurity(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<string> generalOwnerIds,
        List<string> ramcOwnerIds,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        Dictionary<string, RirDescriptor> ownerBaseNearRir,
        Dictionary<string, ScannedSpeaker> ownerMeta,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerTestAssets,
        Dictionary<string, List<MaterializedUtteranceInfo>> ownerShortAssets,
        Dictionary<string, (List<MaterializedUtteranceInfo> Normals, List<MaterializedUtteranceInfo> Shorts, string Gender)> ramcPartners,
        List<ImpostorAsset> impostors,
        List<string> envNoises,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        List<ImpostorAsset> normalImps = impostors.Where(static i => !i.IsShort).ToList();
        List<ImpostorAsset> shortImps = impostors.Where(static i => i.IsShort).ToList();

        List<string> selected = ramcOwnerIds.Concat(generalOwnerIds.Where(id => !ramcOwnerIds.Contains(id))).Take(50).ToList();
        foreach (string ownerId in selected)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            RirDescriptor baseRir = ownerBaseNearRir[ownerId];
            List<MaterializedUtteranceInfo> utts = ownerTestAssets[ownerId];
            List<MaterializedUtteranceInfo> shorts = ownerShortAssets[ownerId];
            if (utts.Count < 4)
                continue;

            for (int p = 0; p < 3; p++)
            {
                string warmupTurn = utts[p % utts.Count].RelPath;
                string followUp = shorts.Count > 0 ? shorts[(p + 2) % shorts.Count].RelPath : utts[(p + 3) % utts.Count].RelPath;
                string sub = shorts.Count > 0 ? "warm_owner_short_followup" : "warm_owner_followup";
                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S7", ref trialSeq),
                    $"full,{owner.Split}",
                    SpeakerScenarioCategory.WarmSessionSecurity,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s7:pos:{p}",
                    IsTargetOwner: true,
                    NegativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    owner.Gender,
                    owner.Corpus,
                    NearAudioPath: followUp,
                    WarmupOwnerAudioPath: warmupTurn,
                    FarEndAudioPath: null,
                    RealEchoMicPath: null,
                    RealEchoRenderPath: null,
                    NearRirPath: baseRir.RelPath,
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
                    SourceDurationSeconds: allDurations.GetValueOrDefault(followUp),
                    Split: owner.Split,
                    NearRirRoomId: baseRir.RoomId,
                    NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
            }

            for (int n = 0; n < 4; n++)
            {
                string warmupTurn = utts[(n + 1) % utts.Count].RelPath;
                bool wantShort = n < 2 && shortImps.Count > 0;
                string impPath;
                string impSpk;
                string impGender;
                string impCorpus;
                string negKind;

                ScannedSpeaker spk = ownerMeta[ownerId];
                string? validPartner = spk.PartnerSpeakerKeys.FirstOrDefault(pk => !string.Equals(pk, owner.CanonicalSpeakerKey, StringComparison.Ordinal) && ramcPartners.ContainsKey(pk));
                if (n == 0 && validPartner is not null && ramcPartners.TryGetValue(validPartner, out var pData) && (pData.Shorts.Count > 0 || pData.Normals.Count > 0))
                {
                    impPath = pData.Shorts.Count > 0 ? pData.Shorts[0].RelPath : pData.Normals[0].RelPath;
                    impSpk = validPartner;
                    impGender = pData.Gender;
                    impCorpus = "magicdata_ramc";
                    negKind = "warm_hijack_partner";
                }
                else
                {
                    ImpostorAsset imp = PickImpostor(wantShort ? shortImps : normalImps, owner, wantSameGender: n % 2 == 0, preferSameCorpus: true, rng);
                    impPath = imp.RelPath;
                    impSpk = imp.SpeakerKey;
                    impGender = imp.Gender;
                    impCorpus = imp.Corpus;
                    negKind = wantShort ? "warm_hijack_short_impostor" : "warm_hijack_normal_impostor";
                }

                trials.Add(new SpeakerTrialCase(
                    NextTrialId("S7", ref trialSeq),
                    $"full,{owner.Split}",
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
                    NearRirPath: baseRir.RelPath,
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
                    SourceDurationSeconds: allDurations.GetValueOrDefault(impPath),
                    Split: owner.Split,
                    NearRirRoomId: baseRir.RoomId,
                    NearRirDrrDb: Math.Round(baseRir.DrrDb, 2)));
            }
        }
    }

    private static void AddS8aThreeDSpeaker(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<(string OwnerId, ScannedSpeaker Spk, Dictionary<string, List<string>> Buckets)> threeDOwners,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        List<(string SpkKey, string Distance, string Rel)> threeDImpostors,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        if (threeDOwners.Count == 0 || threeDImpostors.Count == 0)
            return;

        string[] subOrder = ["cross_device_only", "cross_distance_only", "cross_dialect_only", "multi_factor_shift", "same_condition"];
        foreach (var (ownerId, spk, buckets) in threeDOwners)
        {
            SpeakerOwnerEntry owner = ownerById[ownerId];
            int posCount = 0;
            foreach (string sub in subOrder)
            {
                List<string> list = buckets[sub];
                int cap = sub == "same_condition" ? 1 : 2;
                for (int i = 0; i < Math.Min(cap, list.Count); i++)
                {
                    trials.Add(MakeRealTrial(
                        NextTrialId("S8A", ref trialSeq),
                        owner.Split,
                        SpeakerScenarioCategory.RealMultiDomain3DSpeaker,
                        $"3dspeaker_{sub}",
                        "SingleTalk",
                        ownerId,
                        $"{ownerId}:s8a:pos:{sub}:{i}",
                        isTarget: true,
                        negativeKind: "none",
                        owner.CanonicalSpeakerKey,
                        spk.Gender,
                        "3dspeaker_test",
                        list[i],
                        strongUpstream: false,
                        allDurations.GetValueOrDefault(list[i])));
                    posCount++;
                }
            }

            List<(string SpkKey, string Distance, string Rel)> validImps = threeDImpostors.Where(x => x.SpkKey != owner.CanonicalSpeakerKey).ToList();
            List<(string SpkKey, string Distance, string Rel)> nearImps = validImps.Where(x => x.Distance == "Distance00").ToList();
            List<(string SpkKey, string Distance, string Rel)> farImps = validImps.Where(x => x.Distance != "Distance00").ToList();

            int negTarget = Math.Max(4, posCount);
            for (int n = 0; n < negTarget; n++)
            {
                bool wantFar = n % 2 == 1 && farImps.Count > 0;
                var poolList = wantFar ? farImps : (nearImps.Count > 0 ? nearImps : validImps);
                var imp = poolList[rng.Next(poolList.Count)];
                string sub = imp.Distance == "Distance00" ? "3dspeaker_impostor_near" : "3dspeaker_impostor_far";
                trials.Add(MakeRealTrial(
                    NextTrialId("S8A", ref trialSeq),
                    owner.Split,
                    SpeakerScenarioCategory.RealMultiDomain3DSpeaker,
                    sub,
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8a:neg:{imp.SpkKey}:{n}",
                    isTarget: false,
                    negativeKind: sub,
                    imp.SpkKey,
                    "U",
                    "3dspeaker_test",
                    imp.Rel,
                    strongUpstream: false,
                    allDurations.GetValueOrDefault(imp.Rel)));
            }
        }
    }

    private static void AddS8bAliMeeting(
        List<SpeakerTrialCase> trials,
        ref int trialSeq,
        List<(string OwnerId, ScannedSpeaker Spk, List<string> FarClean, List<string> FarOverlap)> aliOwners,
        Dictionary<string, SpeakerOwnerEntry> ownerById,
        List<(string Rel, string SessionId, HashSet<string> Participants)> aliMultiOverlap,
        Dictionary<string, double> allDurations,
        Random rng)
    {
        if (aliOwners.Count < 2)
            return;

        for (int oi = 0; oi < aliOwners.Count; oi++)
        {
            var (ownerId, spk, farClean, farOverlap) = aliOwners[oi];
            SpeakerOwnerEntry owner = ownerById[ownerId];
            string ownerSession = spk.Sessions.FirstOrDefault() ?? string.Empty;

            for (int i = 0; i < Math.Min(2, farClean.Count); i++)
            {
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    owner.Split,
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_far_single",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:clean:{i}",
                    isTarget: true,
                    negativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    "U",
                    "alimeeting_test",
                    farClean[i],
                    strongUpstream: false,
                    allDurations.GetValueOrDefault(farClean[i]),
                    tag: ownerSession));
            }
            for (int i = 0; i < Math.Min(2, farOverlap.Count); i++)
            {
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    owner.Split,
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_far_overlap",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:ov:{i}",
                    isTarget: true,
                    negativeKind: "none",
                    owner.CanonicalSpeakerKey,
                    "U",
                    "alimeeting_test",
                    farOverlap[i],
                    strongUpstream: false,
                    allDurations.GetValueOrDefault(farOverlap[i]),
                    tag: ownerSession));
            }

            // Strictly disjoint same-room vs other-room lists!
            var sameMeeting = aliOwners
                .Where(x => x.OwnerId != ownerId && string.Equals(x.Spk.Sessions.FirstOrDefault(), ownerSession, StringComparison.Ordinal) && x.FarClean.Count > 0)
                .ToList();
            var otherMeeting = aliOwners
                .Where(x => x.OwnerId != ownerId && !string.Equals(x.Spk.Sessions.FirstOrDefault(), ownerSession, StringComparison.Ordinal) && x.FarClean.Count > 0)
                .ToList();

            // 1. Same-room single impostors (2)
            for (int n = 0; n < Math.Min(2, sameMeeting.Count); n++)
            {
                var impEntry = sameMeeting[n];
                string impAudio = impEntry.FarClean[rng.Next(impEntry.FarClean.Count)];
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    owner.Split,
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_same_room_impostor",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:same:{impEntry.OwnerId}:{n}",
                    isTarget: false,
                    negativeKind: "meeting_same_room_impostor",
                    impEntry.Spk.SpeakerKey,
                    "U",
                    "alimeeting_test",
                    impAudio,
                    strongUpstream: false,
                    allDurations.GetValueOrDefault(impAudio),
                    tag: impEntry.Spk.Sessions.FirstOrDefault()));
            }

            // 2. Other-room single impostors (2, guaranteed different meeting session!)
            for (int n = 0; n < Math.Min(2, otherMeeting.Count); n++)
            {
                var impEntry = otherMeeting[rng.Next(otherMeeting.Count)];
                string impAudio = impEntry.FarClean[rng.Next(impEntry.FarClean.Count)];
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    owner.Split,
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_other_room_impostor",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:other:{impEntry.OwnerId}:{n}",
                    isTarget: false,
                    negativeKind: "meeting_other_room_impostor",
                    impEntry.Spk.SpeakerKey,
                    "U",
                    "alimeeting_test",
                    impAudio,
                    strongUpstream: false,
                    allDurations.GetValueOrDefault(impAudio),
                    tag: impEntry.Spk.Sessions.FirstOrDefault()));
            }

            // 3. Real two-impostor overlapping speech (neither participant is the owner!)
            var twoImpOverlap = aliMultiOverlap.Where(m => !m.Participants.Contains(owner.CanonicalSpeakerKey)).ToList();
            var sameRoomTwoImp = twoImpOverlap.Where(m => string.Equals(m.SessionId, ownerSession, StringComparison.Ordinal)).ToList();
            var ovPool = sameRoomTwoImp.Count > 0 ? sameRoomTwoImp : twoImpOverlap;
            for (int n = 0; n < Math.Min(2, ovPool.Count); n++)
            {
                var seg = ovPool[rng.Next(ovPool.Count)];
                trials.Add(MakeRealTrial(
                    NextTrialId("S8B", ref trialSeq),
                    owner.Split,
                    SpeakerScenarioCategory.RealMeetingAliMeeting,
                    "alimeeting_far_overlap_impostor",
                    "SingleTalk",
                    ownerId,
                    $"{ownerId}:s8b:ovimp:{seg.SessionId}:{n}",
                    isTarget: false,
                    negativeKind: "meeting_two_impostor_overlap",
                    string.Join('+', seg.Participants),
                    "U",
                    "alimeeting_test",
                    seg.Rel,
                    strongUpstream: false,
                    allDurations.GetValueOrDefault(seg.Rel),
                    tag: seg.SessionId));
            }
        }
    }

    private static SpeakerTrialCase MakeRealTrial(
        string id,
        string split,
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
        double durationSec,
        string? tag = null,
        string? pairedGroupId = null)
        => new(
            id,
            $"full,{split}",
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
            SourceDurationSeconds: durationSec,
            Tag: tag,
            Split: split,
            PairedGroupId: pairedGroupId);

    private static List<string> BuildChineseBabbleTracks(List<string> sourceWavs, string outDir, int count, Random rng)
    {
        var results = new List<string>();
        if (sourceWavs.Count < 3)
            return results;

        int length = SampleRate * 10;
        for (int b = 0; b < count; b++)
        {
            string rel = $"assets/noises/cn_babble_{b:D2}.wav";
            string dest = Path.Combine(outDir, rel);
            if (!File.Exists(dest))
            {
                var mix = new float[length];
                int talkers = 2 + (b % 2);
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
        // Concentrate smoke suite on dev-split owners so smoke checks never peek at held-out test speakers!
        var smokeIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (IGrouping<SpeakerScenarioCategory, SpeakerTrialCase> group in trials.GroupBy(static t => t.Scenario))
        {
            List<SpeakerTrialCase> preferredPool = group.Where(static t => t.Split == "dev").ToList();
            if (preferredPool.Count < 24)
                preferredPool = group.ToList();

            List<string> ownersInScenario = DeterministicHash.StableShuffle(
                preferredPool.Select(static t => t.OwnerId).Distinct(StringComparer.Ordinal).OrderBy(static x => x, StringComparer.Ordinal),
                DeterministicHash.StableSeed(seed, $"smoke_owners_{group.Key}"));
            HashSet<string> chosenOwners = ownersInScenario.Take(6).ToHashSet(StringComparer.Ordinal);

            List<SpeakerTrialCase> pos = DeterministicHash.StableShuffle(
                preferredPool.Where(t => t.IsTargetOwner && chosenOwners.Contains(t.OwnerId)),
                DeterministicHash.StableSeed(seed, $"smoke_pos_{group.Key}"));
            List<SpeakerTrialCase> neg = DeterministicHash.StableShuffle(
                preferredPool.Where(t => !t.IsTargetOwner && chosenOwners.Contains(t.OwnerId)),
                DeterministicHash.StableSeed(seed, $"smoke_neg_{group.Key}"));

            int targetPos = group.Key == SpeakerScenarioCategory.BargeInPureEcho ? 0 : 12;
            int targetNeg = group.Key == SpeakerScenarioCategory.BargeInPureEcho ? 16 : 12;
            foreach (SpeakerTrialCase t in pos.Take(targetPos))
                smokeIds.Add(t.TrialId);
            foreach (SpeakerTrialCase t in neg.Take(targetNeg))
                smokeIds.Add(t.TrialId);

            if (pos.Count < targetPos)
            {
                foreach (SpeakerTrialCase t in DeterministicHash.StableShuffle(preferredPool.Where(t => t.IsTargetOwner && !smokeIds.Contains(t.TrialId)), DeterministicHash.StableSeed(seed, $"smoke_pos_extra_{group.Key}")).Take(targetPos - pos.Count))
                    smokeIds.Add(t.TrialId);
            }
            if (neg.Count < targetNeg)
            {
                foreach (SpeakerTrialCase t in DeterministicHash.StableShuffle(preferredPool.Where(t => !t.IsTargetOwner && !smokeIds.Contains(t.TrialId)), DeterministicHash.StableSeed(seed, $"smoke_neg_extra_{group.Key}")).Take(targetNeg - neg.Count))
                    smokeIds.Add(t.TrialId);
            }
        }

        return trials.Select(t => smokeIds.Contains(t.TrialId) ? t with { SuiteTags = $"{t.SuiteTags},smoke" } : t).ToList();
    }

    private static void VerifyDatasetIntegrity(
        IReadOnlyList<SpeakerOwnerEntry> owners,
        IReadOnlyList<SpeakerTrialCase> trials,
        Dictionary<string, HashSet<string>> ownerEnrollGenres,
        Dictionary<string, string> allPcmHashes,
        Dictionary<string, double> allDurations,
        IReadOnlyDictionary<string, string> sourceProvenance)
    {
        var ownerById = owners.ToDictionary(static o => o.OwnerId, StringComparer.Ordinal);
        var enrollPathsByOwner = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        var enrollPcmByOwner = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        var enrollSourceByOwner = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        var devSpeakers = new HashSet<string>(StringComparer.Ordinal);
        var testSpeakers = new HashSet<string>(StringComparer.Ordinal);
        var devSessions = new HashSet<string>(StringComparer.Ordinal);
        var testSessions = new HashSet<string>(StringComparer.Ordinal);

        foreach (SpeakerOwnerEntry o in owners)
        {
            if (string.IsNullOrWhiteSpace(o.CanonicalSpeakerKey) || o.CanonicalSpeakerKey != $"{o.Corpus}:{o.RawSpeakerId}")
                throw new InvalidOperationException($"Owner '{o.OwnerId}' has invalid CanonicalSpeakerKey '{o.CanonicalSpeakerKey}'.");

            if (o.Split == "dev")
            {
                devSpeakers.Add(o.CanonicalSpeakerKey);
                if (!string.IsNullOrWhiteSpace(o.SessionId)) devSessions.Add($"{o.Corpus}:{o.SessionId}");
            }
            else
            {
                testSpeakers.Add(o.CanonicalSpeakerKey);
                if (!string.IsNullOrWhiteSpace(o.SessionId)) testSessions.Add($"{o.Corpus}:{o.SessionId}");
            }

            var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var pcms = new HashSet<string>(StringComparer.Ordinal);
            var srcs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string p in o.CleanEnrollPaths.Concat(o.DoubleTalkEnrollPaths).Concat(o.WakeupEnrollPaths))
            {
                paths.Add(p);
                if (allPcmHashes.TryGetValue(p, out string? h)) pcms.Add(h);
                if (sourceProvenance.TryGetValue(p, out string? src)) srcs.Add(src);
            }
            enrollPathsByOwner[o.OwnerId] = paths;
            enrollPcmByOwner[o.OwnerId] = pcms;
            enrollSourceByOwner[o.OwnerId] = srcs;
        }

        if (devSpeakers.Overlaps(testSpeakers))
            throw new InvalidOperationException("Split leakage: dev and test splits share owner speaker keys.");
        if (devSessions.Overlaps(testSessions))
            throw new InvalidOperationException("Split leakage: dev and test splits share recording sessions.");

        foreach (SpeakerTrialCase t in trials)
        {
            if (!ownerById.TryGetValue(t.OwnerId, out SpeakerOwnerEntry? owner))
                throw new InvalidOperationException($"Trial '{t.TrialId}' references unknown owner '{t.OwnerId}'.");

            // 1. Identity integrity: a negative trial MUST NEVER belong to the enrolled owner!
            if (!t.IsTargetOwner && string.Equals(t.TrialSpeakerId, owner.CanonicalSpeakerKey, StringComparison.Ordinal))
                throw new InvalidOperationException($"Identity leakage: negative trial '{t.TrialId}' uses owner '{owner.CanonicalSpeakerKey}' as impostor.");
            if (!t.IsTargetOwner && t.TrialSpeakerId.Split('+').Any(id => string.Equals(id, owner.CanonicalSpeakerKey, StringComparison.Ordinal)))
                throw new InvalidOperationException($"Identity leakage: multi-talker negative '{t.TrialId}' contains owner '{owner.CanonicalSpeakerKey}'.");
            if (t.IsTargetOwner && !string.Equals(t.TrialSpeakerId, owner.CanonicalSpeakerKey, StringComparison.Ordinal))
                throw new InvalidOperationException($"Positive trial '{t.TrialId}' speaker '{t.TrialSpeakerId}' != owner '{owner.CanonicalSpeakerKey}'.");

            // 2. Enrollment file, source provenance, and decoded PCM SHA-256 disjointness!
            CheckNoEnrollmentOverlap(t.TrialId, t.NearAudioPath, enrollPathsByOwner[t.OwnerId], enrollPcmByOwner[t.OwnerId], enrollSourceByOwner[t.OwnerId], allPcmHashes, sourceProvenance);
            CheckNoEnrollmentOverlap(t.TrialId, t.WarmupOwnerAudioPath, enrollPathsByOwner[t.OwnerId], enrollPcmByOwner[t.OwnerId], enrollSourceByOwner[t.OwnerId], allPcmHashes, sourceProvenance);

            // 3. Sub-scenario label assertions!
            if (t.Scenario == SpeakerScenarioCategory.SingleTalkShort && t.IsTargetOwner && t.NearAudioPath is not null)
            {
                double dur = allDurations.GetValueOrDefault(t.NearAudioPath);
                if (t.SubScenario == "short_ultra_250_450ms" && (dur < 0.24 || dur >= 0.45))
                    throw new InvalidOperationException($"S2 duration mismatch on '{t.TrialId}': sub={t.SubScenario}, actual={dur:F3}s.");
                if (t.SubScenario == "short_450_800ms" && (dur < 0.45 || dur > 0.85))
                    throw new InvalidOperationException($"S2 duration mismatch on '{t.TrialId}': sub={t.SubScenario}, actual={dur:F3}s.");
            }
            if (t.Scenario == SpeakerScenarioCategory.BargeInDoubleTalk && !t.IsTargetOwner)
            {
                if ((t.SubScenario.Contains("p6db", StringComparison.Ordinal) && Math.Abs(t.SignalToEchoRatioDb - 6.0) > 0.1)
                    || (t.SubScenario.Contains("0db", StringComparison.Ordinal) && Math.Abs(t.SignalToEchoRatioDb - 0.0) > 0.1)
                    || (t.SubScenario.Contains("m3db", StringComparison.Ordinal) && Math.Abs(t.SignalToEchoRatioDb - (-3.0)) > 0.1)
                    || (t.SubScenario.Contains("m6db", StringComparison.Ordinal) && Math.Abs(t.SignalToEchoRatioDb - (-6.0)) > 0.1))
                {
                    throw new InvalidOperationException($"S4 SER label mismatch on '{t.TrialId}': sub={t.SubScenario}, SER={t.SignalToEchoRatioDb}.");
                }
            }
            if (t.Scenario == SpeakerScenarioCategory.SingleTalkCore && t.SubScenario == "cnceleb_cross_genre" && ownerEnrollGenres.TryGetValue(t.OwnerId, out HashSet<string>? enGenres))
            {
                if (!string.IsNullOrWhiteSpace(t.Tag) && enGenres.Contains(t.Tag))
                    throw new InvalidOperationException($"S1 cross-genre mismatch on '{t.TrialId}': genre '{t.Tag}' exists in enrollment.");
            }
            if (t.Scenario == SpeakerScenarioCategory.NoisyReverb && t.SubScenario.Contains("reverb", StringComparison.Ordinal))
            {
                if (!string.IsNullOrWhiteSpace(t.NearRirRoomId) && string.Equals(t.NearRirRoomId, owner.BaseRoomId, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException($"S3 room leakage on '{t.TrialId}': far RIR room '{t.NearRirRoomId}' equals enrollment room '{owner.BaseRoomId}'.");
            }
            if (t.Scenario == SpeakerScenarioCategory.RealMeetingAliMeeting && t.SubScenario == "alimeeting_other_room_impostor")
            {
                if (!string.IsNullOrWhiteSpace(t.Tag) && string.Equals(t.Tag, owner.SessionId, StringComparison.Ordinal))
                    throw new InvalidOperationException($"S8b session mismatch on '{t.TrialId}': other_room impostor shares session '{owner.SessionId}'.");
            }
        }
    }

    private static void CheckNoEnrollmentOverlap(
        string trialId,
        string? relPath,
        HashSet<string> enrollPaths,
        HashSet<string> enrollPcms,
        HashSet<string> enrollSources,
        Dictionary<string, string> allPcmHashes,
        IReadOnlyDictionary<string, string> sourceProvenance)
    {
        if (string.IsNullOrWhiteSpace(relPath))
            return;
        if (enrollPaths.Contains(relPath))
            throw new InvalidOperationException($"Path leakage on '{trialId}': '{relPath}' is in owner enrollment.");
        if (allPcmHashes.TryGetValue(relPath, out string? pcm) && enrollPcms.Contains(pcm))
            throw new InvalidOperationException($"PCM SHA-256 leakage on '{trialId}': '{relPath}' has identical PCM to owner enrollment.");
        if (sourceProvenance.TryGetValue(relPath, out string? src) && enrollSources.Contains(src))
            throw new InvalidOperationException($"Source provenance leakage on '{trialId}': '{src}' is in owner enrollment.");
    }

    private static Dictionary<string, string> ComputeReferencedFileSha256(
        string outDir,
        IReadOnlyList<SpeakerOwnerEntry> owners,
        IReadOnlyList<SpeakerTrialCase> trials,
        out HashSet<string> referencedRelPaths)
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

        referencedRelPaths = relPaths;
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
            SchemaVersion: "2.0",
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
        string outDir,
        int duplicatePcmBlocked)
    {
        // Exact match with AcousticSceneSynthesizer post-warmup pure-echo candidate duration!
        double pureEchoSeconds = 0;
        foreach (SpeakerTrialCase t in trials.Where(static t => t.Scenario == SpeakerScenarioCategory.BargeInPureEcho))
        {
            if (t.RealEchoMicPath is not null && t.RealEchoRenderPath is not null)
            {
                WaveAudioCodec.TryGetWaveInfo(Path.Combine(outDir, t.RealEchoMicPath), out _, out _, out double micDur);
                WaveAudioCodec.TryGetWaveInfo(Path.Combine(outDir, t.RealEchoRenderPath), out _, out _, out double renDur);
                double totalDur = Math.Min(micDur, renDur);
                double warmupSec = Math.Min(totalDur / 3.0, Math.Max(1.0, t.WarmupDurationMs / 1000.0));
                pureEchoSeconds += Math.Max(0.5, totalDur - warmupSec);
            }
            else if (t.SourceDurationSeconds > 0)
            {
                double playbackDur = Math.Max(t.SourceDurationSeconds, (t.WarmupDurationMs + 3000) / 1000.0);
                double warmupSec = Math.Min(playbackDur - 1.0, Math.Max(1.0, t.WarmupDurationMs / 1000.0));
                pureEchoSeconds += Math.Max(1.0, playbackDur - warmupSec);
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
            ZeroOverlapVerified: true,
            DevOwners: owners.Count(static o => o.Split == "dev"),
            TestOwners: owners.Count(static o => o.Split == "test"),
            TotalDevTrials: trials.Count(static t => t.Split == "dev"),
            TotalTestTrials: trials.Count(static t => t.Split == "test"),
            DuplicatePcmBlockedCount: duplicatePcmBlocked);
    }

    private static bool TryComputeDrr(string rirPath, out double drrDb)
    {
        drrDb = 0;
        try
        {
            float[] samples = WaveAudioCodec.LoadMono(rirPath, SampleRate).Samples;
            if (samples.Length == 0)
                return false;
            drrDb = AcousticSceneSynthesizer.ComputeDrrDb(samples);
            return double.IsFinite(drrDb);
        }
        catch
        {
            return false;
        }
    }

    private static List<ScannedSpeaker> SelectBalancedThreeDSpeakers(List<ScannedSpeaker> threeDSpks, int targetCount)
    {
        var withDeviceOnly = new List<(ScannedSpeaker Spk, int Richness)>();
        var withDialectOnly = new List<(ScannedSpeaker Spk, int Richness)>();
        var fallback = new List<ScannedSpeaker>();

        foreach (ScannedSpeaker spk in threeDSpks.OrderBy(static s => s.SpeakerKey, StringComparer.Ordinal))
        {
            var grouped = spk.NormalUtterances
                .GroupBy(static u => (Dev: u.Device ?? "Device00", Dist: u.Distance ?? "Distance00", Dial: u.Dialect ?? "Dialect00"))
                .OrderByDescending(static g => g.Key.Dist == "Distance00" && g.Key.Dial == "Dialect00" ? 1000 + g.Count() : g.Count())
                .ToList();
            if (grouped.Count == 0 || grouped[0].Count() < 5)
                continue;

            var baseKey = grouped[0].Key;
            bool hasDevOnly = grouped.Skip(1).Any(g => g.Key.Dev != baseKey.Dev && g.Key.Dist == baseKey.Dist && g.Key.Dial == baseKey.Dial);
            bool hasDialOnly = grouped.Skip(1).Any(g => g.Key.Dev == baseKey.Dev && g.Key.Dist == baseKey.Dist && g.Key.Dial != baseKey.Dial);
            bool hasMulti = grouped.Skip(1).Any(g => ((g.Key.Dev != baseKey.Dev ? 1 : 0) + (g.Key.Dist != baseKey.Dist ? 1 : 0) + (g.Key.Dial != baseKey.Dial ? 1 : 0)) >= 2);
            int richness = (hasDevOnly ? 2 : 0) + (hasDialOnly ? 2 : 0) + (hasMulti ? 1 : 0) + grouped.Count;

            if (hasDevOnly)
                withDeviceOnly.Add((spk, richness));
            if (hasDialOnly)
                withDialectOnly.Add((spk, richness));
            fallback.Add(spk);
        }

        var selected = new List<ScannedSpeaker>(targetCount);
        var used = new HashSet<string>(StringComparer.Ordinal);
        int half = targetCount / 2;

        foreach (var item in withDeviceOnly.OrderByDescending(static x => x.Richness).ThenBy(static x => x.Spk.SpeakerKey, StringComparer.Ordinal))
        {
            if (selected.Count >= half)
                break;
            if (used.Add(item.Spk.SpeakerKey))
                selected.Add(item.Spk);
        }
        foreach (var item in withDialectOnly.OrderByDescending(static x => x.Richness).ThenBy(static x => x.Spk.SpeakerKey, StringComparer.Ordinal))
        {
            if (selected.Count >= targetCount)
                break;
            if (used.Add(item.Spk.SpeakerKey))
                selected.Add(item.Spk);
        }
        foreach (ScannedSpeaker spk in fallback)
        {
            if (selected.Count >= targetCount)
                break;
            if (used.Add(spk.SpeakerKey))
                selected.Add(spk);
        }

        return selected;
    }

    private static List<ScannedSpeaker> SelectSpeakers(ScannedDatasetPool pool, string corpus, int minUtts, int seed)
        => DeterministicHash.StableShuffle(
            pool.Speakers.Values.Where(s => s.Corpus == corpus && s.NormalUtterances.Count >= minUtts).OrderBy(static s => s.SpeakerKey, StringComparer.Ordinal),
            DeterministicHash.StableSeed(seed, corpus));

    private static ImpostorAsset PickImpostor(
        List<ImpostorAsset> pool,
        SpeakerOwnerEntry owner,
        bool wantSameGender,
        bool preferSameCorpus,
        Random rng)
    {
        string ownerKey = owner.CanonicalSpeakerKey;
        List<ImpostorAsset> nonOwner = pool.Where(x => !string.Equals(x.SpeakerKey, ownerKey, StringComparison.Ordinal)).ToList();
        if (nonOwner.Count == 0)
            throw new InvalidOperationException($"Impostor pool has no non-owner speaker for '{ownerKey}'.");

        IEnumerable<ImpostorAsset> filtered = nonOwner;
        if (preferSameCorpus)
        {
            List<ImpostorAsset> sameCorp = nonOwner.Where(x => string.Equals(x.Corpus, owner.Corpus, StringComparison.OrdinalIgnoreCase)).ToList();
            if (sameCorp.Count > 0)
                filtered = sameCorp;
        }
        else
        {
            List<ImpostorAsset> crossCorp = nonOwner.Where(x => !string.Equals(x.Corpus, owner.Corpus, StringComparison.OrdinalIgnoreCase)).ToList();
            if (crossCorp.Count > 0)
                filtered = crossCorp;
        }

        List<ImpostorAsset> list = filtered.ToList();
        if (wantSameGender && owner.Gender is "M" or "F")
        {
            List<ImpostorAsset> sameGender = list.Where(x => x.Gender == owner.Gender).ToList();
            if (sameGender.Count > 0)
                return sameGender[rng.Next(sameGender.Count)];
            List<ImpostorAsset> fallbackGender = nonOwner.Where(x => x.Gender == owner.Gender).ToList();
            if (fallbackGender.Count > 0)
                return fallbackGender[rng.Next(fallbackGender.Count)];
        }

        return list[rng.Next(list.Count)];
    }

    private static T Pick<T>(IReadOnlyList<T> list, Random rng) => list[rng.Next(list.Count)];

    private static RirDescriptor PickDifferentRoom(IReadOnlyList<RirDescriptor> list, string? excludeRoomId, Random rng)
    {
        if (string.IsNullOrWhiteSpace(excludeRoomId))
            return list[rng.Next(list.Count)];
        List<RirDescriptor> otherRooms = list.Where(r => !string.Equals(r.RoomId, excludeRoomId, StringComparison.OrdinalIgnoreCase)).ToList();
        if (otherRooms.Count == 0)
            throw new InvalidOperationException($"No RIR available outside room '{excludeRoomId}'.");
        return otherRooms[rng.Next(otherRooms.Count)];
    }

    private static string SanitizeId(string key) => key.Replace(':', '_').Replace('/', '_').Replace('\\', '_');

    private readonly record struct RirDescriptor(string RelPath, string RoomId, double DrrDb);

    private readonly record struct MaterializedUtteranceInfo(string RelPath, ScannedUtterance Source);

    private readonly record struct ImpostorAsset(string SpeakerKey, string Corpus, string Gender, string RelPath, bool IsShort, string? SessionId, double DurationSeconds);

    private sealed class AssetMaterializer
    {
        private readonly string _outDir;
        private readonly string _mode;
        private readonly string _ffmpegPath;
        private readonly Dictionary<string, MaterializeWorkItem> _items = new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string, string> _provenance = new(StringComparer.OrdinalIgnoreCase);
        private int _completed;

        public AssetMaterializer(string outDir, string mode, string ffmpegPath)
        {
            _outDir = outDir;
            _mode = mode;
            _ffmpegPath = ffmpegPath;
        }

        public int PendingCount => _items.Count;
        public int CompletedCount => Volatile.Read(ref _completed);
        public IReadOnlyDictionary<string, string> SourceProvenance => _provenance;

        public string AddDirectWave(string sourcePath, string relativeDest, double? maxDurationSeconds = null)
        {
            string normalized = relativeDest.Replace('\\', '/');
            if (_items.TryAdd(normalized, new MaterializeWorkItem(sourcePath, Path.Combine(_outDir, normalized), 0, -1, -1, maxDurationSeconds)))
                _provenance[normalized] = FormatProvenance(sourcePath, 0, -1, -1);
            return normalized;
        }

        public string AddUtterance(ScannedUtterance utt, string relativeDest, double? maxDurationSeconds = null)
        {
            string normalized = relativeDest.Replace('\\', '/');
            if (_items.TryAdd(normalized, new MaterializeWorkItem(utt.SourcePath, Path.Combine(_outDir, normalized), utt.StartSeconds, utt.EndSeconds, utt.ChannelIndex, maxDurationSeconds)))
                _provenance[normalized] = FormatProvenance(utt.SourcePath, utt.StartSeconds, utt.EndSeconds, utt.ChannelIndex);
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
                        double end = item.MaxDurationSeconds.HasValue
                            ? Math.Min(item.EndSeconds, item.StartSeconds + item.MaxDurationSeconds.Value)
                            : item.EndSeconds;
                        WaveAudioData sliced = WaveAudioCodec.LoadMonoSlice(item.SourcePath, item.StartSeconds, end, SampleRate, Math.Max(0, item.ChannelIndex));
                        WaveAudioCodec.WritePcm16Mono(item.DestinationPath, sliced.Samples, SampleRate);
                    }
                    else
                    {
                        WaveAudioCodec.MaterializeWaveOrTranscode(item.SourcePath, item.DestinationPath, _mode, _ffmpegPath, SampleRate, item.MaxDurationSeconds);
                    }
                }
                Interlocked.Increment(ref _completed);
            });
        }

        public Dictionary<string, string> ComputeAllPcmSha256()
        {
            var map = new ConcurrentDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            Parallel.ForEach(_items, kv =>
            {
                if (File.Exists(kv.Value.DestinationPath))
                    map[kv.Key] = DeterministicHash.ComputePcm16Sha256(kv.Value.DestinationPath);
            });
            return map.ToDictionary(static kv => kv.Key, static kv => kv.Value, StringComparer.OrdinalIgnoreCase);
        }

        public Dictionary<string, double> ComputeAllDurations()
        {
            var map = new ConcurrentDictionary<string, double>(StringComparer.OrdinalIgnoreCase);
            Parallel.ForEach(_items, kv =>
            {
                if (File.Exists(kv.Value.DestinationPath) && WaveAudioCodec.TryGetWaveInfo(kv.Value.DestinationPath, out _, out _, out double dur))
                    map[kv.Key] = dur;
            });
            return map.ToDictionary(static kv => kv.Key, static kv => kv.Value, StringComparer.OrdinalIgnoreCase);
        }

        private static string FormatProvenance(string sourcePath, double startSec, double endSec, int ch)
            => string.Create(CultureInfo.InvariantCulture, $"{Path.GetFullPath(sourcePath).Replace('\\', '/')}|s={startSec:F3}|e={endSec:F3}|ch={ch}");

        private readonly record struct MaterializeWorkItem(string SourcePath, string DestinationPath, double StartSeconds, double EndSeconds, int ChannelIndex, double? MaxDurationSeconds);
    }
}
