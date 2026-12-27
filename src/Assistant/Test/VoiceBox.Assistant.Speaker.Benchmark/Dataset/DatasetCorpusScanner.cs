using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal static class DatasetCorpusScanner
{
    private static readonly Regex RamcLineRegex = new(@"^\[([0-9.]+),([0-9.]+)\]\t([^\t]+)\t([^\t]+)\t(.*)$", RegexOptions.Compiled);
    private static readonly Regex ThreeDSpeakerFileRegex = new(@"Device(\d+)_Distance(\d+)_Dialect(\d+)", RegexOptions.Compiled | RegexOptions.IgnoreCase);
    private static readonly HashSet<string> CnCelebExcludedGenres = new(StringComparer.OrdinalIgnoreCase)
    {
        "singing",
        "advertisement",
    };

    private static readonly string[] DedicatedButTestRooms =
    [
        "VUT_FIT_Q301",
        "VUT_FIT_E112",
        "Hotel_SkalskyDvur_ConferenceRoom2",
    ];

    public static ScannedDatasetPool Scan(SpeakerBenchmarkOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        string spkRoot = Path.GetFullPath(options.SpeakerDatasetsRoot);
        string kwsRoot = Path.GetFullPath(options.KwsDatasetsRoot);

        var speakers = new Dictionary<string, ScannedSpeaker>(StringComparer.Ordinal);
        ScanCnCeleb1Eval(spkRoot, speakers);
        List<string> excludedRamcSessions = ScanRamcTestComponents(spkRoot, speakers);
        ScanAishell1Test(kwsRoot, speakers);
        ScanAishell3TestOnly(kwsRoot, speakers);
        ScanThchs30Test(kwsRoot, speakers);
        ScanMobvoiPTest(kwsRoot, speakers);
        Scan3DSpeakerTest(spkRoot, speakers);
        List<string> excludedAliSessions = ScanAliMeetingTest(spkRoot, speakers, out List<ScannedMeetingOverlapSegment> aliMultiOverlap);
        if (!string.IsNullOrWhiteSpace(options.CustomRealRoot) && Directory.Exists(options.CustomRealRoot))
            ScanCustomReal(options.CustomRealRoot, speakers);

        List<string> butTestRirs = ScanButTestRirs(spkRoot, out List<string> butRoomsUsed);
        List<string> dnsTestRirs = ScanHashedBucketWavs(Path.Combine(kwsRoot, "ICASSP_2021_DNS_Challenge", "datasets", "datasets", "impulse_responses", "SLR26"), kwsRoot, modulo: 20, bucket: 0, limit: 180);
        List<string> dnsTestNoises = ScanHashedBucketWavs(Path.Combine(kwsRoot, "ICASSP_2021_DNS_Challenge", "datasets", "datasets", "noise"), kwsRoot, modulo: 20, bucket: 0, limit: 160);
        List<string> musanNoises = ScanHashedBucketWavs(Path.Combine(kwsRoot, "musan", "noise"), kwsRoot, modulo: 20, bucket: 0, limit: 60);
        List<string> musanMusic = ScanHashedBucketWavs(Path.Combine(kwsRoot, "musan", "music"), kwsRoot, modulo: 20, bucket: 0, limit: 60);
        List<string> wenetFarEnd = ScanWenetSpeechTestBucket(spkRoot, modulo: 20, bucket: 0, limit: 350);
        List<ScannedRealEchoPair> aecRealEcho = ScanAecChallengeRealEcho(spkRoot, limit: 320);

        return new ScannedDatasetPool(
            speakers,
            butTestRirs,
            butRoomsUsed,
            dnsTestRirs,
            dnsTestNoises,
            musanNoises,
            musanMusic,
            wenetFarEnd,
            aecRealEcho,
            excludedRamcSessions,
            excludedAliSessions,
            aliMultiOverlap);
    }

    private static void ScanCnCeleb1Eval(string spkRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string cn1 = Path.Combine(spkRoot, "cn-celeb2_v2", "cn-celeb_v2", "CN-Celeb_flac");
        string devLst = Path.Combine(cn1, "dev", "dev.lst");
        string dataDir = Path.Combine(cn1, "data");
        if (!File.Exists(devLst) || !Directory.Exists(dataDir))
            return;

        HashSet<string> devIds = File.ReadAllLines(devLst)
            .Select(static l => l.Trim())
            .Where(static l => l.Length > 0)
            .ToHashSet(StringComparer.Ordinal);

        foreach (string spkDir in Directory.EnumerateDirectories(dataDir).OrderBy(static d => d, StringComparer.Ordinal))
        {
            string rawId = Path.GetFileName(spkDir);
            if (devIds.Contains(rawId))
                continue;

            var utts = new List<ScannedUtterance>();
            foreach (string file in Directory.EnumerateFiles(spkDir, "*.flac").OrderBy(static f => f, StringComparer.Ordinal))
            {
                string stem = Path.GetFileNameWithoutExtension(file);
                int dash = stem.IndexOf('-');
                string genre = dash > 0 ? stem[..dash].ToLowerInvariant() : "unknown";
                if (CnCelebExcludedGenres.Contains(genre))
                    continue;
                utts.Add(new ScannedUtterance($"cnceleb1:{rawId}:{stem}", file, 0, -1, 0, Genre: genre));
            }

            if (utts.Count < 10)
                continue;
            string key = $"cnceleb1:{rawId}";
            speakers[key] = new ScannedSpeaker(key, "cnceleb1", rawId, "U", utts, [], [], []);
        }
    }

    private static List<string> ScanRamcTestComponents(string spkRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string ramcRoot = Path.Combine(spkRoot, "MagicData-RAMC", "MDT2021S003");
        string txtDir = Path.Combine(ramcRoot, "TXT");
        string wavDir = Path.Combine(ramcRoot, "WAV");
        if (!Directory.Exists(txtDir) || !Directory.Exists(wavDir))
            return [];

        var spkGender = new Dictionary<string, string>(StringComparer.Ordinal);
        string spkInfoPath = Path.Combine(ramcRoot, "SPKINFO.txt");
        if (File.Exists(spkInfoPath))
        {
            foreach (string line in File.ReadAllLines(spkInfoPath).Skip(1))
            {
                string[] parts = line.Split('\t');
                if (parts.Length >= 3)
                    spkGender[parts[1].Trim()] = ParseGender(parts[2]);
            }
        }

        var sessions = new List<(string SessionId, string WavPath, List<(double Start, double End, string Spk, string Text)> Turns)>();
        var adj = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        var spkSessions = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);

        foreach (string txtPath in Directory.EnumerateFiles(txtDir, "*.txt").OrderBy(static p => p, StringComparer.Ordinal))
        {
            string sessId = Path.GetFileNameWithoutExtension(txtPath);
            string wavPath = Path.Combine(wavDir, $"{sessId}.wav");
            if (!File.Exists(wavPath))
                continue;

            var turns = new List<(double Start, double End, string Spk, string Text)>();
            var sessSpks = new HashSet<string>(StringComparer.Ordinal);
            foreach (string rawLine in File.ReadAllLines(txtPath))
            {
                Match m = RamcLineRegex.Match(rawLine.Trim());
                if (!m.Success)
                    continue;
                if (!double.TryParse(m.Groups[1].Value, CultureInfo.InvariantCulture, out double s) ||
                    !double.TryParse(m.Groups[2].Value, CultureInfo.InvariantCulture, out double e) ||
                    e <= s)
                {
                    continue;
                }
                string spk = m.Groups[3].Value.Trim();
                string meta = m.Groups[4].Value.Trim();
                string text = m.Groups[5].Value.Trim();
                if (!spk.StartsWith('G'))
                    continue;
                turns.Add((s, e, spk, text));
                if (spk == "G00000000")
                    continue;
                if (!spkGender.ContainsKey(spk))
                    spkGender[spk] = ParseGender(meta.Split(',')[0]);
                sessSpks.Add(spk);
                if (!spkSessions.TryGetValue(spk, out HashSet<string>? set))
                    spkSessions[spk] = set = new HashSet<string>(StringComparer.Ordinal);
                set.Add(sessId);
            }

            if (turns.Count == 0)
                continue;
            foreach (string a in sessSpks)
            {
                if (!adj.TryGetValue(a, out HashSet<string>? nbs))
                    adj[a] = nbs = new HashSet<string>(StringComparer.Ordinal);
                foreach (string b in sessSpks)
                {
                    if (a != b)
                        nbs.Add(b);
                }
            }
            turns.Sort(static (x, y) => x.Start != y.Start ? x.Start.CompareTo(y.Start) : x.End.CompareTo(y.End));
            sessions.Add((sessId, wavPath, turns));
        }

        // Partition strictly by speaker-session connected components so 0 speaker & 0 session overlap with training.
        var visited = new HashSet<string>(StringComparer.Ordinal);
        var testSpeakers = new HashSet<string>(StringComparer.Ordinal);
        foreach (string spk in spkSessions.Keys.OrderBy(static k => k, StringComparer.Ordinal))
        {
            if (!visited.Add(spk))
                continue;
            var comp = new List<string>();
            var stack = new Stack<string>();
            stack.Push(spk);
            while (stack.Count > 0)
            {
                string cur = stack.Pop();
                comp.Add(cur);
                if (adj.TryGetValue(cur, out HashSet<string>? nbs))
                {
                    foreach (string nb in nbs.OrderBy(static k => k, StringComparer.Ordinal))
                    {
                        if (visited.Add(nb))
                            stack.Push(nb);
                    }
                }
            }
            comp.Sort(StringComparer.Ordinal);
            double h = DeterministicHash.StableUnitFloat($"ramc_bench_comp:{comp[0]}");
            // Reserve ~16% of connected components (~100 speakers / ~50 sessions) exclusively for benchmark test.
            if (h < 0.16)
            {
                foreach (string member in comp)
                    testSpeakers.Add(member);
            }
        }

        var normalBySpk = new Dictionary<string, List<ScannedUtterance>>(StringComparer.Ordinal);
        var shortBySpk = new Dictionary<string, List<ScannedUtterance>>(StringComparer.Ordinal);
        var usedTestSessions = new HashSet<string>(StringComparer.Ordinal);

        foreach ((string sessId, string wavPath, List<(double Start, double End, string Spk, string Text)> turns) in sessions)
        {
            bool sessionHasTestSpk = false;
            for (int i = 0; i < turns.Count; i++)
            {
                (double s, double e, string spk, string text) = turns[i];
                if (spk == "G00000000" || !testSpeakers.Contains(spk))
                    continue;
                sessionHasTestSpk = true;
                double dur = e - s;
                if (text.Contains("[+]", StringComparison.Ordinal) || text.Contains("[*]", StringComparison.Ordinal) ||
                    text is "" or "[ENS]" or "[SONANT]" or "[MUSIC]" or "[LAUGHTER]")
                {
                    continue;
                }

                bool overlaps = false;
                for (int j = Math.Max(0, i - 10); j < Math.Min(turns.Count, i + 11); j++)
                {
                    if (j == i)
                        continue;
                    if (turns[j].Start < e && turns[j].End > s)
                    {
                        overlaps = true;
                        break;
                    }
                }
                if (overlaps)
                    continue;

                var utt = new ScannedUtterance($"magicdata_ramc:{sessId}:{i:D4}", wavPath, s, e, dur, ChannelIndex: 0, Genre: "dialog", SessionId: sessId);
                if (dur is >= 0.25 and <= 0.80)
                {
                    if (!shortBySpk.TryGetValue(spk, out List<ScannedUtterance>? list))
                        shortBySpk[spk] = list = [];
                    list.Add(utt);
                }
                else if (dur is >= 1.20 and <= 4.80)
                {
                    if (!normalBySpk.TryGetValue(spk, out List<ScannedUtterance>? list))
                        normalBySpk[spk] = list = [];
                    list.Add(utt);
                }
            }
            if (sessionHasTestSpk)
                usedTestSessions.Add(sessId);
        }

        foreach (string spk in testSpeakers.OrderBy(static k => k, StringComparer.Ordinal))
        {
            List<ScannedUtterance> normals = normalBySpk.GetValueOrDefault(spk) ?? [];
            List<ScannedUtterance> shorts = shortBySpk.GetValueOrDefault(spk) ?? [];
            if (normals.Count < 10)
                continue;
            // Canonical speaker key matches "{Corpus}:{RawSpeakerId}" unconditionally.
            string key = $"magicdata_ramc:{spk}";
            List<string> partners = adj.TryGetValue(spk, out HashSet<string>? nbs)
                ? nbs.Where(nb => testSpeakers.Contains(nb) && (normalBySpk.GetValueOrDefault(nb)?.Count ?? 0) >= 10)
                    .Select(static nb => $"magicdata_ramc:{nb}")
                    .OrderBy(static p => p, StringComparer.Ordinal)
                    .ToList()
                : [];
            List<string> spkSess = spkSessions.TryGetValue(spk, out HashSet<string>? ss) ? ss.OrderBy(static x => x, StringComparer.Ordinal).ToList() : [];
            speakers[key] = new ScannedSpeaker(key, "magicdata_ramc", spk, spkGender.GetValueOrDefault(spk, "U"), normals, shorts, partners, spkSess);
        }

        return usedTestSessions.OrderBy(static s => s, StringComparer.Ordinal).ToList();
    }

    private static void ScanAishell1Test(string kwsRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string testDir = Path.Combine(kwsRoot, "speech_asr_aishell1_trainsets", "speech_asr_aishell_testsets", "wav", "test");
        if (!Directory.Exists(testDir))
            return;

        foreach (string spkDir in Directory.EnumerateDirectories(testDir).OrderBy(static d => d, StringComparer.Ordinal))
        {
            string rawId = Path.GetFileName(spkDir);
            var utts = Directory.EnumerateFiles(spkDir, "*.wav")
                .OrderBy(static f => f, StringComparer.Ordinal)
                .Select(f => new ScannedUtterance($"aishell1:{rawId}:{Path.GetFileNameWithoutExtension(f)}", f, 0, -1, 0, Genre: "read"))
                .ToList();
            if (utts.Count < 10)
                continue;
            string key = $"aishell1:{rawId}";
            speakers[key] = new ScannedSpeaker(key, "aishell1", rawId, "U", utts, [], [], []);
        }
    }

    private static void ScanAishell3TestOnly(string kwsRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string baseDir = Path.Combine(kwsRoot, "aishell3_16k");
        string trainWav = Path.Combine(baseDir, "train", "wav");
        string testWav = Path.Combine(baseDir, "test", "wav");
        if (!Directory.Exists(testWav))
            return;

        HashSet<string> trainSpks = Directory.Exists(trainWav)
            ? Directory.EnumerateDirectories(trainWav).Select(static d => Path.GetFileName(d)).ToHashSet(StringComparer.Ordinal)
            : [];

        var spkGender = new Dictionary<string, string>(StringComparer.Ordinal);
        string spkInfo = Path.Combine(baseDir, "spk-info.txt");
        if (File.Exists(spkInfo))
        {
            foreach (string rawLine in File.ReadAllLines(spkInfo))
            {
                string line = rawLine.Trim();
                if (line.Length == 0 || line.StartsWith('#'))
                    continue;
                string[] parts = line.Split('\t');
                if (parts.Length >= 3)
                    spkGender[parts[0].Trim()] = ParseGender(parts[2]);
            }
        }

        foreach (string spkDir in Directory.EnumerateDirectories(testWav).OrderBy(static d => d, StringComparer.Ordinal))
        {
            string rawId = Path.GetFileName(spkDir);
            if (trainSpks.Contains(rawId))
                continue; // Strictly exclude the 170 speakers that overlap AISHELL-3 train/test.

            var utts = Directory.EnumerateFiles(spkDir, "*.wav")
                .OrderBy(static f => f, StringComparer.Ordinal)
                .Select(f => new ScannedUtterance($"aishell3:{rawId}:{Path.GetFileNameWithoutExtension(f)}", f, 0, -1, 0, Genre: "read"))
                .ToList();
            if (utts.Count < 10)
                continue;
            string key = $"aishell3:{rawId}";
            speakers[key] = new ScannedSpeaker(key, "aishell3", rawId, spkGender.GetValueOrDefault(rawId, "U"), utts, [], [], []);
        }
    }

    private static void ScanThchs30Test(string kwsRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string baseDir = Path.Combine(kwsRoot, "THCHS30_2015", "data_thchs30");
        string testDir = Path.Combine(baseDir, "test");
        if (!Directory.Exists(testDir))
            return;

        var trainDevSpks = new HashSet<string>(StringComparer.Ordinal);
        foreach (string sub in new[] { "train", "dev" })
        {
            string subDir = Path.Combine(baseDir, sub);
            if (!Directory.Exists(subDir))
                continue;
            foreach (string f in Directory.EnumerateFiles(subDir, "*.wav"))
                trainDevSpks.Add(Path.GetFileNameWithoutExtension(f).Split('_')[0]);
        }

        var bySpk = new Dictionary<string, List<ScannedUtterance>>(StringComparer.Ordinal);
        foreach (string f in Directory.EnumerateFiles(testDir, "*.wav").OrderBy(static p => p, StringComparer.Ordinal))
        {
            string stem = Path.GetFileNameWithoutExtension(f);
            string rawId = stem.Split('_')[0];
            if (trainDevSpks.Contains(rawId))
                continue;
            if (!bySpk.TryGetValue(rawId, out List<ScannedUtterance>? list))
                bySpk[rawId] = list = [];
            list.Add(new ScannedUtterance($"thchs30:{rawId}:{stem}", f, 0, -1, 0, Genre: "read"));
        }

        foreach ((string rawId, List<ScannedUtterance> utts) in bySpk.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            if (utts.Count < 10)
                continue;
            string key = $"thchs30:{rawId}";
            speakers[key] = new ScannedSpeaker(key, "thchs30", rawId, "U", utts, [], [], []);
        }
    }

    private static void ScanMobvoiPTest(string kwsRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string baseDir = Path.Combine(kwsRoot, "mobvoi_hotword_dataset");
        string audioDir = Path.Combine(baseDir, "mobvoi_hotword_dataset");
        string pTestJson = Path.Combine(baseDir, "mobvoi_hotword_dataset_resources", "p_test.json");
        if (!File.Exists(pTestJson) || !Directory.Exists(audioDir))
            return;

        using var doc = JsonDocument.Parse(File.ReadAllText(pTestJson));
        var bySpk = new Dictionary<string, (string Gender, List<ScannedUtterance> Utts)>(StringComparer.Ordinal);
        foreach (JsonElement item in doc.RootElement.EnumerateArray())
        {
            string? spk = item.TryGetProperty("speaker_id", out JsonElement sEl) ? sEl.GetString() : null;
            string? uttId = item.TryGetProperty("utt_id", out JsonElement uEl) ? uEl.GetString() : null;
            if (string.IsNullOrWhiteSpace(spk) || string.IsNullOrWhiteSpace(uttId))
                continue;
            string wavPath = Path.Combine(audioDir, $"{uttId}.wav");
            if (!File.Exists(wavPath))
                continue;

            string gender = ParseGender(item.TryGetProperty("gender", out JsonElement gEl) ? gEl.GetString() : null);
            string? distance = item.TryGetProperty("distance", out JsonElement dEl) ? dEl.GetString() : null;
            string? noiseType = item.TryGetProperty("noise_type", out JsonElement ntEl) ? ntEl.GetString() : null;
            string? noiseVol = item.TryGetProperty("noise_volume", out JsonElement nvEl) ? nvEl.GetString() : null;
            int? kwId = item.TryGetProperty("keyword_id", out JsonElement kwEl) && kwEl.TryGetInt32(out int kw) ? kw : null;

            if (!bySpk.TryGetValue(spk, out var bucket))
                bySpk[spk] = bucket = (gender, []);
            bucket.Utts.Add(new ScannedUtterance(
                $"mobvoi:{spk}:{uttId}",
                wavPath,
                0,
                -1,
                0,
                Genre: "wakeup",
                Distance: distance,
                NoiseType: noiseType,
                NoiseVolume: noiseVol,
                KeywordId: kwId));
        }

        foreach ((string rawId, (string gender, List<ScannedUtterance> utts)) in bySpk.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            if (utts.Count < 15)
                continue;
            string key = $"mobvoi_ptest:{rawId}";
            speakers[key] = new ScannedSpeaker(key, "mobvoi_ptest", rawId, gender, utts, [], [], []);
        }
    }

    private static void Scan3DSpeakerTest(string spkRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        string testDir = Path.Combine(spkRoot, "3dspeaker", "test");
        if (!Directory.Exists(testDir))
            return;

        foreach (string spkDir in Directory.EnumerateDirectories(testDir).OrderBy(static d => d, StringComparer.Ordinal))
        {
            string rawId = Path.GetFileName(spkDir);
            var utts = new List<ScannedUtterance>();
            foreach (string file in Directory.EnumerateFiles(spkDir, "*.wav").OrderBy(static f => f, StringComparer.Ordinal))
            {
                string stem = Path.GetFileNameWithoutExtension(file);
                Match m = ThreeDSpeakerFileRegex.Match(stem);
                string? dev = m.Success ? $"Device{m.Groups[1].Value}" : null;
                string? dist = m.Success ? $"Distance{m.Groups[2].Value}" : null;
                string? dial = m.Success ? $"Dialect{m.Groups[3].Value}" : null;
                utts.Add(new ScannedUtterance($"3dspeaker_test:{rawId}:{stem}", file, 0, -1, 0, Genre: "multi_device", Device: dev, Distance: dist, Dialect: dial));
            }
            if (utts.Count < 10)
                continue;
            string key = $"3dspeaker_test:{rawId}";
            speakers[key] = new ScannedSpeaker(key, "3dspeaker_test", rawId, "U", utts, [], [], []);
        }
    }

    private static List<string> ScanAliMeetingTest(string spkRoot, Dictionary<string, ScannedSpeaker> speakers, out List<ScannedMeetingOverlapSegment> multiOverlapSegments)
    {
        multiOverlapSegments = [];
        string aliRoot = Path.Combine(spkRoot, "AliMeeting", "Test_Ali");
        string farAudDir = Path.Combine(aliRoot, "Test_Ali_far", "audio_dir");
        string farTgDir = Path.Combine(aliRoot, "Test_Ali_far", "textgrid_dir");
        string nearAudDir = Path.Combine(aliRoot, "Test_Ali_near", "audio_dir");
        if (!Directory.Exists(farAudDir) || !Directory.Exists(farTgDir) || !Directory.Exists(nearAudDir))
            return [];

        var usedSessions = new List<string>();
        foreach (string tgPath in Directory.EnumerateFiles(farTgDir, "*.TextGrid").OrderBy(static p => p, StringComparer.Ordinal))
        {
            string sessionPrefix = Path.GetFileNameWithoutExtension(tgPath); // e.g. R8002_M8002
            string? farWav = Directory.EnumerateFiles(farAudDir, $"{sessionPrefix}*.wav").OrderBy(static p => p, StringComparer.Ordinal).FirstOrDefault();
            if (farWav is null)
                continue;

            Dictionary<string, List<(double Start, double End, string Text)>> tiers = ParseTextGridTiers(tgPath);
            if (tiers.Count < 2)
                continue;
            usedSessions.Add(sessionPrefix);

            // Build all intervals across participants for overlap classification.
            var allTurns = new List<(string Spk, double Start, double End)>();
            foreach ((string tierSpk, List<(double Start, double End, string Text)> list) in tiers)
            {
                foreach ((double s, double e, _) in list)
                    allTurns.Add((tierSpk, s, e));
            }

            List<string> sessionSpkKeys = [];
            var pendingSpks = new Dictionary<string, (List<ScannedUtterance> NearEnroll, List<ScannedUtterance> FarClean, List<ScannedUtterance> FarOverlap)>(StringComparer.Ordinal);

            foreach ((string tierSpk, List<(double Start, double End, string Text)> list) in tiers.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
            {
                string nearWav = Path.Combine(nearAudDir, $"{sessionPrefix}_{tierSpk}.wav");
                if (!File.Exists(nearWav))
                    continue;

                var nearEnroll = new List<ScannedUtterance>();
                var farClean = new List<ScannedUtterance>();
                var farOverlap = new List<ScannedUtterance>();

                for (int i = 0; i < list.Count; i++)
                {
                    (double s, double e, string text) = list[i];
                    double dur = e - s;
                    if (dur < 1.3 || string.IsNullOrWhiteSpace(text))
                        continue;
                    double clippedEnd = Math.Min(e, s + 4.5);
                    double clippedDur = clippedEnd - s;

                    double overlapDur = 0;
                    string? partner = null;
                    for (int j = 0; j < allTurns.Count; j++)
                    {
                        if (allTurns[j].Spk == tierSpk)
                            continue;
                        double ovStart = Math.Max(s, allTurns[j].Start);
                        double ovEnd = Math.Min(clippedEnd, allTurns[j].End);
                        if (ovEnd > ovStart)
                        {
                            overlapDur += ovEnd - ovStart;
                            partner ??= $"alimeeting_test:{sessionPrefix}_{allTurns[j].Spk}";
                        }
                    }

                    if (overlapDur <= 0.05)
                    {
                        // Early half of meeting -> near-field enroll pool; later half -> far-field clean test pool (strictly disjoint times).
                        if (nearEnroll.Count < 10)
                        {
                            nearEnroll.Add(new ScannedUtterance(
                                $"alimeeting_test:{sessionPrefix}:{tierSpk}:near:{i:D4}",
                                nearWav,
                                s,
                                clippedEnd,
                                clippedDur,
                                ChannelIndex: 0,
                                Genre: "meeting_near",
                                SessionId: sessionPrefix));
                        }
                        else if (farClean.Count < 12)
                        {
                            farClean.Add(new ScannedUtterance(
                                $"alimeeting_test:{sessionPrefix}:{tierSpk}:far_clean:{i:D4}",
                                farWav,
                                s,
                                clippedEnd,
                                clippedDur,
                                ChannelIndex: 0,
                                Genre: "meeting_far_clean",
                                SessionId: sessionPrefix));
                        }
                    }
                    else if (overlapDur >= 0.40 && overlapDur <= clippedDur * 0.75 && farOverlap.Count < 10)
                    {
                        farOverlap.Add(new ScannedUtterance(
                            $"alimeeting_test:{sessionPrefix}:{tierSpk}:far_overlap:{i:D4}",
                            farWav,
                            s,
                            clippedEnd,
                            clippedDur,
                            ChannelIndex: 0,
                            Genre: "meeting_far_overlap",
                            SessionId: sessionPrefix,
                            IsOverlap: true,
                            OverlapPartnerSpeakerId: partner));
                        var participants = new HashSet<string>(StringComparer.Ordinal) { $"alimeeting_test:{sessionPrefix}_{tierSpk}" };
                        for (int j = 0; j < allTurns.Count; j++)
                        {
                            if (allTurns[j].Start < clippedEnd && allTurns[j].End > s)
                                participants.Add($"alimeeting_test:{sessionPrefix}_{allTurns[j].Spk}");
                        }
                        if (participants.Count >= 2 && multiOverlapSegments.Count < 400)
                        {
                            multiOverlapSegments.Add(new ScannedMeetingOverlapSegment(
                                $"ali_ov:{sessionPrefix}:{tierSpk}:{i:D4}",
                                sessionPrefix,
                                farWav,
                                s,
                                clippedEnd,
                                participants.OrderBy(static x => x, StringComparer.Ordinal).ToList()));
                        }
                    }
                }

                if (nearEnroll.Count >= 5 && (farClean.Count >= 2 || farOverlap.Count >= 2))
                {
                    string rawSpk = $"{sessionPrefix}_{tierSpk}";
                    string key = $"alimeeting_test:{rawSpk}";
                    sessionSpkKeys.Add(key);
                    pendingSpks[key] = (nearEnroll, farClean, farOverlap);
                }
            }

            foreach ((string key, var parts) in pendingSpks)
            {
                var combined = new List<ScannedUtterance>(parts.NearEnroll.Count + parts.FarClean.Count + parts.FarOverlap.Count);
                combined.AddRange(parts.NearEnroll);
                combined.AddRange(parts.FarClean);
                combined.AddRange(parts.FarOverlap);
                List<string> partners = sessionSpkKeys.Where(k => k != key).ToList();
                string rawSpk = key["alimeeting_test:".Length..];
                speakers[key] = new ScannedSpeaker(key, "alimeeting_test", rawSpk, "U", combined, [], partners, [sessionPrefix]);
            }
        }

        return usedSessions;
    }

    private static void ScanCustomReal(string customRoot, Dictionary<string, ScannedSpeaker> speakers)
    {
        foreach (string ownerDir in Directory.EnumerateDirectories(customRoot).OrderBy(static d => d, StringComparer.Ordinal))
        {
            string rawId = Path.GetFileName(ownerDir);
            var utts = new List<ScannedUtterance>();
            foreach (string role in new[] { "enroll", "positive", "negative" })
            {
                string roleDir = Path.Combine(ownerDir, role);
                if (!Directory.Exists(roleDir))
                    continue;
                foreach (string f in Directory.EnumerateFiles(roleDir, "*.wav").OrderBy(static p => p, StringComparer.Ordinal))
                {
                    utts.Add(new ScannedUtterance($"custom_real:{rawId}:{role}:{Path.GetFileNameWithoutExtension(f)}", f, 0, -1, 0, Genre: role));
                }
            }
            if (utts.Count > 0)
            {
                string key = $"custom_real:{rawId}";
                speakers[key] = new ScannedSpeaker(key, "custom_real", rawId, "U", utts, [], [], []);
            }
        }
    }

    public static string ExtractPhysicalRoomId(string fullRirPath, string spkRoot, string kwsRoot)
    {
        string normalized = Path.GetFullPath(fullRirPath).Replace('\\', '/');
        string butRoot = Path.GetFullPath(Path.Combine(spkRoot, "BUT_ReverbDB_rel_19_06_RIR-Only")).Replace('\\', '/').TrimEnd('/') + "/";
        if (normalized.StartsWith(butRoot, StringComparison.OrdinalIgnoreCase))
        {
            string rel = normalized[butRoot.Length..];
            int slash = rel.IndexOf('/');
            string room = slash > 0 ? rel[..slash] : rel;
            return $"but:{room}";
        }

        string dnsRoot = Path.GetFullPath(Path.Combine(kwsRoot, "ICASSP_2021_DNS_Challenge")).Replace('\\', '/').TrimEnd('/') + "/";
        if (normalized.StartsWith(dnsRoot, StringComparison.OrdinalIgnoreCase))
        {
            string rel = normalized[dnsRoot.Length..];
            string? dir = Path.GetDirectoryName(rel)?.Replace('\\', '/');
            string roomFolder = string.IsNullOrWhiteSpace(dir) ? Path.GetFileNameWithoutExtension(rel) : dir;
            return $"dns:{roomFolder}";
        }

        return $"room:{Path.GetFileNameWithoutExtension(fullRirPath)}";
    }

    private static List<string> ScanButTestRirs(string spkRoot, out List<string> roomsUsed)
    {
        roomsUsed = [];
        string butRoot = Path.Combine(spkRoot, "BUT_ReverbDB_rel_19_06_RIR-Only");
        if (!Directory.Exists(butRoot))
            return [];

        var rirs = new List<string>();
        foreach (string room in DedicatedButTestRooms)
        {
            string roomDir = Path.Combine(butRoot, room);
            if (!Directory.Exists(roomDir))
                continue;
            List<string> roomRirs = Directory.EnumerateFiles(roomDir, "*.wav", SearchOption.AllDirectories)
                .Where(static p =>
                    string.Equals(Path.GetFileName(Path.GetDirectoryName(p)), "RIR", StringComparison.OrdinalIgnoreCase)
                    && !Path.GetFileName(p).Contains("silence", StringComparison.OrdinalIgnoreCase)
                    && WaveAudioCodec.TryGetWaveInfo(p, out _, out _, out double dur)
                    && dur is >= 0.05 and <= 3.5)
                .OrderBy(static p => p, StringComparer.Ordinal)
                .ToList();
            if (roomRirs.Count > 0)
            {
                roomsUsed.Add(room);
                // Deterministic cap per room so we get broad geometric coverage without bloating asset disk space.
                List<string> sampled = DeterministicHash.StableShuffle(roomRirs, DeterministicHash.StableSeed(20261226, room)).Take(60).ToList();
                rirs.AddRange(sampled);
            }
        }
        return rirs;
    }

    private static List<string> ScanHashedBucketWavs(string rootDir, string relativeBase, int modulo, int bucket, int limit)
    {
        if (!Directory.Exists(rootDir))
            return [];

        var candidates = new List<string>();
        foreach (string path in Directory.EnumerateFiles(rootDir, "*.wav", SearchOption.AllDirectories).OrderBy(static p => p, StringComparer.Ordinal))
        {
            string rel = Path.GetRelativePath(relativeBase, path).Replace('\\', '/').ToLowerInvariant();
            if (DeterministicHash.StableBucket(rel, modulo) == bucket)
                candidates.Add(path);
        }

        return DeterministicHash.StableShuffle(candidates, DeterministicHash.StableSeed(20261226, rootDir)).Take(limit).ToList();
    }

    private static List<string> ScanWenetSpeechTestBucket(string spkRoot, int modulo, int bucket, int limit)
    {
        string wenetRoot = Path.Combine(spkRoot, "WenetSpeech4TTS");
        if (!Directory.Exists(wenetRoot))
            return [];

        var candidates = new List<string>();
        foreach (string sub in new[] { "Premium", "Standard" })
        {
            string subDir = Path.Combine(wenetRoot, sub);
            if (!Directory.Exists(subDir))
                continue;
            foreach (string path in Directory.EnumerateFiles(subDir, "*.wav", SearchOption.AllDirectories))
            {
                string fn = Path.GetFileName(path);
                string showId = fn.Split('_')[0];
                // Hash by show/program ID so entire episodes stay strictly disjoint between benchmark and training.
                if (DeterministicHash.StableBucket($"wenet_show:{showId}", modulo) == bucket)
                    candidates.Add(path);
            }
        }

        candidates.Sort(StringComparer.Ordinal);
        return DeterministicHash.StableShuffle(candidates, DeterministicHash.StableSeed(20261226, "wenet_farend")).Take(limit).ToList();
    }

    private static List<ScannedRealEchoPair> ScanAecChallengeRealEcho(string spkRoot, int limit)
    {
        string aecRoot = Path.Combine(spkRoot, "AEC-Challenge", "datasets");
        if (!Directory.Exists(aecRoot))
            return [];

        var pairs = new List<ScannedRealEchoPair>();
        string[] dedicatedSubSets = ["test_set_icassp2022", "blind_test_set_icassp2022", "blind_test_set_icassp2023", "blind_test_set", "test_set"];
        foreach (string sub in dedicatedSubSets)
        {
            string subDir = Path.Combine(aecRoot, sub);
            if (!Directory.Exists(subDir))
                continue;
            CollectAecFarendPairs(subDir, sub, useTestBucket: false, pairs);
        }

        // If dedicated blind/test subsets are absent, carve a deterministic 10% session-disjoint test bucket from datasets/real.
        if (pairs.Count < limit)
        {
            string realDir = Path.Combine(aecRoot, "real");
            if (Directory.Exists(realDir))
                CollectAecFarendPairs(realDir, "real", useTestBucket: true, pairs);
        }

        return DeterministicHash.StableShuffle(pairs, DeterministicHash.StableSeed(20261226, "aec_real_echo")).Take(limit).ToList();
    }

    private static void CollectAecFarendPairs(string subDir, string subName, bool useTestBucket, List<ScannedRealEchoPair> pairs)
    {
        foreach (string micPath in Directory.EnumerateFiles(subDir, "*_mic.wav", SearchOption.AllDirectories).OrderBy(static p => p, StringComparer.Ordinal))
        {
            string lower = Path.GetFileName(micPath).ToLowerInvariant();
            if (!lower.Contains("farend", StringComparison.Ordinal) && !lower.Contains("fst", StringComparison.Ordinal))
                continue;
            string lpbPath = micPath[..^"_mic.wav".Length] + "_lpb.wav";
            if (!File.Exists(lpbPath))
                continue;

            string stem = Path.GetFileNameWithoutExtension(micPath)[..^4];
            if (useTestBucket)
            {
                int sep = stem.IndexOf("_farend", StringComparison.OrdinalIgnoreCase);
                string sessionId = sep > 0 ? stem[..sep] : stem;
                if (DeterministicHash.StableBucket($"aec_real_session:{sessionId}", 10) != 9)
                    continue;
            }

            if (!WaveAudioCodec.TryGetWaveInfo(micPath, out _, out _, out double dur) || dur < 3.0)
                continue;
            pairs.Add(new ScannedRealEchoPair($"{subName}:{stem}", subName, micPath, lpbPath, dur));
        }
    }

    private static Dictionary<string, List<(double Start, double End, string Text)>> ParseTextGridTiers(string path)
    {
        var result = new Dictionary<string, List<(double Start, double End, string Text)>>(StringComparer.Ordinal);
        string? currentTier = null;
        double xmin = -1;
        double xmax = -1;

        foreach (string raw in File.ReadAllLines(path))
        {
            string line = raw.Trim();
            if (line.StartsWith("name =", StringComparison.Ordinal))
            {
                string tierName = ExtractQuoted(line);
                if (!string.IsNullOrWhiteSpace(tierName))
                {
                    currentTier = tierName;
                    if (!result.ContainsKey(currentTier))
                        result[currentTier] = [];
                }
            }
            else if (line.StartsWith("xmin =", StringComparison.Ordinal))
            {
                _ = double.TryParse(line["xmin =".Length..].Trim(), CultureInfo.InvariantCulture, out xmin);
            }
            else if (line.StartsWith("xmax =", StringComparison.Ordinal))
            {
                _ = double.TryParse(line["xmax =".Length..].Trim(), CultureInfo.InvariantCulture, out xmax);
            }
            else if (line.StartsWith("text =", StringComparison.Ordinal) && currentTier is not null && xmin >= 0 && xmax > xmin)
            {
                string text = ExtractQuoted(line);
                if (!string.IsNullOrWhiteSpace(text))
                    result[currentTier].Add((xmin, xmax, text));
                xmin = -1;
                xmax = -1;
            }
        }

        return result;
    }

    private static string ExtractQuoted(string line)
    {
        int first = line.IndexOf('"');
        if (first < 0)
            return string.Empty;
        int last = line.LastIndexOf('"');
        return last > first ? line[(first + 1)..last].Trim() : string.Empty;
    }

    private static string ParseGender(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return "U";
        string s = raw.Trim().ToLowerInvariant();
        if (s is "m" or "male" or "男" || s.StartsWith("男", StringComparison.Ordinal))
            return "M";
        if (s is "f" or "female" or "女" || s.StartsWith("女", StringComparison.Ordinal))
            return "F";
        return "U";
    }
}
