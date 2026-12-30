using VoiceAssistantDemo.ConsoleUI;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.SpeakerEnrollment;

namespace VoiceAssistantDemo.Presentation;

/// <summary>多用户声纹注册的进度展示、用户管理菜单、段间按键确认引导、后台 TTS 预热与按句重试交互。</summary>
internal sealed class SpeakerEnrollmentConsoleInteraction : ISpeakerEnrollmentPacer
{
    private static readonly string[] EnrollmentSentences =
    [
        "清晨的阳光照进窗台，我端起一杯温水，准备开始今天的工作。",
        "周末我们打算去郊外走一走，顺便看看山里的枫叶红了没有。",
        "请把明天上午九点的会议提醒改到十点，并通知项目组的同事。",
        "厨房里的汤还在小火慢炖，锅盖边缘不时冒出一缕白色的蒸汽。",
        "这本书讲的是一位老木匠和他的孙女在小镇上度过的一个夏天。",
    ];

    private static readonly string[] WakeupHints =
    [
        "请用平时正常音量和语速喊一遍",
        "请稍微提高音量或自然拉远一点距离喊一遍",
        "请用略微轻快的日常呼唤语气再喊一遍",
    ];

    private readonly ConsoleDisplay _display;
    private readonly ConsoleInput _input;
    private readonly string _wakeupWord;
    private TtsCalibrationStimulusPlayer? _calibrationStimulus;
    private CancellationTokenSource? _activeRunCts;
    private CancellationTokenSource? _captureWatcherCts;
    private Task? _captureWatcherTask;

    public SpeakerEnrollmentConsoleInteraction(ConsoleDisplay display, ConsoleInput input, string wakeupWord)
    {
        ArgumentNullException.ThrowIfNull(display);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentException.ThrowIfNullOrWhiteSpace(wakeupWord);
        _display = display;
        _input = input;
        _wakeupWord = wakeupWord;
    }

    public async Task EnsureRegisteredAsync(
        SpeakerEnrollmentCoordinator enrollment,
        TtsCalibrationStimulusPlayer calibrationStimulus,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(enrollment);
        ArgumentNullException.ThrowIfNull(calibrationStimulus);
        cancellationToken.ThrowIfCancellationRequested();

        while (true)
        {
            IReadOnlyList<AssistantUserProfile> users = enrollment.ListRegisteredUsers();
            bool hasUsable = enrollment.HasAnyUsableProfile(requireDoubleTalkBank: true);

            if (hasUsable)
            {
                string summary = string.Join(", ", users.Select(u => $"{u.DisplayName}({u.UserId})"));
                _display.WriteLines(
                    $"  [Speaker] 已加载多用户声纹库 ({users.Count} 位用户: {summary}, 前端指纹 {enrollment.FrontendFingerprint}): {enrollment.RegistryDirectory}");

                if (Console.IsInputRedirected)
                {
                    _display.WriteLines(string.Empty);
                    return;
                }

                _display.WriteLines("  按 Enter/空格 直接启动助手，按 A 新增/重录用户，按 D 删除用户，按 Q/Esc 退出...", string.Empty);
                _input.FlushPendingKeys();
                ConsoleKey choice = await _input.ReadKeyAsync(cancellationToken);
                if (choice is ConsoleKey.Enter or ConsoleKey.Spacebar)
                    return;
                if (choice is ConsoleKey.Q or ConsoleKey.Escape)
                    throw new OperationCanceledException("用户取消了声纹启动。", cancellationToken);
                if (choice == ConsoleKey.D)
                {
                    await PromptAndRemoveUserAsync(enrollment, users, cancellationToken);
                    continue;
                }
                if (choice != ConsoleKey.A)
                    continue;
            }
            else
            {
                _display.WriteLines("  [Speaker] 尚未检测到当前前端指纹下的可用声纹，需至少注册一位用户。", string.Empty);
            }

            AssistantUserProfile targetUser = await PromptTargetUserAsync(users, cancellationToken);
            await EnrollSingleUserAsync(enrollment, calibrationStimulus, targetUser, cancellationToken);
            if (Console.IsInputRedirected)
                return;
        }
    }

    private async Task<AssistantUserProfile> PromptTargetUserAsync(IReadOnlyList<AssistantUserProfile> existingUsers, CancellationToken cancellationToken)
    {
        var existingIds = new HashSet<string>(existingUsers.Select(static u => u.UserId), StringComparer.OrdinalIgnoreCase);
        string defaultUserId = ResolveNextDefaultUserId(existingIds);
        string defaultDisplayName = existingUsers.Count == 0 ? "主人" : defaultUserId;
        if (Console.IsInputRedirected)
            return new AssistantUserProfile(defaultUserId, defaultDisplayName, role: existingUsers.Count == 0 ? "owner" : "member");

        string userId;
        while (true)
        {
            _display.WriteLines($"  请输入用户 ID (仅支持字母/数字/._-，直接回车默认 '{defaultUserId}'):");
            string? rawId = await _input.ReadLineAsync(cancellationToken);
            userId = string.IsNullOrWhiteSpace(rawId) ? defaultUserId : rawId.Trim();
            if (!ConversationUser.IsValidUserId(userId))
            {
                _display.WriteLines("  [Speaker] 用户 ID 格式无效，请仅使用 1-64 位字母、数字、点、下划线或连字符（且不能为系统保留名）。");
                continue;
            }

            AssistantUserProfile? conflicting = existingUsers.FirstOrDefault(
                u => string.Equals(u.UserId, userId, StringComparison.OrdinalIgnoreCase));
            if (conflicting is not null)
            {
                if (!string.Equals(conflicting.UserId, userId, StringComparison.Ordinal))
                {
                    _display.WriteLines($"  [Speaker] 用户 ID '{userId}' 与已有用户 '{conflicting.UserId}' 仅大小写不同，请换用其他 ID。");
                    continue;
                }
                _display.WriteLines($"  [Speaker] 用户 '{userId}' ({conflicting.DisplayName}) 已存在，按 Y 确认重录覆盖，其他键重新输入...");
                ConsoleKey confirm = await _input.ReadKeyAsync(cancellationToken);
                if (confirm != ConsoleKey.Y)
                    continue;
            }
            break;
        }

        string displayName;
        while (true)
        {
            _display.WriteLines($"  请输入用户称呼/显示名称 (最多 {ConversationUser.MaxDisplayNameLength} 字符，直接回车默认 '{defaultDisplayName}'):");
            string? rawName = await _input.ReadLineAsync(cancellationToken);
            displayName = string.IsNullOrWhiteSpace(rawName) ? defaultDisplayName : rawName.Trim();
            if (displayName.Length <= ConversationUser.MaxDisplayNameLength)
                break;
            _display.WriteLines($"  [Speaker] 显示名称过长，请不超过 {ConversationUser.MaxDisplayNameLength} 个字符。");
        }
        string role = existingUsers.Count == 0 ? "owner" : "member";
        return new AssistantUserProfile(userId, displayName, role: role);
    }

    private static string ResolveNextDefaultUserId(HashSet<string> existingIds)
    {
        if (existingIds.Count == 0 && !existingIds.Contains("owner"))
            return "owner";
        int index = 1;
        while (existingIds.Contains($"user{index}"))
            index++;
        return $"user{index}";
    }

    private async Task PromptAndRemoveUserAsync(
        SpeakerEnrollmentCoordinator enrollment,
        IReadOnlyList<AssistantUserProfile> users,
        CancellationToken cancellationToken)
    {
        if (users.Count == 0)
            return;

        _display.WriteLines($"  当前已注册用户: {string.Join(", ", users.Select(u => $"{u.UserId}({u.DisplayName})"))}");
        _display.WriteLines("  请输入要删除的用户 ID (留空取消):");
        string? rawId = await _input.ReadLineAsync(cancellationToken);
        if (string.IsNullOrWhiteSpace(rawId))
            return;

        string userId = rawId.Trim();
        if (!ConversationUser.IsValidUserId(userId))
        {
            _display.WriteLines("  [Speaker] 用户 ID 格式无效。", string.Empty);
            return;
        }

        bool removed = await enrollment.RemoveUserAsync(userId, cancellationToken);
        _display.WriteLines(removed ? $"  [Speaker] 已删除用户 '{userId}'。" : $"  [Speaker] 未找到用户 '{userId}'。", string.Empty);
    }

    private async Task EnrollSingleUserAsync(
        SpeakerEnrollmentCoordinator enrollment,
        TtsCalibrationStimulusPlayer calibrationStimulus,
        AssistantUserProfile user,
        CancellationToken cancellationToken)
    {
        _calibrationStimulus = calibrationStimulus;
        enrollment.ProgressChanged += OnProgressChanged;
        try
        {
            while (true)
            {
                using var runCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                _activeRunCts = runCts;
                try
                {
                    // 注册开始即后台异步加载 TTS 并合成双讲校准语音，不阻塞安静段与唤醒词段开始。
                    calibrationStimulus.StartBackgroundWarmup(runCts.Token);

                    SpeakerEnrollmentResult result = await enrollment.EnrollAsync(user, this, runCts.Token);
                    await StopCaptureCancelWatcherAsync();
                    _display.CompleteResponse(string.Empty);
                    string wakeupSummary = result.WakeupPhrasePrototypeCount > 0
                        ? $"唤醒词段 {result.WakeupPhraseSegmentsRetained} 段/{result.WakeupPhrasePrototypeCount} 原型, "
                        : string.Empty;
                    _display.WriteLines(
                        $"  [Speaker] 用户 {result.DisplayName}({result.UserId}) 注册完成: " +
                        $"清晰段 {result.CleanSegmentsRetained} 段/{result.CleanPrototypeCount} 原型, " +
                        wakeupSummary +
                        $"双讲段 {result.DoubleTalkSegmentsRetained} 段/{result.DoubleTalkPrototypeCount} 原型, " +
                        $"重录 {result.RetriedSegments} 次, 剔除离群 {result.DiscardedSegments} 段, " +
                        $"独立确认得分 {result.ConfirmationMinScore:F3}Z (阈值 {FormatThreshold(result.Threshold)})。声纹文件: {result.ProfilePath}",
                        string.Empty);
                    if (result.CollisionWarnings.Count > 0)
                    {
                        foreach (SpeakerCollisionWarning warning in result.CollisionWarnings)
                        {
                            _display.WriteLines(
                                $"  [Speaker] 警告: 与已注册用户 {warning.ExistingDisplayName}({warning.ExistingUserId}) " +
                                $"声纹相似度偏高 ({warning.CrossScoreZ:F3}Z)，多人同时说话可能触发冲突保护。");
                        }
                        _display.WriteLines(string.Empty);
                    }
                    return;
                }
                catch (OperationCanceledException) when (runCts.IsCancellationRequested)
                {
                    await StopCaptureCancelWatcherAsync();
                    throw new OperationCanceledException("用户取消了声纹注册。", cancellationToken);
                }
                catch (Exception ex)
                {
                    await StopCaptureCancelWatcherAsync();
                    _display.CompleteResponse(string.Empty);
                    _display.WriteLines(string.Empty, $"  [Speaker] 注册失败：{ex.Message}", RetryPrompt(enrollment));
                    _input.FlushPendingKeys();
                    ConsoleKey key = await _input.ReadKeyAsync(cancellationToken);
                    if (key is ConsoleKey.Q or ConsoleKey.Escape)
                        throw new OperationCanceledException("用户取消了声纹注册。", ex, cancellationToken);
                    if (key == ConsoleKey.N)
                    {
                        enrollment.DiscardPendingEnrollment();
                        _display.WriteLines("  已放弃已录段落，将从头注册。");
                    }
                    else if (key != ConsoleKey.R)
                    {
                        _display.WriteLines("  未识别按键，将从失败处继续。");
                    }
                }
                finally
                {
                    await StopCaptureCancelWatcherAsync();
                    _activeRunCts = null;
                }
            }
        }
        finally
        {
            _calibrationStimulus = null;
            enrollment.ProgressChanged -= OnProgressChanged;
            _display.CompleteResponse(string.Empty);
        }
    }

    public async Task WaitForSegmentStartAsync(SpeakerEnrollmentProgressEventArgs segment, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        // 先停止上一段采音期取消监听，确保绝不与段间按键等待争抢控制台输入。
        await StopCaptureCancelWatcherAsync();

        var lines = new List<string> { string.Empty };
        if (segment.Stage == SpeakerEnrollmentStage.CleanEnrollment && segment.SegmentIndex == 0 && segment.Attempt == 1)
            lines.Add("  首次使用需要注册本人声纹，分为安静朗读段、唤醒词段、双讲段与独立确认；每段开始前需按键确认，说完一段后再开始下一段。");

        if (segment.Stage == SpeakerEnrollmentStage.DoubleTalkEnrollment && _calibrationStimulus is { IsPrepared: false })
        {
            _display.CompleteResponse(string.Empty);
            _display.WriteLines(string.Empty, "  [Speaker] 正在等待双讲校准语音准备完成...");
            await _calibrationStimulus.WaitForWarmupAsync(cancellationToken);
        }

        string attempt = segment.Attempt > 1 ? $" (第 {segment.Attempt} 次)" : string.Empty;
        lines.Add(segment.Stage switch
        {
            SpeakerEnrollmentStage.CleanEnrollment =>
                $"  安静环境段 {segment.SegmentIndex + 1}/{segment.SegmentCount}{attempt}，请自然朗读: {EnrollmentSentences[segment.SegmentIndex % EnrollmentSentences.Length]}",
            SpeakerEnrollmentStage.WakeupPhraseEnrollment =>
                $"  唤醒词段 {segment.SegmentIndex + 1}/{segment.SegmentCount}{attempt}，{WakeupHints[segment.SegmentIndex % WakeupHints.Length]}：“{_wakeupWord}”",
            SpeakerEnrollmentStage.DoubleTalkEnrollment =>
                $"  双讲段 {segment.SegmentIndex + 1}/{segment.SegmentCount}{attempt}，扬声器会同时播放校准语音，请不要等它停，直接朗读: {EnrollmentSentences[(segment.SegmentIndex + 2) % EnrollmentSentences.Length]}",
            SpeakerEnrollmentStage.CleanConfirmation =>
                $"  独立确认，请完整朗读：“{_wakeupWord}，我想出去玩，可以帮我查一下今天的天气怎么样吗”",
            SpeakerEnrollmentStage.DoubleTalkConfirmation =>
                $"  双讲确认，请在播报同时像打断助手一样说：“{_wakeupWord}，我听到你说话了，可以停一下吗”",
            _ => $"  [Speaker] {DescribeStage(segment.Stage)}",
        });
        lines.Add("  准备好后按 空格 / Enter / S 开始收集，按 Q 或 Esc 退出...");
        _display.CompleteResponse(string.Empty);
        _display.WriteLines(lines.ToArray());

        _input.FlushPendingKeys();
        while (true)
        {
            ConsoleKey key = await _input.ReadKeyAsync(cancellationToken);
            if (key is ConsoleKey.Spacebar or ConsoleKey.Enter or ConsoleKey.S)
                break;
            if (key is ConsoleKey.Q or ConsoleKey.Escape)
                throw new OperationCanceledException("用户取消了本人声纹注册。", cancellationToken);
        }

        // 进入采音阶段后再启动后台 Q/Esc 取消监听。
        if (_activeRunCts is { } runCts)
            StartCaptureCancelWatcher(runCts);
    }

    private void StartCaptureCancelWatcher(CancellationTokenSource runCts)
    {
        if (Console.IsInputRedirected)
            return;

        var watcherCts = CancellationTokenSource.CreateLinkedTokenSource(runCts.Token);
        _captureWatcherCts = watcherCts;
        _captureWatcherTask = Task.Run(async () =>
        {
            try
            {
                while (!watcherCts.IsCancellationRequested)
                {
                    ConsoleKey key = await _input.ReadKeyAsync(watcherCts.Token);
                    if (key is ConsoleKey.Q or ConsoleKey.Escape)
                    {
                        runCts.Cancel();
                        return;
                    }
                }
            }
            catch (OperationCanceledException) { }
        }, CancellationToken.None);
    }

    private async Task StopCaptureCancelWatcherAsync()
    {
        CancellationTokenSource? cts = _captureWatcherCts;
        Task? task = _captureWatcherTask;
        _captureWatcherCts = null;
        _captureWatcherTask = null;
        if (cts is null)
            return;

        cts.Cancel();
        if (task is not null)
        {
            try { await task; } catch { }
        }
        cts.Dispose();
    }

    private void OnProgressChanged(object? sender, SpeakerEnrollmentProgressEventArgs e)
    {
        if (e.Kind == SpeakerEnrollmentProgressKind.Collecting)
        {
            _display.SetStatus(
                $"[Speaker] {DescribeStage(e.Stage)} 第 {e.SegmentIndex + 1}/{e.SegmentCount} 段, " +
                $"有效语音 {e.Collected.TotalSeconds:F1}/{e.Required.TotalSeconds:F1} 秒");
            return;
        }

        string? message = e.Kind switch
        {
            SpeakerEnrollmentProgressKind.SegmentOutcome => e.ReasonCode == SpeakerEnrollmentReasonCode.SegmentAccepted
                ? $"  [Speaker] 第 {e.SegmentIndex + 1} 段已接受 (rms={e.QualitySnapshot?.Rms:F3}, 有效语音占比={e.QualitySnapshot?.SpeechRatio:P0})。"
                : $"  [Speaker] 第 {e.SegmentIndex + 1} 段未通过 ({DescribeReason(e.ReasonCode)}), 将重录该段。",
            SpeakerEnrollmentProgressKind.StageChanged
                when e.Stage is SpeakerEnrollmentStage.BuildingProfile or SpeakerEnrollmentStage.SavingProfile =>
                $"  [Speaker] {DescribeStage(e.Stage)}...",
            SpeakerEnrollmentProgressKind.Resumed =>
                $"  [Speaker] 从{DescribeResume(e.Stage, e.SegmentIndex)}继续，已通过的段落会保留。",
            _ => null,
        };
        if (message is not null)
        {
            _display.CompleteResponse(string.Empty);
            _display.WriteLines(message);
        }
    }

    private static string RetryPrompt(SpeakerEnrollmentCoordinator enrollment)
    {
        if (enrollment.PendingResume is { } resume &&
            (resume.AcceptedCleanSegments > 0 || resume.AcceptedWakeupPhraseSegments > 0 || resume.AcceptedDoubleTalkSegments > 0 ||
             resume.Stage != SpeakerEnrollmentStage.CleanEnrollment || resume.SegmentIndex > 0))
        {
            return $"  按 R 从{DescribeResume(resume.Stage, resume.SegmentIndex)}继续" +
                $"（已保留安静环境 {resume.AcceptedCleanSegments} 段、唤醒词 {resume.AcceptedWakeupPhraseSegments} 段、双讲 {resume.AcceptedDoubleTalkSegments} 段），" +
                "按 N 重新开始，按 Q 或 Esc 退出。";
        }
        return "  按 R 重试，按 N 重新开始，按 Q 或 Esc 退出。";
    }

    private static string DescribeResume(SpeakerEnrollmentStage stage, int segmentIndex) => stage switch
    {
        SpeakerEnrollmentStage.CleanEnrollment => $"安静环境第 {segmentIndex + 1} 段",
        SpeakerEnrollmentStage.WakeupPhraseEnrollment => $"唤醒词第 {segmentIndex + 1} 段",
        SpeakerEnrollmentStage.DoubleTalkEnrollment => $"双讲第 {segmentIndex + 1} 段",
        SpeakerEnrollmentStage.CleanConfirmation => "独立确认",
        SpeakerEnrollmentStage.DoubleTalkConfirmation => "双讲确认",
        SpeakerEnrollmentStage.BuildingProfile => "声纹构建",
        SpeakerEnrollmentStage.SavingProfile => "保存声纹",
        _ => DescribeStage(stage),
    };

    private static string DescribeStage(SpeakerEnrollmentStage stage) => stage switch
    {
        SpeakerEnrollmentStage.CleanEnrollment => "安静环境注册",
        SpeakerEnrollmentStage.WakeupPhraseEnrollment => "唤醒词注册",
        SpeakerEnrollmentStage.DoubleTalkEnrollment => "双讲注册",
        SpeakerEnrollmentStage.CleanConfirmation => "独立确认",
        SpeakerEnrollmentStage.DoubleTalkConfirmation => "双讲确认",
        SpeakerEnrollmentStage.BuildingProfile => "构建声纹",
        SpeakerEnrollmentStage.SavingProfile => "保存声纹",
        _ => stage.ToString(),
    };

    private static string FormatThreshold(VoiceAssistantSpeakerThresholds thresholds)
    {
        float wakeup = thresholds.WakeupThreshold ?? VoiceAssistantSpeakerOptions.DefaultThreshold;
        float bargeIn = thresholds.BargeInThreshold ?? VoiceAssistantSpeakerOptions.DefaultThreshold;
        float singleTalk = thresholds.SingleTalkThreshold ?? VoiceAssistantSpeakerOptions.DefaultThreshold;
        return wakeup == bargeIn && bargeIn == singleTalk ? $"{singleTalk:F3}Z" : $"唤醒 {wakeup:F3}Z / 打断 {bargeIn:F3}Z / 单讲 {singleTalk:F3}Z";
    }

    private static string DescribeReason(SpeakerEnrollmentReasonCode reason) => reason switch
    {
        SpeakerEnrollmentReasonCode.NoSpeechDetected => "未检测到说话",
        SpeakerEnrollmentReasonCode.TooNoisy => "环境噪声过大",
        SpeakerEnrollmentReasonCode.LowEnergy => "音量过低",
        SpeakerEnrollmentReasonCode.Clipping => "音量过大/削波",
        SpeakerEnrollmentReasonCode.DcOffset => "直流偏置异常",
        SpeakerEnrollmentReasonCode.InsufficientSpeech => "有效语音不足",
        SpeakerEnrollmentReasonCode.TimelineGap => "采集时间轴中断",
        SpeakerEnrollmentReasonCode.SegmentTimeout => "超时未采到足够语音",
        SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk => "双讲期间未检测到播放",
        SpeakerEnrollmentReasonCode.LowWithinSegmentConsistency => "本段声纹前后不一致",
        SpeakerEnrollmentReasonCode.InvalidEmbedding => "声纹提取失败",
        SpeakerEnrollmentReasonCode.OutlierSegment => "声纹一致性偏离过大",
        SpeakerEnrollmentReasonCode.SpeakerCollisionWithExistingUser => "声纹与已注册用户高度重合",
        _ => reason.ToString(),
    };
}
