using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>
/// 用户会话槽位唯一拥有者（单用户默认槽或声纹多用户注册槽）。
/// - 装载期执行大小写冲突校验，运行期全链路统一 <see cref="StringComparer.Ordinal"/>（修复 BUG-05(③)）；
/// - 租约返回幂等引用类型 <see cref="UserSlotLease"/> 并附带下溢保护（修复 BUG-05(①)）；
/// - 激活事件在锁内原子捕获 <see cref="UserSessionActivation"/> 快照并同步等待桥接退出后再销毁底层会话（修复 BUG-05(②)）；
/// - <see cref="ActiveUser"/> 仅读取权威 <see cref="StateStore"/>，停机后必返回 null（修复 BUG-16）。
/// </summary>
internal sealed class UserSlotRegistry : IResponseUserResolver, IUserIdentityLookup, ILifecycleParticipant, IDisposable
{
    private readonly VoiceAssistantOptions _options;
    private readonly bool _voiceprintMode;
    private readonly PcmFormat _audioFormat;
    private readonly IConversationSessionFactory? _sessionFactory;
    private readonly StateStore _stateStore;
    private readonly IRuntimeTaskTracker _tasks;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly Dictionary<string, UserSlot> _slotsByUserId;
    private readonly IReadOnlyList<AssistantUserProfile> _registeredUsers;
    private readonly UserSlot? _defaultSlot;
    private readonly Lock _lifecycleLock = new();

    private CancellationTokenSource? _runCts;
    private ITimer? _idleEvictionTimer;
    private int _evictionRunning;
    private bool _started;
    private int _disposed;

    public UserSlotRegistry(
        RuntimeContext runtime,
        VoiceAssistantOptions options,
        bool voiceprintMode,
        IReadOnlyList<AssistantUserProfile> users,
        IConversationSession? borrowedDefaultSession,
        IConversationSessionFactory? sessionFactory,
        ILogger? logger = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _voiceprintMode = voiceprintMode;
        ArgumentNullException.ThrowIfNull(users);
        if (users.Count == 0)
            throw new ArgumentException("At least one user slot profile is required.", nameof(users));
        if (borrowedDefaultSession is null && sessionFactory is null)
            throw new ArgumentException("Either a borrowed default conversation session or a session factory must be provided.");
        if (voiceprintMode && (borrowedDefaultSession is not null || sessionFactory is null))
            throw new InvalidOperationException("Voiceprint multi-user mode requires an IConversationSessionFactory and forbids a single shared session.");

        _sessionFactory = sessionFactory;
        _audioFormat = runtime.AudioFormat;
        _stateStore = runtime.State;
        _tasks = runtime.Tasks;
        _logger = logger ?? runtime.Loggers.CreateLogger<UserSlotRegistry>();
        _timeProvider = runtime.Time;

        var caseInsensitiveGuard = new HashSet<string>(users.Count, StringComparer.OrdinalIgnoreCase);
        _slotsByUserId = new Dictionary<string, UserSlot>(users.Count, StringComparer.Ordinal);
        var ordered = new AssistantUserProfile[users.Count];
        for (int i = 0; i < users.Count; i++)
        {
            AssistantUserProfile profile = users[i] ?? throw new ArgumentException("User profile list cannot contain null.", nameof(users));
            if (!caseInsensitiveGuard.Add(profile.UserId))
                throw new InvalidOperationException($"Duplicate or case-colliding user slot '{profile.UserId}'.");

            bool isBorrowed = !voiceprintMode && i == 0 && borrowedDefaultSession is not null;
            var slot = new UserSlot(
                profile,
                isAuthenticated: voiceprintMode,
                ownsSession: !isBorrowed,
                borrowedSession: isBorrowed ? borrowedDefaultSession : null,
                inboxCapacity: Math.Max(1, options.Users.PendingBackgroundInboxCapacity),
                _tasks,
                _logger);
            _slotsByUserId.Add(profile.UserId, slot);
            ordered[i] = profile;
        }

        _registeredUsers = Array.AsReadOnly(ordered);
        _defaultSlot = voiceprintMode ? null : _slotsByUserId[ordered[0].UserId];
    }

    public event EventHandler<UserSessionActivatedEventArgs>? SessionActivated;

    public string Name => nameof(UserSlotRegistry);

    public bool IsVoiceprintMode => _voiceprintMode;

    public string DefaultUserId => _defaultSlot?.Profile.UserId ?? _options.Users.DefaultUser.UserId;

    public IReadOnlyList<AssistantUserProfile> RegisteredUsers => _registeredUsers;

    public AssistantUserIdentity? ActiveUser
    {
        get
        {
            AssistantSnapshot snapshot = _stateStore.Current;
            if (snapshot.Phase is LifecyclePhase.Stopped or LifecyclePhase.Disposed)
                return null;

            string? activeId = snapshot.EffectiveUserId;
            if (activeId is not null && _slotsByUserId.TryGetValue(activeId, out UserSlot? slot))
                return slot.SpeakerInfo;

            return _defaultSlot?.SpeakerInfo;
        }
    }

    public bool ContainsUser(string? userId) => !string.IsNullOrEmpty(userId) && _slotsByUserId.ContainsKey(userId);

    public AssistantUserProfile? TryGetProfile(string? userId)
        => !string.IsNullOrEmpty(userId) && _slotsByUserId.TryGetValue(userId, out UserSlot? slot) ? slot.Profile : null;

    public AssistantUserIdentity ResolveSpeakerInfo(string? userId)
    {
        if (!string.IsNullOrEmpty(userId) && _slotsByUserId.TryGetValue(userId, out UserSlot? slot))
            return slot.SpeakerInfo;

        return _defaultSlot?.SpeakerInfo ?? AssistantUserIdentity.Default;
    }

    AssistantUserIdentity IUserIdentityLookup.Resolve(string? userId) => ResolveSpeakerInfo(userId);

    AssistantUserIdentity IResponseUserResolver.ResolveSpeakerInfo(string userId) => ResolveSpeakerInfo(userId);

    public ConversationUser ResolveConversationUser(string? userId)
    {
        if (!string.IsNullOrEmpty(userId) && _slotsByUserId.TryGetValue(userId, out UserSlot? slot))
            return slot.ConversationUser;
        if (_defaultSlot is not null)
            return _defaultSlot.ConversationUser;

        throw new InvalidOperationException($"Unknown user slot '{userId ?? "<null>"}'.");
    }

    public TtsSynthesisOptions? ResolveTtsOptions(string? userId)
    {
        AssistantUserProfile? profile = TryGetProfile(userId);
        string? voice = profile?.TtsVoice ?? _options.TtsVoice;
        float? speed = profile?.TtsSpeed ?? _options.TtsSpeed;
        return voice is null && speed is null
            ? null
            : new TtsSynthesisOptions
            {
                Voice = voice,
                Speed = speed,
            };
    }

    TtsSynthesisOptions? IResponseUserResolver.ResolveTtsOptions(string userId) => ResolveTtsOptions(userId);

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started)
                return;

            _started = true;
            _runCts = new CancellationTokenSource();
            if (_voiceprintMode && _options.Users.SlotIdleTimeout > TimeSpan.Zero)
            {
                TimeSpan period = ComputeIdleSweepPeriod(_options.Users.SlotIdleTimeout);
                _idleEvictionTimer = _timeProvider.CreateTimer(
                    static state => ((UserSlotRegistry)state!).TryScheduleIdleEviction(excludeUserId: null),
                    this,
                    period,
                    period);
            }
        }

        try
        {
            if (_defaultSlot is { OwnsSession: false } borrowedSlot)
                _ = await EnsureSlotActivatedAsync(borrowedSlot, acquireLease: false, cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            await StopAsync().ConfigureAwait(false);
            throw;
        }
    }

    public async ValueTask<IResponseUserLease> AcquireAsync(string userId, CancellationToken cancellationToken)
        => await AcquireAdapterLeaseAsync(userId, cancellationToken).ConfigureAwait(false);

    public async ValueTask<UserSlotLease> AcquireAdapterLeaseAsync(string userId, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!_slotsByUserId.TryGetValue(userId, out UserSlot? slot))
            throw new InvalidOperationException($"Unknown user slot '{userId}'.");

        ConversationResponseAdapter adapter = await EnsureSlotActivatedAsync(slot, acquireLease: true, cancellationToken).ConfigureAwait(false);
        try
        {
            slot.Touch(_timeProvider.GetTimestamp());
            TryScheduleIdleEviction(excludeUserId: userId);
            return new UserSlotLease(slot, adapter, slot.SpeakerInfo, slot.ConversationUser, ResolveTtsOptions(userId));
        }
        catch
        {
            slot.ReleaseLease();
            throw;
        }
    }

    internal PendingBackgroundInbox? TryGetInbox(string userId)
        => !string.IsNullOrEmpty(userId) && _slotsByUserId.TryGetValue(userId, out UserSlot? slot) ? slot.Inbox : null;

    internal IReadOnlyList<UserSessionActivation> SnapshotActiveBackgroundSessions()
    {
        List<UserSessionActivation>? list = null;
        foreach (UserSlot slot in _slotsByUserId.Values)
        {
            if (slot.TrySnapshotActivation(out UserSessionActivation activation))
                (list ??= []).Add(activation);
        }

        return list is null ? [] : list;
    }

    internal TaskCompletionSource<Task>? TryBeginSlotBridge(string userId, CancellationToken slotToken)
        => _slotsByUserId.TryGetValue(userId, out UserSlot? slot) ? slot.TryBeginBridge(slotToken) : null;

    internal int GetActiveLeaseCountForTest(string userId)
        => _slotsByUserId.TryGetValue(userId, out UserSlot? slot) ? slot.ActiveLeases : 0;

    internal bool IsSlotWarmForTest(string userId)
        => _slotsByUserId.TryGetValue(userId, out UserSlot? slot) && slot.IsWarm;

    public async Task StopAsync()
    {
        CancellationTokenSource? runCts;
        ITimer? idleTimer;
        lock (_lifecycleLock)
        {
            if (!_started && _runCts is null && _idleEvictionTimer is null)
                return;

            _started = false;
            runCts = _runCts;
            _runCts = null;
            idleTimer = _idleEvictionTimer;
            _idleEvictionTimer = null;
        }

        if (idleTimer is not null)
            try { await idleTimer.DisposeAsync().ConfigureAwait(false); } catch { }

        if (runCts is not null)
            try { await runCts.CancelAsync().ConfigureAwait(false); } catch { }

        foreach (UserSlot slot in _slotsByUserId.Values)
            await StopAndReleaseSlotAsync(slot, disposeOwnedSession: true, isIdleEviction: false).ConfigureAwait(false);

        runCts?.Dispose();
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        await StopAsync().ConfigureAwait(false);
        foreach (UserSlot slot in _slotsByUserId.Values)
            slot.DisposePrimitives();
    }

    public void Dispose()
    {
        try { DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        catch { }
    }

    private async ValueTask<ConversationResponseAdapter> EnsureSlotActivatedAsync(UserSlot slot, bool acquireLease, CancellationToken cancellationToken)
    {
        CancellationToken runToken = GetRequiredRunTokenOrThrow();
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, runToken);
        CancellationToken effectiveCt = linked.Token;

        UserSessionActivation? activatedToNotify = null;
        ConversationResponseAdapter adapter;
        CancellationToken slotToken = default;

        await slot.ActivationGate.WaitAsync(effectiveCt).ConfigureAwait(false);
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            EnsureRunningForActivation();
            effectiveCt.ThrowIfCancellationRequested();

            if (slot.TryGetWarmAdapter(out ConversationResponseAdapter? alreadyReady, out slotToken))
            {
                if (acquireLease)
                    slot.AcquireLease();
                adapter = alreadyReady!;
            }
            else
            {
                IConversationSession session = slot.Session ?? await CreateConversationSessionAsync(slot, effectiveCt).ConfigureAwait(false);
                bool newlyCreated = slot.Session is null;
                try
                {
                    if (session is IConversationLifecycle lifecycle && !slot.LifecycleStarted)
                    {
                        await lifecycle.StartAsync(effectiveCt).ConfigureAwait(false);
                        slot.LifecycleStarted = true;
                    }

                    // Re-verify lifecycle after async startup so a concurrent StopAsync never leaves an orphan session.
                    EnsureRunningForActivation();
                    adapter = new ConversationResponseAdapter(session, _audioFormat.SampleRate, _audioFormat.Channels);
                    activatedToNotify = slot.InstallActivation(session, adapter, _timeProvider.GetTimestamp(), acquireLease, out slotToken);
                }
                catch
                {
                    if (slot.LifecycleStarted && session is IConversationLifecycle startedLifecycle)
                    {
                        slot.LifecycleStarted = false;
                        try { await startedLifecycle.StopAsync().ConfigureAwait(false); } catch { }
                    }
                    if (newlyCreated && slot.OwnsSession)
                    {
                        try { await session.DisposeAsync().ConfigureAwait(false); } catch { }
                    }
                    throw;
                }
            }
        }
        finally
        {
            slot.ActivationGate.Release();
        }

        // BUG-05(②): 若停机/释放紧随门锁释放抢占并取消了槽位代次，立即归还租约并中止返回，杜绝向调用方交付已停机或已释放会话。
        if (slotToken.IsCancellationRequested || Volatile.Read(ref _disposed) != 0 || !IsRunning())
        {
            if (acquireLease)
                slot.ReleaseLease();
            throw new OperationCanceledException("UserSlotRegistry stopped during slot activation.", slotToken);
        }

        if (activatedToNotify is { } activation)
        {
            try
            {
                SessionActivated?.Invoke(this, new UserSessionActivatedEventArgs(activation));
            }
            catch
            {
                if (acquireLease)
                    slot.ReleaseLease();
                throw;
            }
        }

        return adapter;
    }

    private bool IsRunning()
    {
        lock (_lifecycleLock)
            return _started && _runCts is not null && !_runCts.IsCancellationRequested;
    }

    private CancellationToken GetRequiredRunTokenOrThrow()
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started && _runCts is not null && !_runCts.IsCancellationRequested)
                return _runCts.Token;

            throw new OperationCanceledException("UserSlotRegistry is not running.");
        }
    }

    private void EnsureRunningForActivation()
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (!_started || _runCts is null || _runCts.IsCancellationRequested)
                throw new OperationCanceledException("UserSlotRegistry is stopping or stopped.");
        }
    }

    private static TimeSpan ComputeIdleSweepPeriod(TimeSpan idleTimeout)
    {
        TimeSpan half = TimeSpan.FromTicks(idleTimeout.Ticks / 2);
        TimeSpan min = TimeSpan.FromMilliseconds(100);
        TimeSpan max = TimeSpan.FromMinutes(1);
        if (half < min)
            return min;
        return half > max ? max : half;
    }

    private async ValueTask<IConversationSession> CreateConversationSessionAsync(UserSlot slot, CancellationToken cancellationToken)
    {
        IConversationSessionFactory factory = _sessionFactory
            ?? throw new InvalidOperationException("No IConversationSessionFactory is configured to create user sessions.");
        IConversationSession? session = await factory.CreateSessionAsync(slot.ConversationUser, cancellationToken).ConfigureAwait(false);
        if (session is null)
            throw new InvalidOperationException($"IConversationSessionFactory returned null for user '{slot.Profile.UserId}'.");
        return session;
    }

    private void TryScheduleIdleEviction(string? excludeUserId)
    {
        if (!_voiceprintMode)
            return;

        lock (_lifecycleLock)
        {
            if (!_started || Volatile.Read(ref _disposed) != 0)
                return;
        }

        int maxWarm = _options.Users.MaxCachedSlots;
        TimeSpan idleTimeout = _options.Users.SlotIdleTimeout;
        if (maxWarm <= 0 && idleTimeout <= TimeSpan.Zero)
            return;

        if (Interlocked.CompareExchange(ref _evictionRunning, 1, 0) != 0)
            return;

        _tasks.Track(RunIdleEvictionAsync(excludeUserId), "users.idle-eviction", ownerTurnId: null);
    }

    private async Task RunIdleEvictionAsync(string? excludeUserId)
    {
        try
        {
            int maxWarm = _options.Users.MaxCachedSlots;
            TimeSpan idleTimeout = _options.Users.SlotIdleTimeout;
            long now = _timeProvider.GetTimestamp();
            List<UserSlot>? candidates = null;
            int warmCount = 0;

            foreach (UserSlot slot in _slotsByUserId.Values)
            {
                if (!slot.IsWarm || !slot.OwnsSession)
                    continue;

                warmCount++;
                if (excludeUserId is not null && string.Equals(slot.Profile.UserId, excludeUserId, StringComparison.Ordinal))
                    continue;
                if (!CanEvictSlot(slot))
                    continue;

                (candidates ??= []).Add(slot);
            }

            if (candidates is null || candidates.Count == 0)
                return;

            candidates.Sort(static (a, b) => a.LastActiveTimestamp.CompareTo(b.LastActiveTimestamp));
            foreach (UserSlot candidate in candidates)
            {
                bool overCapacity = maxWarm > 0 && warmCount > maxWarm;
                bool timedOut = idleTimeout > TimeSpan.Zero && _timeProvider.GetElapsedTime(candidate.LastActiveTimestamp, now) >= idleTimeout;
                if (!overCapacity && !timedOut)
                    continue;

                try
                {
                    if (await StopAndReleaseSlotAsync(candidate, disposeOwnedSession: true, isIdleEviction: true).ConfigureAwait(false))
                    {
                        warmCount--;
                        _logger.LogDebug("Evicted idle user slot '{UserId}' back to Cold state.", candidate.Profile.UserId);
                    }
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Evicting idle user slot '{UserId}' failed.", candidate.Profile.UserId);
                }
            }
        }
        finally
        {
            Volatile.Write(ref _evictionRunning, 0);
        }
    }

    private bool CanEvictSlot(UserSlot slot)
        => slot.ActiveLeases == 0
            && !IsUserCurrentlyFocused(slot.Profile.UserId)
            && !IsUserOwningActiveTurn(slot.Profile.UserId)
            && !slot.Inbox.HasPending
            && !slot.Inbox.IsDrainActive;

    private bool IsUserOwningActiveTurn(string userId)
    {
        AssistantSnapshot snapshot = _stateStore.Current;
        if (snapshot.Phase is LifecyclePhase.Stopped or LifecyclePhase.Disposed)
            return false;

        return string.Equals(snapshot.ActiveTurn.ActiveUserId, userId, StringComparison.Ordinal);
    }

    private bool IsUserCurrentlyFocused(string userId)
    {
        AssistantSnapshot snapshot = _stateStore.Current;
        if (snapshot.Phase is LifecyclePhase.Stopped or LifecyclePhase.Disposed)
            return false;
        if (_voiceprintMode && snapshot.PublicWakeMode == AssistantWakeMode.WaitingForWakeWord)
            return false;
        if (!string.Equals(snapshot.SessionFocusUserId, userId, StringComparison.Ordinal))
            return false;
        if (snapshot.ActiveTurn.Authorization == TurnAuthorizationStatus.PendingSpeaker)
            return false;

        return snapshot.ActiveTurn.ActiveUserId is null || string.Equals(snapshot.ActiveTurn.ActiveUserId, userId, StringComparison.Ordinal);
    }

    private async Task<bool> StopAndReleaseSlotAsync(UserSlot slot, bool disposeOwnedSession, bool isIdleEviction)
    {
        IConversationSession? sessionToStop = null;
        bool started = false;

        await slot.ActivationGate.WaitAsync().ConfigureAwait(false);
        try
        {
            if (isIdleEviction)
            {
                lock (_lifecycleLock)
                {
                    if (!_started || Volatile.Read(ref _disposed) != 0)
                        return false;
                }
                if (!slot.IsWarm || !slot.OwnsSession || !CanEvictSlot(slot))
                    return false;
            }

            (CancellationTokenSource? slotCts, TaskCompletionSource<Task>? bridgePending, sessionToStop, started) = slot.DetachActivation();

            if (slotCts is not null)
                try { await slotCts.CancelAsync().ConfigureAwait(false); } catch { }

            if (bridgePending is not null)
            {
                try
                {
                    Task bridgeTask = await bridgePending.Task.ConfigureAwait(false);
                    await bridgeTask.ConfigureAwait(false);
                }
                catch
                {
                }
            }

            slotCts?.Dispose();

            bool leasesDrained = true;
            if (!isIdleEviction)
                leasesDrained = await slot.WaitForActiveLeasesAsync(TimeSpan.FromSeconds(5), _timeProvider).ConfigureAwait(false);

            if (sessionToStop is not null)
            {
                bool disposeOwned = disposeOwnedSession && slot.OwnsSession;
                if (!leasesDrained && slot.TryDeferSessionCleanup(sessionToStop, started, disposeOwned))
                {
                    _logger.LogWarning(
                        "Timed out waiting for {ActiveLeases} active lease(s) on user slot '{UserId}' to release; deferring session cleanup until drain.",
                        slot.ActiveLeases,
                        slot.Profile.UserId);
                }
                else
                {
                    await CleanupDetachedSessionAsync(slot.Profile.UserId, sessionToStop, started, disposeOwned, _logger).ConfigureAwait(false);
                }
            }
        }
        finally
        {
            slot.ActivationGate.Release();
        }

        if (!isIdleEviction && (Volatile.Read(ref _disposed) != 0 || !_started))
            slot.Inbox.Clear();

        return sessionToStop is not null;
    }

    private static async Task CleanupDetachedSessionAsync(
        string userId,
        IConversationSession session,
        bool started,
        bool disposeOwned,
        ILogger logger)
    {
        if (started && session is IConversationLifecycle lifecycle)
        {
            try { await lifecycle.StopAsync().ConfigureAwait(false); }
            catch (Exception ex) { logger.LogWarning(ex, "Stopping conversation session for user '{UserId}' failed.", userId); }
        }

        if (disposeOwned)
        {
            try { await session.DisposeAsync().ConfigureAwait(false); }
            catch (Exception ex) { logger.LogWarning(ex, "Disposing owned conversation session for user '{UserId}' failed.", userId); }
        }
    }

    private sealed class UserSlot : IUserSlotLeaseOwner
    {
        private readonly Lock _stateLock = new();
        private readonly IRuntimeTaskTracker _tasks;
        private readonly ILogger _logger;
        private CancellationTokenSource? _slotCts;
        private TaskCompletionSource<Task>? _bridgePending;
        private TaskCompletionSource? _leasesDrained;
        private List<(IConversationSession Session, bool Started, bool DisposeOwned)>? _deferredCleanups;
        private ConversationResponseAdapter? _adapter;
        private long _lastActiveTimestamp;
        private int _activeLeases;

        public UserSlot(
            AssistantUserProfile profile,
            bool isAuthenticated,
            bool ownsSession,
            IConversationSession? borrowedSession,
            int inboxCapacity,
            IRuntimeTaskTracker tasks,
            ILogger logger)
        {
            Profile = profile;
            SpeakerInfo = profile.ToUserIdentity(isAuthenticated);
            ConversationUser = profile.ToConversationUser(isAuthenticated);
            OwnsSession = ownsSession;
            Session = borrowedSession;
            Inbox = new PendingBackgroundInbox(inboxCapacity);
            _tasks = tasks;
            _logger = logger;
        }

        public AssistantUserProfile Profile { get; }

        public AssistantUserIdentity SpeakerInfo { get; }

        public ConversationUser ConversationUser { get; }

        public bool OwnsSession { get; }

        public PendingBackgroundInbox Inbox { get; }

        public SemaphoreSlim ActivationGate { get; } = new(1, 1);

        public IConversationSession? Session { get; set; }

        public bool LifecycleStarted { get; set; }

        public long LastActiveTimestamp => Volatile.Read(ref _lastActiveTimestamp);

        public int ActiveLeases => Volatile.Read(ref _activeLeases);

        public bool IsWarm => Volatile.Read(ref _adapter) is not null;

        public void AcquireLease() => Interlocked.Increment(ref _activeLeases);

        public void ReleaseLease()
        {
            int remaining;
            while (true)
            {
                int current = Volatile.Read(ref _activeLeases);
                if (current <= 0)
                    throw new InvalidOperationException($"User slot '{Profile.UserId}' lease count underflow.");
                remaining = current - 1;
                if (Interlocked.CompareExchange(ref _activeLeases, remaining, current) == current)
                    break;
            }

            if (remaining == 0)
            {
                TaskCompletionSource? drained;
                List<(IConversationSession Session, bool Started, bool DisposeOwned)>? deferred;
                lock (_stateLock)
                {
                    if (Volatile.Read(ref _activeLeases) != 0)
                        return;
                    drained = _leasesDrained;
                    _leasesDrained = null;
                    deferred = _deferredCleanups;
                    _deferredCleanups = null;
                }

                drained?.TrySetResult();
                if (deferred is not null)
                {
                    Task cleanupTask = Task.Run(async () =>
                    {
                        foreach ((IConversationSession session, bool started, bool disposeOwned) in deferred)
                            await CleanupDetachedSessionAsync(Profile.UserId, session, started, disposeOwned, _logger).ConfigureAwait(false);
                    });
                    _tasks.Track(cleanupTask, "users.deferred-session-cleanup");
                }
            }
        }

        public bool TryDeferSessionCleanup(IConversationSession session, bool started, bool disposeOwned)
        {
            lock (_stateLock)
            {
                if (Volatile.Read(ref _activeLeases) == 0)
                    return false;

                (_deferredCleanups ??= []).Add((session, started, disposeOwned));
                return true;
            }
        }

        public async Task<bool> WaitForActiveLeasesAsync(TimeSpan timeout, TimeProvider timeProvider)
        {
            TaskCompletionSource? wait;
            lock (_stateLock)
            {
                if (Volatile.Read(ref _activeLeases) == 0)
                    return true;

                _leasesDrained ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                wait = _leasesDrained;
            }

            try
            {
                await wait.Task.WaitAsync(timeout, timeProvider).ConfigureAwait(false);
                return true;
            }
            catch (TimeoutException)
            {
                return Volatile.Read(ref _activeLeases) == 0;
            }
        }

        public void Touch(long timestamp) => Volatile.Write(ref _lastActiveTimestamp, timestamp);

        public bool TryGetWarmAdapter(out ConversationResponseAdapter? adapter, out CancellationToken slotToken)
        {
            lock (_stateLock)
            {
                adapter = _adapter;
                slotToken = _slotCts?.Token ?? new CancellationToken(canceled: true);
                return adapter is not null;
            }
        }

        public UserSessionActivation? InstallActivation(
            IConversationSession session,
            ConversationResponseAdapter adapter,
            long timestamp,
            bool acquireLease,
            out CancellationToken slotToken)
        {
            lock (_stateLock)
            {
                Session = session;
                _adapter = adapter;
                _slotCts = new CancellationTokenSource();
                slotToken = _slotCts.Token;
                _bridgePending = null;
                Volatile.Write(ref _lastActiveTimestamp, timestamp);
                if (acquireLease)
                    Interlocked.Increment(ref _activeLeases);

                return session is IConversationBackgroundOutput backgroundOutput
                    ? new UserSessionActivation(Profile.UserId, backgroundOutput, adapter, slotToken)
                    : null;
            }
        }

        public bool TrySnapshotActivation(out UserSessionActivation activation)
        {
            lock (_stateLock)
            {
                if (Session is IConversationBackgroundOutput backgroundOutput && _adapter is { } adapter && _slotCts is { } slotCts)
                {
                    activation = new UserSessionActivation(Profile.UserId, backgroundOutput, adapter, slotCts.Token);
                    return true;
                }

                activation = default;
                return false;
            }
        }

        public TaskCompletionSource<Task>? TryBeginBridge(CancellationToken slotToken)
        {
            lock (_stateLock)
            {
                if (_slotCts is null || _slotCts.Token != slotToken || _adapter is null || _bridgePending is not null)
                    return null;

                _bridgePending = new TaskCompletionSource<Task>(TaskCreationOptions.RunContinuationsAsynchronously);
                return _bridgePending;
            }
        }

        public (
            CancellationTokenSource? SlotCts,
            TaskCompletionSource<Task>? BridgePending,
            IConversationSession? Session,
            bool LifecycleStarted) DetachActivation()
        {
            lock (_stateLock)
            {
                CancellationTokenSource? slotCts = _slotCts;
                TaskCompletionSource<Task>? bridgePending = _bridgePending;
                IConversationSession? session = Session;
                bool started = LifecycleStarted;

                _slotCts = null;
                _bridgePending = null;
                _adapter = null;
                LifecycleStarted = false;
                if (OwnsSession)
                    Session = null;

                return (slotCts, bridgePending, session, started);
            }
        }

        public void DisposePrimitives() => ActivationGate.Dispose();
    }
}
