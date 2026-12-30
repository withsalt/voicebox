using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Modules.Response.Adapters;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Core.Services.TTSService.Models;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>
/// Single owner of all user slots (default slot when speaker verification is off; static enrolled
/// user slots when speaker verification is on). Manages lazy per-user <see cref="IConversationSession"/>
/// activation, LRU idle eviction, borrowed vs owned session lifecycle, per-user TTS resolution,
/// and privacy-gated background message delivery.
/// </summary>
internal sealed class UserSlotManager : IAsyncDisposable, IDisposable
{
    private readonly VoiceAssistantOptions _options;
    private readonly bool _voiceprintMode;
    private readonly int _audioSampleRate;
    private readonly int _audioChannels;
    private readonly IConversationSessionFactory? _sessionFactory;
    private readonly ITurnStateView _turnState;
    private readonly AssistantTaskSupervisor _tasks;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly Dictionary<string, UserSlot> _slotsByUserId;
    private readonly IReadOnlyList<AssistantUserProfile> _registeredUsers;
    private readonly UserSlot? _defaultSlot;
    private readonly object _lifecycleLock = new();

    private BackgroundResponsePlayback? _backgroundPlayback;
    private CancellationTokenSource? _runCts;
    private ITimer? _idleEvictionTimer;
    private int _evictionRunning;
    private bool _started;
    private int _disposed;

    public UserSlotManager(
        VoiceAssistantOptions options,
        bool voiceprintMode,
        IReadOnlyList<AssistantUserProfile> users,
        IConversationSession? borrowedDefaultSession,
        IConversationSessionFactory? sessionFactory,
        int audioSampleRate,
        int audioChannels,
        ITurnStateView turnState,
        AssistantTaskSupervisor tasks,
        ILogger logger,
        TimeProvider? timeProvider = null)
    {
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
        _audioSampleRate = audioSampleRate;
        _audioChannels = audioChannels;
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? TimeProvider.System;

        _slotsByUserId = new Dictionary<string, UserSlot>(users.Count, StringComparer.OrdinalIgnoreCase);
        var ordered = new AssistantUserProfile[users.Count];
        for (int i = 0; i < users.Count; i++)
        {
            AssistantUserProfile profile = users[i] ?? throw new ArgumentException("User profile list cannot contain null.", nameof(users));
            bool isBorrowed = !voiceprintMode && i == 0 && borrowedDefaultSession is not null;
            var slot = new UserSlot(
                profile,
                isAuthenticated: voiceprintMode,
                ownsSession: !isBorrowed,
                borrowedSession: isBorrowed ? borrowedDefaultSession : null,
                inboxCapacity: Math.Max(1, options.Users.PendingBackgroundInboxCapacity));
            if (!_slotsByUserId.TryAdd(profile.UserId, slot))
                throw new InvalidOperationException($"Duplicate user slot '{profile.UserId}'.");
            ordered[i] = profile;
        }

        _registeredUsers = Array.AsReadOnly(ordered);
        _defaultSlot = voiceprintMode ? null : _slotsByUserId[ordered[0].UserId];
    }

    public bool IsVoiceprintMode => _voiceprintMode;

    public string DefaultUserId => _defaultSlot?.Profile.UserId ?? _options.Users.DefaultUser.UserId;

    public IReadOnlyList<AssistantUserProfile> RegisteredUsers => _registeredUsers;

    public AssistantSpeakerInfo? ActiveUser
    {
        get
        {
            string? activeId = _turnState.Snapshot.ActiveUserId ?? _turnState.Snapshot.SessionFocusUserId;
            if (activeId is not null && _slotsByUserId.TryGetValue(activeId, out UserSlot? slot))
                return slot.SpeakerInfo;
            return _defaultSlot?.SpeakerInfo;
        }
    }

    public void BindBackgroundPlayback(BackgroundResponsePlayback backgroundPlayback)
        => _backgroundPlayback = backgroundPlayback ?? throw new ArgumentNullException(nameof(backgroundPlayback));

    public bool ContainsUser(string? userId) => !string.IsNullOrEmpty(userId) && _slotsByUserId.ContainsKey(userId);

    public AssistantUserProfile? TryGetProfile(string? userId)
        => !string.IsNullOrEmpty(userId) && _slotsByUserId.TryGetValue(userId, out UserSlot? slot) ? slot.Profile : null;

    public AssistantSpeakerInfo ResolveSpeakerInfo(string? userId)
    {
        if (!string.IsNullOrEmpty(userId) && _slotsByUserId.TryGetValue(userId, out UserSlot? slot))
            return slot.SpeakerInfo;
        return _defaultSlot?.SpeakerInfo ?? AssistantSpeakerInfo.Default;
    }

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

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        CancellationTokenSource runCts;
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started)
                return;
            _started = true;
            runCts = new CancellationTokenSource();
            _runCts = runCts;
            if (_voiceprintMode && _options.Users.UserSlotIdleEvictTimeout > TimeSpan.Zero)
            {
                TimeSpan period = ComputeIdleSweepPeriod(_options.Users.UserSlotIdleEvictTimeout);
                _idleEvictionTimer = _timeProvider.CreateTimer(static state => ((UserSlotManager)state!).TryScheduleIdleEviction(excludeUserId: null), this, period, period);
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

    public void StartBackgroundBridgesIfReady()
    {
        lock (_lifecycleLock)
        {
            if (!_started || _runCts is null || _backgroundPlayback is null)
                return;
        }

        foreach (UserSlot slot in _slotsByUserId.Values)
            EnsureBackgroundBridgeStarted(slot);
    }

    public async ValueTask<UserSlotLease> AcquireAdapterLeaseAsync(string userId, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!_slotsByUserId.TryGetValue(userId, out UserSlot? slot))
            throw new InvalidOperationException($"Unknown user slot '{userId}'.");

        ConversationResponseAdapter adapter = await EnsureSlotActivatedAsync(slot, acquireLease: true, cancellationToken).ConfigureAwait(false);
        try
        {
            EnsureBackgroundBridgeStarted(slot);
            slot.Touch(_timeProvider.GetTimestamp());
            TryScheduleIdleEviction(excludeUserId: userId);
            return new UserSlotLease(adapter, slot.ReleaseLease);
        }
        catch
        {
            slot.ReleaseLease();
            throw;
        }
    }

    public void NotifyUserFocused(string userId)
    {
        if (!_voiceprintMode || string.IsNullOrEmpty(userId) || !_slotsByUserId.TryGetValue(userId, out UserSlot? slot))
            return;

        if (!slot.HasPendingBackgroundMessages)
            return;

        TrySchedulePendingBackgroundDrain(slot);
    }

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
        {
            try { await idleTimer.DisposeAsync().ConfigureAwait(false); } catch { }
        }

        if (runCts is not null)
        {
            try { await runCts.CancelAsync().ConfigureAwait(false); } catch { }
        }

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
        CancellationToken runToken = GetRequiredRunTokenOrThrow(slot.OwnsSession);
        using CancellationTokenSource? linked = runToken.CanBeCanceled
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, runToken)
            : null;
        CancellationToken effectiveCt = linked?.Token ?? cancellationToken;

        await slot.ActivationGate.WaitAsync(effectiveCt).ConfigureAwait(false);
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            EnsureRunningForOwnedActivation(slot.OwnsSession);
            effectiveCt.ThrowIfCancellationRequested();

            if (slot.Adapter is { } alreadyReady)
            {
                if (acquireLease)
                    slot.AcquireLease();
                return alreadyReady;
            }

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
                EnsureRunningForOwnedActivation(slot.OwnsSession);
                var adapter = new ConversationResponseAdapter(session, _audioSampleRate, _audioChannels);
                slot.Session = session;
                slot.Adapter = adapter;
                slot.Touch(_timeProvider.GetTimestamp());
                if (acquireLease)
                    slot.AcquireLease();
                return adapter;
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
        finally
        {
            slot.ActivationGate.Release();
        }
    }

    private CancellationToken GetRequiredRunTokenOrThrow(bool ownsSession)
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started && _runCts is not null)
                return _runCts.Token;
            if (ownsSession)
                throw new OperationCanceledException("UserSlotManager is not running.");
            return CancellationToken.None;
        }
    }

    private void EnsureRunningForOwnedActivation(bool ownsSession)
    {
        if (!ownsSession)
            return;
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (!_started || _runCts is null || _runCts.IsCancellationRequested)
                throw new OperationCanceledException("UserSlotManager is stopping or stopped.");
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

    private void EnsureBackgroundBridgeStarted(UserSlot slot)
    {
        BackgroundResponsePlayback? playback = _backgroundPlayback;
        CancellationToken runToken;
        lock (_lifecycleLock)
        {
            if (!_started || _runCts is null || playback is null)
                return;
            runToken = _runCts.Token;
        }

        if (slot.Session is not IConversationBackgroundOutput backgroundOutput || slot.Adapter is null)
            return;

        CancellationTokenSource? bridgeCts;
        lock (slot.BridgeLock)
        {
            if (slot.BridgeTask is not null || slot.Adapter is null)
                return;
            bridgeCts = CancellationTokenSource.CreateLinkedTokenSource(runToken);
            slot.BridgeCts = bridgeCts;
            var bridge = new ConversationBackgroundBridge(
                backgroundOutput,
                slot.Adapter,
                (msg, ct) => HandleBackgroundMessageAsync(slot, msg, ct),
                _logger);
            Task bridgeTask = bridge.RunAsync(bridgeCts.Token);
            slot.BridgeTask = bridgeTask;
            _ = _tasks.Track(bridgeTask, $"conversation.background-output.{slot.Profile.UserId}", ownerTurnId: null);
        }
    }

    private async Task HandleBackgroundMessageAsync(UserSlot slot, ConversationBackgroundMessage message, CancellationToken cancellationToken)
    {
        BackgroundResponsePlayback? playback = _backgroundPlayback;
        if (playback is null)
            return;

        if (!string.Equals(message.UserId, slot.Profile.UserId, StringComparison.Ordinal))
        {
            _logger.LogWarning(
                "Dropping background message whose UserId '{MessageUserId}' does not match slot '{SlotUserId}'.",
                message.UserId, slot.Profile.UserId);
            return;
        }

        bool requireOwnerFocus = _voiceprintMode
            && _options.Users.HoldPrivateBackgroundMessagesWhenInactive
            && message.Sensitivity == BackgroundMessageSensitivity.Private;

        if (requireOwnerFocus)
        {
            // Strict EO-25 + FIFO: hold whenever the owner is not currently focused, or when earlier
            // held messages are still queued/draining so newer messages never jump ahead.
            bool focusedNow = IsUserCurrentlyFocused(slot.Profile.UserId);
            if (!focusedNow || slot.HasPendingBackgroundMessages || slot.IsPendingDrainActive)
            {
                slot.EnqueueHeldBackgroundMessage(message);
                _logger.LogDebug(
                    "Queued private background message for user '{UserId}' (focused={Focused}, inboxCount={Count}).",
                    slot.Profile.UserId, focusedNow, slot.PendingBackgroundCount);
                if (focusedNow)
                    TrySchedulePendingBackgroundDrain(slot);
                return;
            }
        }

        BackgroundPlaybackResult outcome = await playback
            .PlayAsync(slot.Profile.UserId, message.Text, requireOwnerFocus, cancellationToken)
            .ConfigureAwait(false);
        if (outcome == BackgroundPlaybackResult.HeldByFocusChange && requireOwnerFocus)
        {
            slot.RequeueFrontHeldBackgroundMessage(message);
            _logger.LogDebug(
                "Held private background message after focus changed before Idle for user '{UserId}' (inboxCount={Count}).",
                slot.Profile.UserId, slot.PendingBackgroundCount);
        }
    }

    private bool IsUserCurrentlyFocused(string userId)
    {
        Kernel.Models.TurnState snapshot = _turnState.Snapshot;
        if (_voiceprintMode && snapshot.WakeMode == AssistantWakeMode.WaitingForWakeWord)
            return false;
        if (!string.Equals(snapshot.SessionFocusUserId, userId, StringComparison.Ordinal))
            return false;
        if (snapshot.Authorization == Kernel.Models.TurnAuthorizationStatus.PendingSpeaker)
            return false;
        return snapshot.ActiveUserId is null || string.Equals(snapshot.ActiveUserId, userId, StringComparison.Ordinal);
    }

    private void TrySchedulePendingBackgroundDrain(UserSlot slot)
    {
        BackgroundResponsePlayback? playback = _backgroundPlayback;
        CancellationToken runToken;
        lock (_lifecycleLock)
        {
            if (!_started || _runCts is null || playback is null)
                return;
            runToken = _runCts.Token;
        }

        if (!slot.TryStartPendingDrain())
            return;

        Task drainTask = DrainPendingInboxAsync(slot, playback, runToken);
        _ = _tasks.Track(drainTask, $"conversation.background-drain.{slot.Profile.UserId}", ownerTurnId: null);
    }

    private async Task DrainPendingInboxAsync(UserSlot slot, BackgroundResponsePlayback playback, CancellationToken cancellationToken)
    {
        bool heldByFocusChange = false;
        try
        {
            while (!cancellationToken.IsCancellationRequested && IsUserCurrentlyFocused(slot.Profile.UserId))
            {
                if (!slot.TryDequeueHeldBackgroundMessage(out ConversationBackgroundMessage? message) || message is null)
                    break;

                if (!IsUserCurrentlyFocused(slot.Profile.UserId))
                {
                    slot.RequeueFrontHeldBackgroundMessage(message);
                    heldByFocusChange = true;
                    break;
                }

                bool requireOwnerFocus = _voiceprintMode
                    && _options.Users.HoldPrivateBackgroundMessagesWhenInactive
                    && message.Sensitivity == BackgroundMessageSensitivity.Private;
                BackgroundPlaybackResult outcome = await playback
                    .PlayAsync(slot.Profile.UserId, message.Text, requireOwnerFocus, cancellationToken)
                    .ConfigureAwait(false);
                if (outcome == BackgroundPlaybackResult.HeldByFocusChange)
                {
                    slot.RequeueFrontHeldBackgroundMessage(message);
                    heldByFocusChange = true;
                    break;
                }
                if (outcome == BackgroundPlaybackResult.Cancelled)
                    break;
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Draining held background messages for user '{UserId}' failed.", slot.Profile.UserId);
        }
        finally
        {
            slot.EndPendingDrain();
            if (!heldByFocusChange && slot.HasPendingBackgroundMessages && IsUserCurrentlyFocused(slot.Profile.UserId))
                TrySchedulePendingBackgroundDrain(slot);
        }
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

        int maxWarm = _options.Users.MaxWarmUserSlots;
        TimeSpan idleTimeout = _options.Users.UserSlotIdleEvictTimeout;
        if (maxWarm <= 0 && idleTimeout <= TimeSpan.Zero)
            return;

        if (Interlocked.CompareExchange(ref _evictionRunning, 1, 0) != 0)
            return;

        _ = _tasks.Track(RunIdleEvictionAsync(excludeUserId), "users.idle-eviction", ownerTurnId: null);
    }

    private async Task RunIdleEvictionAsync(string? excludeUserId)
    {
        try
        {
            int maxWarm = _options.Users.MaxWarmUserSlots;
            TimeSpan idleTimeout = _options.Users.UserSlotIdleEvictTimeout;
            long now = _timeProvider.GetTimestamp();
            List<UserSlot>? candidates = null;
            int warmCount = 0;

            foreach (UserSlot slot in _slotsByUserId.Values)
            {
                if (slot.Adapter is null || !slot.OwnsSession)
                    continue;
                warmCount++;
                if (excludeUserId is not null && string.Equals(slot.Profile.UserId, excludeUserId, StringComparison.OrdinalIgnoreCase))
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
            && !slot.HasPendingBackgroundMessages
            && !slot.IsPendingDrainActive;

    private async Task<bool> StopAndReleaseSlotAsync(UserSlot slot, bool disposeOwnedSession, bool isIdleEviction)
    {
        CancellationTokenSource? bridgeCts;
        Task? bridgeTask;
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
                if (slot.Adapter is null || !slot.OwnsSession || !CanEvictSlot(slot))
                    return false;
            }

            // Detach Adapter & Bridge atomically before awaiting bridge shutdown so concurrent callers
            // can never observe a dying adapter or spawn an orphan bridge on the closing session.
            lock (slot.BridgeLock)
            {
                bridgeCts = slot.BridgeCts;
                slot.BridgeCts = null;
                bridgeTask = slot.BridgeTask;
                slot.BridgeTask = null;
                slot.Adapter = null;
            }

            sessionToStop = slot.Session;
            started = slot.LifecycleStarted;
            slot.LifecycleStarted = false;
            if (slot.OwnsSession)
                slot.Session = null;

            if (bridgeCts is not null)
            {
                try { await bridgeCts.CancelAsync().ConfigureAwait(false); } catch { }
            }
            if (bridgeTask is not null)
            {
                try { await bridgeTask.ConfigureAwait(false); } catch { }
            }
            bridgeCts?.Dispose();

            if (sessionToStop is not null)
            {
                if (started && sessionToStop is IConversationLifecycle lifecycle)
                {
                    try { await lifecycle.StopAsync().ConfigureAwait(false); }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex, "Stopping conversation session for user '{UserId}' failed.", slot.Profile.UserId);
                    }
                }

                if (disposeOwnedSession && slot.OwnsSession)
                {
                    try { await sessionToStop.DisposeAsync().ConfigureAwait(false); }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex, "Disposing owned conversation session for user '{UserId}' failed.", slot.Profile.UserId);
                    }
                }
            }
        }
        finally
        {
            slot.ActivationGate.Release();
        }

        if (!isIdleEviction && (Volatile.Read(ref _disposed) != 0 || !_started))
            slot.ClearHeldBackgroundMessages();
        return sessionToStop is not null;
    }

    private sealed class UserSlot
    {
        private readonly object _inboxLock = new();
        private readonly LinkedList<ConversationBackgroundMessage> _pendingInbox = [];
        private readonly int _inboxCapacity;
        private long _lastActiveTimestamp;
        private int _drainActive;
        private int _activeLeases;

        public UserSlot(
            AssistantUserProfile profile,
            bool isAuthenticated,
            bool ownsSession,
            IConversationSession? borrowedSession,
            int inboxCapacity)
        {
            Profile = profile;
            SpeakerInfo = profile.ToSpeakerInfo(isAuthenticated);
            ConversationUser = profile.ToConversationUser(isAuthenticated);
            OwnsSession = ownsSession;
            Session = borrowedSession;
            _inboxCapacity = inboxCapacity;
        }

        public AssistantUserProfile Profile { get; }
        public AssistantSpeakerInfo SpeakerInfo { get; }
        public ConversationUser ConversationUser { get; }
        public bool OwnsSession { get; }
        public SemaphoreSlim ActivationGate { get; } = new(1, 1);
        public object BridgeLock { get; } = new();
        public IConversationSession? Session { get; set; }
        public ConversationResponseAdapter? Adapter { get; set; }
        public bool LifecycleStarted { get; set; }
        public CancellationTokenSource? BridgeCts { get; set; }
        public Task? BridgeTask { get; set; }
        public long LastActiveTimestamp => Volatile.Read(ref _lastActiveTimestamp);
        public int ActiveLeases => Volatile.Read(ref _activeLeases);
        public bool IsPendingDrainActive => Volatile.Read(ref _drainActive) != 0;

        public void AcquireLease() => Interlocked.Increment(ref _activeLeases);

        public void ReleaseLease() => Interlocked.Decrement(ref _activeLeases);

        public bool HasPendingBackgroundMessages
        {
            get { lock (_inboxLock) return _pendingInbox.Count > 0; }
        }

        public int PendingBackgroundCount
        {
            get { lock (_inboxLock) return _pendingInbox.Count; }
        }

        public void Touch(long timestamp) => Volatile.Write(ref _lastActiveTimestamp, timestamp);

        public void EnqueueHeldBackgroundMessage(ConversationBackgroundMessage message)
        {
            lock (_inboxLock)
            {
                while (_pendingInbox.Count >= _inboxCapacity)
                    _pendingInbox.RemoveFirst();
                _pendingInbox.AddLast(message);
            }
        }

        public void RequeueFrontHeldBackgroundMessage(ConversationBackgroundMessage message)
        {
            lock (_inboxLock)
            {
                while (_pendingInbox.Count >= _inboxCapacity)
                    _pendingInbox.RemoveLast();
                _pendingInbox.AddFirst(message);
            }
        }

        public bool TryDequeueHeldBackgroundMessage(out ConversationBackgroundMessage? message)
        {
            lock (_inboxLock)
            {
                if (_pendingInbox.First is null)
                {
                    message = null;
                    return false;
                }
                message = _pendingInbox.First.Value;
                _pendingInbox.RemoveFirst();
                return true;
            }
        }

        public void ClearHeldBackgroundMessages()
        {
            lock (_inboxLock)
                _pendingInbox.Clear();
        }

        public bool TryStartPendingDrain() => Interlocked.CompareExchange(ref _drainActive, 1, 0) == 0;

        public void EndPendingDrain() => Volatile.Write(ref _drainActive, 0);

        public void DisposePrimitives() => ActivationGate.Dispose();
    }
}
