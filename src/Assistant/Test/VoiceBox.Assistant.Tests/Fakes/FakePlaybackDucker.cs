using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakePlaybackDucker : IPlaybackDucker
{
    private readonly Lock _sync = new();
    private bool _active = true;
    private long _ownerTurnId = 1;
    private float _gain = 1.0f;

    public bool RejectDuck { get; set; }

    public float Gain
    {
        get { lock (_sync) return _gain; }
        set { lock (_sync) _gain = value; }
    }

    public bool IsActive
    {
        get { lock (_sync) return _active; }
        set { lock (_sync) _active = value; }
    }

    public long OwnerTurnId
    {
        get { lock (_sync) return _ownerTurnId; }
        set { lock (_sync) _ownerTurnId = value; }
    }

    public PlaybackActivitySnapshot Activity
    {
        get
        {
            lock (_sync)
            {
                return _active
                    ? new PlaybackActivitySnapshot(true, _ownerTurnId > 0, _ownerTurnId == 0, _ownerTurnId, _gain)
                    : PlaybackActivitySnapshot.Inactive;
            }
        }
    }

    public bool TryDuck(long ownerTurnId, float targetGain, out float previousGain)
    {
        lock (_sync)
        {
            previousGain = _gain;
            if (RejectDuck || !_active || _ownerTurnId != ownerTurnId)
                return false;

            _gain = targetGain;
            return true;
        }
    }

    public bool Restore(long ownerTurnId, float restoreGain)
    {
        lock (_sync)
        {
            if (!_active || _ownerTurnId != ownerTurnId)
                return false;

            _gain = restoreGain;
            return true;
        }
    }
}
