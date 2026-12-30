using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.AEC.DFSMN.Internal;

internal sealed class DfsmnVadObservationQueue
{
    private readonly record struct Entry(float Probability, AudioSegment Segment, bool DriveStateMachine);

    private readonly Entry[] _entries;
    private int _head;
    private int _count;

    public DfsmnVadObservationQueue(int capacityHops)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacityHops);
        _entries = new Entry[capacityHops];
    }

    public int Count => _count;

    public void Enqueue(float probability, in AudioSegment segment, bool driveStateMachine)
    {
        int slot;
        if (_count == _entries.Length)
        {
            slot = _head;
            _head = (_head + 1) % _entries.Length;
        }
        else
        {
            slot = (_head + _count) % _entries.Length;
            _count++;
        }

        _entries[slot] = new Entry(probability, segment, driveStateMachine);
    }

    public bool TryPeek(out float probability, out AudioSegment segment, out bool driveStateMachine)
    {
        if (_count == 0)
        {
            probability = 0f;
            segment = AudioSegment.Empty;
            driveStateMachine = false;
            return false;
        }

        Entry entry = _entries[_head];
        probability = entry.Probability;
        segment = entry.Segment;
        driveStateMachine = entry.DriveStateMachine;
        return true;
    }

    public bool TryDequeue(out float probability, out AudioSegment segment, out bool driveStateMachine)
    {
        if (_count == 0)
        {
            probability = 0f;
            segment = AudioSegment.Empty;
            driveStateMachine = false;
            return false;
        }

        Entry entry = _entries[_head];
        probability = entry.Probability;
        segment = entry.Segment;
        driveStateMachine = entry.DriveStateMachine;
        _head = (_head + 1) % _entries.Length;
        _count--;
        if (_count == 0)
            _head = 0;
        return true;
    }

    public void Clear()
    {
        _head = 0;
        _count = 0;
    }
}
