using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Buffering;

/// <summary>
/// 有界延迟语段环形缓冲与直通汇聚绑定器（默认 4096 槽，零 PCM 堆拷贝）。
/// 在识别会话挂载前缓存预准入语段描述符，挂载时原子排空并切入 <see cref="IAudioSegmentSink"/> 直通写路径。
/// 调用方通过外部单锁串行访问（或单线程调用），内部无隐式锁嵌套。
/// </summary>
internal sealed class UtteranceSegmentBuffer
{
    public const int DefaultCapacity = 4096;

    private readonly DeferredSpeakingSegment[] _ring;
    private int _head;
    private int _count;
    private IAudioSegmentSink? _directSink;
    private long _directOwnerTurnId;
    private long _directEpoch;
    private long _directUtteranceId;

    public UtteranceSegmentBuffer(int capacity = DefaultCapacity)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
        _ring = new DeferredSpeakingSegment[capacity];
    }

    public int Capacity => _ring.Length;

    public int Count => _count;

    public bool HasDirectSink => _directSink is not null;

    public long DirectOwnerTurnId => _directOwnerTurnId;

    public bool TryWriteOrBuffer(
        long admissionEpoch,
        long utteranceId,
        bool inSpeech,
        in AudioSegment segment,
        out bool directAttempted,
        out bool directOverflow,
        out bool deferredOverflow,
        out long directOwnerTurnId)
    {
        directAttempted = false;
        directOverflow = false;
        deferredOverflow = false;
        directOwnerTurnId = 0;

        if (_directSink is { } sink && _directEpoch == admissionEpoch && _directUtteranceId == utteranceId && inSpeech)
        {
            directAttempted = true;
            directOwnerTurnId = _directOwnerTurnId;
            directOverflow = !sink.TryWriteSegment(in segment);
            return !directOverflow;
        }

        if (_count < _ring.Length)
        {
            Enqueue(new DeferredSpeakingSegment(admissionEpoch, utteranceId, segment));
            return true;
        }

        deferredOverflow = true;
        return false;
    }

    public bool AttachDirectSink(
        IAudioSegmentSink sink,
        long ownerTurnId,
        long admissionEpoch,
        long utteranceId,
        long currentAdmissionEpoch,
        long currentUtteranceId,
        bool inSpeech,
        bool sinkIsClosing)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (sinkIsClosing)
            return true;

        while (TryPeek(out DeferredSpeakingSegment head))
        {
            if (head.AdmissionEpoch > admissionEpoch)
                break;

            if (head.AdmissionEpoch < admissionEpoch || head.UtteranceId < utteranceId)
            {
                Dequeue();
                continue;
            }

            if (head.UtteranceId > utteranceId)
                break;

            Dequeue();
            AudioSegment segment = head.Segment;
            if (!sink.TryWriteSegment(in segment))
                return false;
        }

        if (currentAdmissionEpoch == admissionEpoch && currentUtteranceId == utteranceId && inSpeech)
        {
            _directSink = sink;
            _directOwnerTurnId = ownerTurnId;
            _directEpoch = admissionEpoch;
            _directUtteranceId = utteranceId;
        }

        return true;
    }

    public void ClearDirectSink(long ownerTurnId = 0)
    {
        if (ownerTurnId == 0 || _directOwnerTurnId == ownerTurnId)
        {
            _directSink = null;
            _directOwnerTurnId = 0;
            _directEpoch = 0;
            _directUtteranceId = 0;
        }
    }

    public bool TryReadAdmitted(long currentAdmissionEpoch, long maxUtteranceId, out AudioSegment segment)
    {
        while (TryPeek(out DeferredSpeakingSegment head))
        {
            if (head.AdmissionEpoch > currentAdmissionEpoch)
                break;

            if (head.AdmissionEpoch < currentAdmissionEpoch || (maxUtteranceId > 0 && head.UtteranceId < maxUtteranceId))
            {
                Dequeue();
                continue;
            }

            if (head.UtteranceId > maxUtteranceId)
                break;

            Dequeue();
            segment = head.Segment;
            return true;
        }

        segment = AudioSegment.Empty;
        return false;
    }

    public bool HasDeferredFor(long currentAdmissionEpoch, long maxUtteranceId)
    {
        for (int i = 0; i < _count; i++)
        {
            DeferredSpeakingSegment item = _ring[(_head + i) % _ring.Length];
            if (item.AdmissionEpoch > currentAdmissionEpoch)
                return false;
            if (item.AdmissionEpoch < currentAdmissionEpoch)
                continue;
            if (item.UtteranceId > maxUtteranceId)
                return false;
            if (maxUtteranceId <= 0 || item.UtteranceId == maxUtteranceId)
                return true;
        }

        return false;
    }

    public void ClearAll()
    {
        ClearDirectSink();
        if (_count > 0)
        {
            Array.Clear(_ring, 0, _ring.Length);
            _head = 0;
            _count = 0;
        }
    }

    private void Enqueue(in DeferredSpeakingSegment item)
    {
        int tail = (_head + _count) % _ring.Length;
        _ring[tail] = item;
        _count++;
    }

    private bool TryPeek(out DeferredSpeakingSegment item)
    {
        if (_count == 0)
        {
            item = default;
            return false;
        }

        item = _ring[_head];
        return true;
    }

    private void Dequeue()
    {
        _ring[_head] = default;
        _head = (_head + 1) % _ring.Length;
        _count--;
    }
}
