using System.Runtime.InteropServices;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Realtime.Timeline
{
    /// <summary>
    /// Bounded capture-timeline reservoir. Snapshot requests are exact: data is never
    /// silently shifted to a newer retained tail, because that would authorize one
    /// speaker interval while replaying another interval to ASR.
    /// This type is deliberately unsynchronized: the near-end data plane serializes every access
    /// under its single state lock, and the standalone processed-timeline locator guards its own
    /// calls with its own lock.
    /// </summary>
    internal sealed class CaptureTimelineReservoir
    {
        private readonly float[] _buffer;
        private int _writeIndex;
        private int _count;
        private long _streamEpoch;
        private long _endSample;
        private bool _hasTimeline;

        public CaptureTimelineReservoir(int capacitySamples) => _buffer = capacitySamples <= 0 ? Array.Empty<float>() : new float[capacitySamples];

        /// <summary>Returns true when an existing timeline had to be discarded.</summary>
        public bool Add(ReadOnlySpan<float> audio, in CaptureRange sourceRange, bool hasDiscontinuity = false)
        {
            if (audio.Length != sourceRange.Length || !sourceRange.IsValid)
                throw new ArgumentException("Audio and capture source range must describe the same valid interval.");
            if (audio.IsEmpty)
                return false;

            bool resetExisting = _hasTimeline && (hasDiscontinuity || _streamEpoch != sourceRange.StreamEpoch || _endSample != sourceRange.StartSample);
            if (!_hasTimeline || resetExisting)
            {
                ClearLocked();
                _hasTimeline = true;
                _streamEpoch = sourceRange.StreamEpoch;
                _endSample = sourceRange.StartSample;
            }

            _endSample = sourceRange.EndSampleExclusive;
            if (_buffer.Length == 0)
                return resetExisting;

            if (audio.Length >= _buffer.Length)
            {
                audio[^_buffer.Length..].CopyTo(_buffer);
                _writeIndex = 0;
                _count = _buffer.Length;
                return resetExisting;
            }

            int first = Math.Min(audio.Length, _buffer.Length - _writeIndex);
            audio[..first].CopyTo(_buffer.AsSpan(_writeIndex, first));
            int remaining = audio.Length - first;
            if (remaining > 0)
                audio[first..].CopyTo(_buffer.AsSpan(0, remaining));
            _writeIndex = (_writeIndex + audio.Length) % _buffer.Length;
            _count = Math.Min(_buffer.Length, _count + audio.Length);
            return resetExisting;
        }

        public bool TryGetBounds(out long streamEpoch, out long retainedStartSample, out long endSample)
        {
            streamEpoch = _streamEpoch;
            endSample = _endSample;
            retainedStartSample = _endSample - _count;
            return _hasTimeline;
        }

        /// <summary>
        /// Checks the expected contiguous position first in O(audio.Length) so interior silence or
        /// constant chunks bind to their exact timeline slot instead of jumping to a silent tail,
        /// falling back to <see cref="TryLocate"/> only when the expected slot does not match.
        /// </summary>
        public bool TryLocateExpected(
            ReadOnlySpan<float> audio,
            long expectedStreamEpoch,
            long expectedStartSample,
            out long streamEpoch,
            out long startSample,
            out long endSample)
        {
            if (!audio.IsEmpty && _hasTimeline && _buffer.Length > 0 && expectedStreamEpoch == _streamEpoch)
            {
                long retainedStart = _endSample - _count;
                long expectedEnd = expectedStartSample + audio.Length;
                if (expectedStartSample >= retainedStart && expectedEnd <= _endSample)
                {
                    ReadOnlySpan<int> needle = MemoryMarshal.Cast<float, int>(audio);
                    int oldestIndex = (_writeIndex - _count + _buffer.Length) % _buffer.Length;
                    int offset = checked((int)(expectedStartSample - retainedStart));
                    int startIndex = (oldestIndex + offset) % _buffer.Length;
                    int firstLen = Math.Min(audio.Length, _buffer.Length - startIndex);
                    bool matched = MemoryMarshal.Cast<float, int>(_buffer.AsSpan(startIndex, firstLen)).SequenceEqual(needle.Slice(0, firstLen));
                    if (matched && firstLen < audio.Length)
                        matched = MemoryMarshal.Cast<float, int>(_buffer.AsSpan(0, audio.Length - firstLen)).SequenceEqual(needle.Slice(firstLen));

                    if (matched)
                    {
                        streamEpoch = _streamEpoch;
                        startSample = expectedStartSample;
                        endSample = expectedEnd;
                        return true;
                    }
                }
            }

            return TryLocate(audio, out streamEpoch, out startSample, out endSample);
        }

        /// <summary>
        /// Locates an unchanged VAD output chunk in the retained main stream. VAD can
        /// emit pre-roll or an internal frame before the end of the current Predict call,
        /// so assuming every notification is the current reservoir tail is not aligned.
        /// The newest exact occurrence wins when repeated samples are ambiguous.
        /// </summary>
        public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
        {
            streamEpoch = 0;
            startSample = 0;
            endSample = 0;
            if (audio.IsEmpty || !_hasTimeline || audio.Length > _count || _buffer.Length == 0)
                return false;

            ReadOnlySpan<int> needle = MemoryMarshal.Cast<float, int>(audio);
            int oldestIndex = (_writeIndex - _count + _buffer.Length) % _buffer.Length;
            int firstLen = Math.Min(_count, _buffer.Length - oldestIndex);
            int secondLen = _count - firstLen;
            ReadOnlySpan<int> firstSeg = MemoryMarshal.Cast<float, int>(_buffer.AsSpan(oldestIndex, firstLen));

            int foundOffset = -1;
            if (secondLen == 0)
            {
                foundOffset = LastIndexOfSequence(firstSeg, needle);
            }
            else
            {
                ReadOnlySpan<int> secondSeg = MemoryMarshal.Cast<float, int>(_buffer.AsSpan(0, secondLen));
                if (secondLen >= needle.Length)
                {
                    int tailPos = LastIndexOfSequence(secondSeg, needle);
                    if (tailPos >= 0)
                        foundOffset = firstLen + tailPos;
                }

                if (foundOffset < 0)
                {
                    int maxCrossOffset = Math.Min(firstLen - 1, _count - needle.Length);
                    int minCrossOffset = Math.Max(0, firstLen - needle.Length + 1);
                    int firstNeedle = needle[0];
                    int lastNeedle = needle[^1];
                    for (int offset = maxCrossOffset; offset >= minCrossOffset; offset--)
                    {
                        int leftLen = firstLen - offset;
                        int rightLen = needle.Length - leftLen;
                        if (firstSeg[offset] == firstNeedle &&
                            secondSeg[rightLen - 1] == lastNeedle &&
                            firstSeg.Slice(offset, leftLen).SequenceEqual(needle.Slice(0, leftLen)) &&
                            secondSeg.Slice(0, rightLen).SequenceEqual(needle.Slice(leftLen)))
                        {
                            foundOffset = offset;
                            break;
                        }
                    }
                }

                if (foundOffset < 0 && firstLen >= needle.Length)
                    foundOffset = LastIndexOfSequence(firstSeg, needle);
            }

            if (foundOffset < 0)
                return false;

            streamEpoch = _streamEpoch;
            startSample = _endSample - _count + foundOffset;
            endSample = startSample + audio.Length;
            return true;
        }

        public IReadOnlyList<float[]> SnapshotLast(int maxSamples)
        {
            if (maxSamples <= 0)
                return [];
            return SnapshotLocked(_endSample - Math.Min(maxSamples, _count));
        }

        public bool TrySnapshotFrom(long streamEpoch, long startSample, int maxSamples, out IReadOnlyList<float[]> audio)
        {
            audio = [];
            if (startSample < 0 || maxSamples <= 0)
                return false;

            long retainedStart = _endSample - _count;
            long length = _endSample - startSample;
            if (!_hasTimeline || streamEpoch != _streamEpoch || startSample < retainedStart || startSample > _endSample || length > maxSamples)
            {
                return false;
            }

            audio = SnapshotLocked(startSample);
            return true;
        }

        /// <summary>
        /// Copies one exact capture-timeline interval. Unlike <see cref="TrySnapshotFrom"/>,
        /// later retained samples do not make a bounded interval unavailable.
        /// </summary>
        public bool TrySnapshotRange(long streamEpoch, long startSample, long endSampleExclusive, out float[] audio)
        {
            audio = [];
            if (startSample < 0 || endSampleExclusive <= startSample)
                return false;

            long retainedStart = _endSample - _count;
            if (!_hasTimeline || streamEpoch != _streamEpoch || startSample < retainedStart || endSampleExclusive > _endSample)
            {
                return false;
            }

            int take = checked((int)(endSampleExclusive - startSample));
            audio = new float[take];
            int oldestIndex = (_writeIndex - _count + _buffer.Length) % _buffer.Length;
            int offset = checked((int)(startSample - retainedStart));
            int start = (oldestIndex + offset) % _buffer.Length;
            int first = Math.Min(take, _buffer.Length - start);
            Array.Copy(_buffer, start, audio, 0, first);
            // first is bounded by take; a non-equal value is exactly the wrap case.
            if (take != first)
                Array.Copy(_buffer, 0, audio, first, take - first);
            return true;
        }

        public void Clear() => ClearLocked();

        private IReadOnlyList<float[]> SnapshotLocked(long startSample)
        {
            int take = checked((int)Math.Max(0, _endSample - startSample));
            if (take <= 0)
                return [];

            var result = new float[take];
            long retainedStart = _endSample - _count;
            int oldestIndex = (_writeIndex - _count + _buffer.Length) % _buffer.Length;
            int offset = checked((int)(startSample - retainedStart));
            int start = (oldestIndex + offset) % _buffer.Length;
            int first = Math.Min(take, _buffer.Length - start);
            Array.Copy(_buffer, start, result, 0, first);
            if (take > first)
                Array.Copy(_buffer, 0, result, first, take - first);
            return [result];
        }

        private void ClearLocked()
        {
            _writeIndex = 0;
            _count = 0;
            _streamEpoch = 0;
            _endSample = 0;
            _hasTimeline = false;
        }

        private static int LastIndexOfSequence(ReadOnlySpan<int> haystack, ReadOnlySpan<int> needle)
        {
            if (needle.Length == 1)
                return haystack.LastIndexOf(needle[0]);

            int anchorIdx = 0;
            if (needle[0] == 0)
            {
                if (needle[^1] != 0)
                {
                    anchorIdx = needle.Length - 1;
                }
                else
                {
                    for (int i = 1; i < needle.Length - 1; i++)
                    {
                        if (needle[i] != 0)
                        {
                            anchorIdx = i;
                            break;
                        }
                    }
                }
            }
            int anchorVal = needle[anchorIdx];
            int limit = haystack.Length - needle.Length + 1;
            while (limit > 0)
            {
                int relPos = haystack.Slice(anchorIdx, limit).LastIndexOf(anchorVal);
                if (relPos < 0)
                    return -1;
                if (haystack.Slice(relPos, needle.Length).SequenceEqual(needle))
                    return relPos;
                limit = relPos;
            }
            return -1;
        }
    }
}
