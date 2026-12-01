using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Models
{
    /// <summary>
    /// Resolves the runtime capture/playback format and performs duration/sample conversions in one place.
    /// </summary>
    internal sealed class AssistantAudioFormat
    {
        private readonly IAssistantAudioInput _input;
        private readonly int _fallbackSampleRate;
        private readonly int _fallbackChannels;

        public AssistantAudioFormat(IAssistantAudioInput input, int fallbackSampleRate, int fallbackChannels)
        {
            _input = input ?? throw new ArgumentNullException(nameof(input));
            _fallbackSampleRate = fallbackSampleRate;
            _fallbackChannels = Math.Max(1, fallbackChannels);
        }

        public int AudioSampleRate => _input.SampleRate is > 0 and <= int.MaxValue ? (int)_input.SampleRate : _fallbackSampleRate;

        public int AudioChannels => _input.ChannelCount is > 0 and <= int.MaxValue ? (int)_input.ChannelCount : _fallbackChannels;

        public int WakeupSampleRate => AudioSampleRate;

        public int WakeupChannels => AudioChannels;

        public int SamplesFromMillisecondsToInt32(int milliseconds, int sampleRate, int channels)
        {
            long samples = SamplesFromMilliseconds(milliseconds, sampleRate, channels);
            return samples > int.MaxValue ? int.MaxValue : (int)samples;
        }

        public double SamplesToMilliseconds(long samples)
        {
            int sampleRate = AudioSampleRate;
            int channels = AudioChannels;
            if (samples <= 0 || sampleRate <= 0 || channels <= 0)
                return 0;

            return samples * 1000d / sampleRate / channels;
        }

        public static long SamplesFromMilliseconds(int milliseconds, int sampleRate, int channels)
        {
            if (milliseconds <= 0 || sampleRate <= 0 || channels <= 0)
                return 0;

            return (long)milliseconds * sampleRate * channels / 1000;
        }
    }
}
