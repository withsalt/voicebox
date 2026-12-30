﻿using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Core.Services.VadService;

public interface IVoiceActivityDetectionService : IDisposable
{
    event EventHandler<VadSpeechEventArgs>? SpeechStarted;

    event EventHandler<VadSpeechEventArgs>? Speaking;

    event EventHandler<VadSpeechEventArgs>? SpeechEnded;

    event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated;

    void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment);

    void Reset();
}
