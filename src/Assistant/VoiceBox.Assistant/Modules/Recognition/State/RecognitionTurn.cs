using VoiceBox.Assistant.Modules.Recognition.Controllers;

namespace VoiceBox.Assistant.Modules.Recognition.State;

/// <summary>
/// Per-turn aggregate owned by <see cref="RecognitionPipeline"/> and guarded solely by its module lock.
/// Consolidates pre-session feeder audio, capture-phase state, and the active provider session.
/// </summary>
internal sealed class RecognitionTurn
{
    public Queue<float[]> FeederPending { get; } = new();

    public RecognitionCaptureState? Capture { get; set; }

    public RecognitionSession? Session { get; set; }

    public bool IsEmpty => Session is null && FeederPending.Count == 0 && Capture is null;

    public RecognitionCaptureState GetOrCreateCapture() => Capture ??= new RecognitionCaptureState();
}
