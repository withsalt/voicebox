using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.AEC.DFSMN.Internal;

internal readonly record struct NearendVadNotification(VadSpeechEventKind Kind, AudioSegment SpeechSegment, AudioSegment ChunkSegment, TimeSpan Duration);
