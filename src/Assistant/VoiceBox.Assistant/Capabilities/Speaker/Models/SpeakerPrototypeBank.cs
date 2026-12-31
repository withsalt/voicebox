namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>鲁棒质心与有界代表原型集合。</summary>
internal sealed record SpeakerPrototypeBank(float[] Centroid, IReadOnlyList<SpeakerPrototype> Prototypes)
{
    public const int MinPrototypes = 2;

    public const int MaxPrototypes = 8;

    /// <summary>少于两个原型无法支撑 Top-2 共识规则，视为不可用。</summary>
    public bool IsUsable => Prototypes.Count >= MinPrototypes && Centroid.Length > 0;
}