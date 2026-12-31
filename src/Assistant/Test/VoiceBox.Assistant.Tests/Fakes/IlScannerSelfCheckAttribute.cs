namespace VoiceBox.Assistant.Tests.Fakes;

[AttributeUsage(AttributeTargets.Class)]
internal sealed class IlScannerSelfCheckAttribute(Type targetType) : Attribute
{
    public Type TargetType { get; } = targetType;
}
