namespace VoiceBox.Vad.FireRed;

internal interface IFireRedVadRunner : IDisposable
{
    float[] Run(float[][] fbankFrames);

    void ResetCaches();
}
