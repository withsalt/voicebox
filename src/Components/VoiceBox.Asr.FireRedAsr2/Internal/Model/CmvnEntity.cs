namespace VoiceBox.Asr.FireRedAsr2.Internal.Model
{
    internal sealed record CmvnEntity(float[] NegativeMeans, float[] InverseStddevs)
    {
        public int Dim => NegativeMeans.Length;
    }
}
