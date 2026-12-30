using VoiceBox.Core.Onnx;
using VoiceBox.Dnr.GRENet.Models;

namespace VoiceBox.Dnr.GRENet.Internal;

internal static class GRENetOnnxRunnerFactory
{
    public static IGRENetOnnxRunner Create(string modelPath, GRENetOptions options)
        => options.ExecutionProvider switch
        {
            OnnxExecutionProvider.Cpu => new GRENetCpuOnnxRunner(modelPath, options),
            OnnxExecutionProvider.Cuda => new GRENetCudaOnnxRunner(modelPath, options),
            _ => throw new NotSupportedException(
                $"GRENetDnrService supports CPU and CUDA execution providers only, got {options.ExecutionProvider}."),
        };
}
