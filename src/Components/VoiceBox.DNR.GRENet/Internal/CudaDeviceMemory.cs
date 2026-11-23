using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceBox.DNR.GRENet.Internal;

internal static class CudaDeviceMemory
{
    private const string DriverLibrary = "VoiceBox.CudaDriver";
    private const int Success = 0;
    private const uint StreamNonBlocking = 1;
    private const uint EventDisableTiming = 2;

    static CudaDeviceMemory() => NativeLibrary.SetDllImportResolver(typeof(CudaDeviceMemory).Assembly, ResolveDriver);

    private static nint ResolveDriver(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != DriverLibrary)
        {
            return 0;
        }

        if (OperatingSystem.IsLinux())
        {
            return NativeLibrary.Load("libcuda.so.1", assembly, searchPath);
        }

        if (OperatingSystem.IsWindows())
        {
            return NativeLibrary.Load("nvcuda.dll", assembly, DllImportSearchPath.System32);
        }

        throw new PlatformNotSupportedException("The GRE-Net CUDA runner requires Windows or Linux with an NVIDIA driver.");
    }

    public static (int Device, nint Context) RetainPrimaryContext(int deviceId)
    {
        Check(CuInit(0), "cuInit");
        Check(CuDeviceGet(out int device, deviceId), "cuDeviceGet");
        Check(CuDevicePrimaryCtxRetain(out nint context, device), "cuDevicePrimaryCtxRetain");
        return (device, context);
    }

    public static void ReleasePrimaryContext(int device) => _ = CuDevicePrimaryCtxRelease(device);

    public static nint GetAllocationContext(ulong pointer)
    {
        const int contextAttribute = 1;
        Check(CuPointerGetAttribute(out nint context, contextAttribute, pointer), "cuPointerGetAttribute");
        return context;
    }

    public readonly ref struct ContextScope
    {
        public ContextScope(nint context) => Check(CuCtxPushCurrent(context), "cuCtxPushCurrent");

        public void Dispose() => _ = CuCtxPopCurrent(out _);
    }

    public static bool TryPushContext(nint context) => CuCtxPushCurrent(context) == Success;

    public static void PopContextNoThrow() => _ = CuCtxPopCurrent(out _);

    public static nint CreateNonBlockingStream()
    {
        Check(CuStreamCreate(out nint stream, StreamNonBlocking), "cuStreamCreate");
        return stream;
    }

    public static void DestroyStream(nint stream) => _ = CuStreamDestroy(stream);

    public static void SynchronizeStream(nint stream) => Check(CuStreamSynchronize(stream), "cuStreamSynchronize");

    public static void TrySynchronizeStream(nint stream) => _ = CuStreamSynchronize(stream);

    public static nint CreateEvent()
    {
        Check(CuEventCreate(out nint ev, EventDisableTiming), "cuEventCreate");
        return ev;
    }

    public static void DestroyEvent(nint ev) => _ = CuEventDestroy(ev);

    public static void RecordEvent(nint ev, nint stream) => Check(CuEventRecord(ev, stream), "cuEventRecord");

    public static void SynchronizeEvent(nint ev) => Check(CuEventSynchronize(ev), "cuEventSynchronize");

    public static nint AllocPinnedHost(nuint byteCount)
    {
        Check(CuMemAllocHost(out nint pointer, byteCount), "cuMemAllocHost");
        return pointer;
    }

    public static void FreePinnedHost(nint pointer) => _ = CuMemFreeHost(pointer);

    public static void FinishClearing() => Check(CuStreamSynchronize(0), "cuStreamSynchronize");

    public static unsafe ulong GetDevicePointer(Microsoft.ML.OnnxRuntime.OrtValue value)
    {
        Span<float> data = value.GetTensorMutableDataAsSpan<float>();
        ref float first = ref MemoryMarshal.GetReference(data);
        return (ulong)Unsafe.AsPointer(ref first);
    }

    public static unsafe void CopyHostToDevice(ulong destination, ReadOnlySpan<float> source)
    {
        if (source.IsEmpty)
        {
            return;
        }

        fixed (float* sourcePointer = source)
        {
            Check(CuMemcpyHtoD(destination, (nint)sourcePointer, (nuint)(source.Length * sizeof(float))), "cuMemcpyHtoD");
        }
    }

    public static void CopyHostToDeviceAsync(ulong destination, nint pinnedSource, nuint byteCount, nint stream)
    {
        Check(CuMemcpyHtoDAsync(destination, pinnedSource, byteCount, stream), "cuMemcpyHtoDAsync");
    }

    public static unsafe void CopyDeviceToHost(Span<float> destination, ulong source)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        fixed (float* destinationPointer = destination)
        {
            Check(CuMemcpyDtoH((nint)destinationPointer, source, (nuint)(destination.Length * sizeof(float))), "cuMemcpyDtoH");
        }
    }

    public static void CopyDeviceToHostAsync(nint pinnedDestination, ulong source, nuint byteCount, nint stream)
    {
        Check(CuMemcpyDtoHAsync(pinnedDestination, source, byteCount, stream), "cuMemcpyDtoHAsync");
    }

    public static void Clear(ulong destination, long byteCount)
    {
        Check(CuMemsetD8(destination, 0, (nuint)byteCount), "cuMemsetD8");
    }

    public static void ClearAsync(ulong destination, long byteCount, nint stream)
    {
        Check(CuMemsetD8Async(destination, 0, (nuint)byteCount, stream), "cuMemsetD8Async");
    }

    // Both allocations come from ORT rather than cuMemAllocPitch. Use the driver copy that accepts arbitrary pitches.
    [StructLayout(LayoutKind.Sequential)]
    internal struct RingCopy
    {
        private nuint _sourceX, _sourceY;
        private int _sourceType;
        private nint _sourceHost;
        private ulong _sourceDevice;
        private nint _sourceArray;
        private nuint _sourcePitch;
        private nuint _destinationX, _destinationY;
        private int _destinationType;
        private nint _destinationHost;
        private ulong _destinationDevice;
        private nint _destinationArray;
        private nuint _destinationPitch;
        private nuint _width, _height;

        public RingCopy(ulong frame, ulong ring, int rows, int slots, int channels)
        {
            const int deviceMemory = 2;
            _sourceType = _destinationType = deviceMemory;
            _sourceDevice = frame;
            _destinationDevice = ring;
            _sourcePitch = _width = checked((nuint)channels * sizeof(float));
            _destinationPitch = checked((nuint)slots * _width);
            _height = (nuint)rows;
        }

        public void Append()
        {
            Check(CuMemcpy2DUnaligned(in this), "cuMemcpy2DUnaligned");
            _destinationX = (_destinationX + _width) % _destinationPitch;
        }

        public void AppendAsync(nint stream)
        {
            Check(CuMemcpy2DAsync(in this, stream), "cuMemcpy2DAsync");
            _destinationX = (_destinationX + _width) % _destinationPitch;
        }

        public void Reset() => _destinationX = 0;
    }

    private static void Check(int result, string operation)
    {
        if (result != Success)
        {
            throw new InvalidOperationException($"CUDA {operation} failed with error code {result}.");
        }
    }

    [DllImport(DriverLibrary, EntryPoint = "cuInit")]
    private static extern int CuInit(uint flags);

    [DllImport(DriverLibrary, EntryPoint = "cuDeviceGet")]
    private static extern int CuDeviceGet(out int device, int ordinal);

    [DllImport(DriverLibrary, EntryPoint = "cuDevicePrimaryCtxRetain")]
    private static extern int CuDevicePrimaryCtxRetain(out nint context, int device);

    [DllImport(DriverLibrary, EntryPoint = "cuDevicePrimaryCtxRelease")]
    private static extern int CuDevicePrimaryCtxRelease(int device);

    [DllImport(DriverLibrary, EntryPoint = "cuStreamCreate")]
    private static extern int CuStreamCreate(out nint stream, uint flags);

    [DllImport(DriverLibrary, EntryPoint = "cuStreamDestroy_v2")]
    private static extern int CuStreamDestroy(nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuStreamSynchronize")]
    private static extern int CuStreamSynchronize(nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuEventCreate")]
    private static extern int CuEventCreate(out nint ev, uint flags);

    [DllImport(DriverLibrary, EntryPoint = "cuEventDestroy_v2")]
    private static extern int CuEventDestroy(nint ev);

    [DllImport(DriverLibrary, EntryPoint = "cuEventRecord")]
    private static extern int CuEventRecord(nint ev, nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuEventSynchronize")]
    private static extern int CuEventSynchronize(nint ev);

    [DllImport(DriverLibrary, EntryPoint = "cuMemAllocHost_v2")]
    private static extern int CuMemAllocHost(out nint pointer, nuint byteCount);

    [DllImport(DriverLibrary, EntryPoint = "cuMemFreeHost")]
    private static extern int CuMemFreeHost(nint pointer);

    [DllImport(DriverLibrary, EntryPoint = "cuMemcpy2DUnaligned_v2")]
    private static extern int CuMemcpy2DUnaligned(in RingCopy copy);

    [DllImport(DriverLibrary, EntryPoint = "cuMemcpy2DAsync_v2")]
    private static extern int CuMemcpy2DAsync(in RingCopy copy, nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuMemcpyHtoD_v2")]
    private static extern int CuMemcpyHtoD(ulong destination, nint source, nuint byteCount);

    [DllImport(DriverLibrary, EntryPoint = "cuMemcpyHtoDAsync_v2")]
    private static extern int CuMemcpyHtoDAsync(ulong destination, nint source, nuint byteCount, nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuMemcpyDtoH_v2")]
    private static extern int CuMemcpyDtoH(nint destination, ulong source, nuint byteCount);

    [DllImport(DriverLibrary, EntryPoint = "cuMemcpyDtoHAsync_v2")]
    private static extern int CuMemcpyDtoHAsync(nint destination, ulong source, nuint byteCount, nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuMemsetD8_v2")]
    private static extern int CuMemsetD8(ulong destination, byte value, nuint byteCount);

    [DllImport(DriverLibrary, EntryPoint = "cuMemsetD8Async")]
    private static extern int CuMemsetD8Async(ulong destination, byte value, nuint byteCount, nint stream);

    [DllImport(DriverLibrary, EntryPoint = "cuPointerGetAttribute")]
    private static extern int CuPointerGetAttribute(out nint value, int attribute, ulong pointer);

    [DllImport(DriverLibrary, EntryPoint = "cuCtxPushCurrent_v2")]
    private static extern int CuCtxPushCurrent(nint context);

    [DllImport(DriverLibrary, EntryPoint = "cuCtxPopCurrent_v2")]
    private static extern int CuCtxPopCurrent(out nint context);
}
