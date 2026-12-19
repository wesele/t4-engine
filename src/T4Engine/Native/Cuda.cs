using System.Reflection;
using System.Runtime.InteropServices;

namespace T4Engine.Native;

public readonly struct KArg
{
    public readonly long Raw;
    private KArg(long raw) { Raw = raw; }
    public static implicit operator KArg(IntPtr p) => new(p.ToInt64());
    public static implicit operator KArg(int i) => new(unchecked((uint)i));
    public static implicit operator KArg(uint u) => new(u);
    public static implicit operator KArg(float f) => new(unchecked((uint)BitConverter.SingleToInt32Bits(f)));
    public static implicit operator KArg(long l) => new(l);
}

public sealed class CudaException : Exception
{
    public int Code;
    public CudaException(string what, int code) : base($"CUDA {what} failed with error {code}") { Code = code; }
}

public sealed unsafe class Cuda : IDisposable
{
    // ---- driver ----
    private const string CudaLib = "nvcuda";
    [DllImport(CudaLib)] private static extern int cuInit(uint flags);
    [DllImport(CudaLib)] private static extern int cuDeviceGet(out IntPtr dev, int ordinal);
    [DllImport(CudaLib)] private static extern int cuDeviceGetName(byte[] name, int len, IntPtr dev);
    [DllImport(CudaLib)] private static extern int cuDeviceGetAttribute(out int val, int attr, IntPtr dev);
    [DllImport(CudaLib)] private static extern int cuDeviceGetCount(out int count);
    [DllImport(CudaLib)] private static extern int cuCtxCreate_v2(out IntPtr ctx, uint flags, IntPtr dev);
    [DllImport(CudaLib)] private static extern int cuCtxSetCurrent(IntPtr ctx);
    [DllImport(CudaLib)] private static extern int cuCtxPopCurrent(out IntPtr popped);
    [DllImport(CudaLib)] private static extern int cuMemAlloc_v2(out IntPtr ptr, UIntPtr size);
    [DllImport(CudaLib)] private static extern int cuMemFree_v2(IntPtr ptr);
    [DllImport(CudaLib)] private static extern int cuMemcpyHtoD_v2(IntPtr dst, IntPtr src, UIntPtr count);
    [DllImport(CudaLib)] private static extern int cuMemcpyDtoH_v2(IntPtr dst, IntPtr src, UIntPtr count);
    [DllImport(CudaLib)] private static extern int cuMemcpyDtoD_v2(IntPtr dst, IntPtr src, UIntPtr count);
    [DllImport(CudaLib)] private static extern int cuMemcpyDtoDAsync_v2(IntPtr dst, IntPtr src, UIntPtr count, IntPtr hStream);
    [DllImport(CudaLib)] private static extern int cuMemcpyPeer(void* dst, int dstDev, void* src, int srcDev, UIntPtr count);
    [DllImport(CudaLib)] private static extern int cuModuleLoadData(out IntPtr mod, IntPtr image);
    [DllImport(CudaLib)] private static extern int cuModuleUnload(IntPtr mod);
    [DllImport(CudaLib)] private static extern int cuModuleGetFunction(out IntPtr fn, IntPtr mod, [MarshalAs(UnmanagedType.LPStr)] string name);
    [DllImport(CudaLib)] private static extern int cuLaunchKernel(IntPtr fn, uint gx, uint gy, uint gz, uint bx, uint by, uint bz, uint shared, IntPtr stream, IntPtr* kernelParams, IntPtr extra);
    [DllImport(CudaLib)] private static extern int cuStreamCreate(out IntPtr stream, uint flags);
    [DllImport(CudaLib)] private static extern int cuStreamCreateWithPriority(out IntPtr stream, uint flags, int priority);
    [DllImport(CudaLib)] private static extern int cuCtxGetStreamPriorityRange(out int leastPriority, out int greatestPriority);
    [DllImport(CudaLib)] private static extern int cuStreamSynchronize(IntPtr stream);
    [DllImport(CudaLib)] private static extern int cuStreamDestroy_v2(IntPtr stream);
    [DllImport(CudaLib)] private static extern int cuCtxSynchronize();
    [DllImport(CudaLib)] private static extern int cuCtxDestroy_v2(IntPtr ctx);
    [DllImport(CudaLib)] private static extern int cuFuncSetAttribute(IntPtr func, int attrib, int value);
    [DllImport(CudaLib)] private static extern int cuStreamBeginCapture_v2(IntPtr stream, int mode);
    [DllImport(CudaLib)] private static extern int cuStreamEndCapture(IntPtr stream, out IntPtr graph);
    [DllImport(CudaLib)] private static extern int cuGraphInstantiateWithFlags(out IntPtr graphExec, IntPtr graph, ulong flags);
    [DllImport(CudaLib)] private static extern int cuGraphLaunch(IntPtr graphExec, IntPtr stream);
    [DllImport(CudaLib)] private static extern int cuGraphDestroy(IntPtr graph);
    [DllImport(CudaLib)] private static extern int cuGraphExecDestroy(IntPtr graphExec);
    [DllImport(CudaLib)] private static extern int cuEventCreate(out IntPtr ev, uint flags);
    [DllImport(CudaLib)] private static extern int cuEventRecord(IntPtr ev, IntPtr stream);
    [DllImport(CudaLib)] private static extern int cuStreamWaitEvent(IntPtr stream, IntPtr ev, uint flags);
    [DllImport(CudaLib)] private static extern int cuEventSynchronize(IntPtr ev);
    [DllImport(CudaLib)] private static extern int cuEventElapsedTime(out float ms, IntPtr start, IntPtr end);
    [DllImport(CudaLib)] private static extern int cuEventDestroy(IntPtr ev);
    [DllImport(CudaLib)] private static extern int cuMemsetD8_v2(IntPtr dst, byte v, UIntPtr count);
    [DllImport(CudaLib)] private static extern int cuMemsetD32Async(IntPtr dst, uint ui, UIntPtr count, IntPtr stream);
    [DllImport(CudaLib)] private static extern int cuMemGetInfo_v2(ref UIntPtr free, ref UIntPtr total);
    [DllImport(CudaLib)] private static extern int cuDeviceCanAccessPeer(out int canAccessPeer, IntPtr dev, IntPtr peerDev);
    [DllImport(CudaLib)] private static extern int cuCtxEnablePeerAccess(IntPtr peerCtx, uint flags);
    [DllImport(CudaLib)] private static extern int cuMemcpyPeerAsync(IntPtr dstDevice, IntPtr dstCtx, IntPtr srcDevice, IntPtr srcCtx, UIntPtr byteCount, IntPtr hStream);
    [DllImport(CudaLib)] private static extern int cuMemcpyHtoDAsync_v2(IntPtr dstDevice, IntPtr srcHost, UIntPtr byteCount, IntPtr hStream);
    [DllImport(CudaLib)] private static extern int cuMemcpyDtoHAsync_v2(IntPtr dstHost, IntPtr srcDevice, UIntPtr byteCount, IntPtr hStream);
    [DllImport(CudaLib)] private static extern int cuMemHostAlloc(out IntPtr pp, UIntPtr bytesize, uint flags);
    [DllImport(CudaLib)] private static extern int cuMemFreeHost(IntPtr p);
    [DllImport(CudaLib)] private static extern int cuMemHostGetDevicePointer_v2(out IntPtr pdptr, IntPtr p, uint flags);
    [DllImport(CudaLib)] private static extern int cuAddr32IsFree(IntPtr addr);
    [DllImport(CudaLib)] private static extern int cuMemAddressReserve(out IntPtr ptr, UIntPtr size, UIntPtr alignment, IntPtr addr, ulong flags);

    // ---- NVRTC ----
    private const string NvrtcLib = "nvrtc";
    [DllImport(NvrtcLib, EntryPoint = "nvrtcVersion")] private static extern int nvrtcVersion(out int maj, out int min);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcCreateProgram")] private static extern int nvrtcCreateProgram(ref IntPtr prog, [MarshalAs(UnmanagedType.LPStr)] string src, [MarshalAs(UnmanagedType.LPStr)] string name, int numHeaders, IntPtr headers, IntPtr includeNames);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcCompileProgram", CharSet = CharSet.Ansi)] private static extern int nvrtcCompileProgram(IntPtr prog, int numOptions, [MarshalAs(UnmanagedType.LPArray, ArraySubType = UnmanagedType.LPStr)] string[] options);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcGetProgramLogSize")] private static extern int nvrtcGetProgramLogSize(IntPtr prog, out nuint logSize);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcGetProgramLog", CharSet = CharSet.Ansi)] private static extern int nvrtcGetProgramLog(IntPtr prog, IntPtr log);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcGetCUBINSize")] private static extern int nvrtcGetCUBINSize(IntPtr prog, out nuint size);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcGetCUBIN")] private static extern int nvrtcGetCUBIN(IntPtr prog, IntPtr image);
    [DllImport(NvrtcLib, EntryPoint = "nvrtcDestroyProgram")] private static extern int nvrtcDestroyProgram(ref IntPtr prog);

    // ---- cuBLAS ----
    private const string CublasLib = "cublas";
    [DllImport(CublasLib)] private static extern int cublasCreate_v2(out IntPtr handle);
    [DllImport(CublasLib)] private static extern int cublasDestroy_v2(IntPtr handle);
    [DllImport(CublasLib)] private static extern int cublasSetStream_v2(IntPtr handle, IntPtr stream);
    [DllImport(CublasLib)] private static extern int cublasHgemm(IntPtr handle, int transA, int transB, int m, int n, int k, ref ushort alpha, IntPtr A, int lda, IntPtr B, int ldb, ref ushort beta, IntPtr C, int ldc);
    [DllImport(CublasLib)] private static extern int cublasGemmEx(IntPtr handle, int transA, int transB, int m, int n, int k,
        ref float alpha, IntPtr A, int Atype, int lda, IntPtr B, int Btype, int ldb,
        ref float beta, IntPtr C, int Ctype, int ldc, int computeType, int algo);
    [DllImport(CublasLib)] private static extern int cublasGemmStridedBatchedEx(IntPtr handle, int transA, int transB, int m, int n, int k,
        ref float alpha, IntPtr A, int Atype, int lda, long strideA, IntPtr B, int Btype, int ldb, long strideB,
        ref float beta, IntPtr C, int Ctype, int ldc, long strideC, int batchCount, int computeType, int algo);
    // Integer-compute variant (alpha/beta are int32 for CUBLAS_COMPUTE_32I).
    [DllImport(CublasLib, EntryPoint = "cublasGemmEx")] private static extern int cublasGemmExInt(IntPtr handle, int transA, int transB, int m, int n, int k,
        ref int alpha, IntPtr A, int Atype, int lda, IntPtr B, int Btype, int ldb,
        ref int beta, IntPtr C, int Ctype, int ldc, int computeType, int algo);

    public IntPtr Device;
    public IntPtr Ctx;
    public IntPtr Stream;
    /// <summary>Side stream used to overlap memory-bound dequant kernels with the
    /// compute-bound cuBLAS GEMMs on <see cref="Stream"/> (double-buffered scratch,
    /// cross-stream event sync). Every side-stream task is transitively consumed by
    /// a main-stream dependency, so Stream synchronization still covers all work.</summary>
    public IntPtr Stream2;
    public IntPtr Blas;
    public string Name;
    public int SmVersion;   // e.g. 75
    public int SmCount;
    public UIntPtr MemFree;
    public UIntPtr MemTotal;

    private readonly List<IntPtr> _modules = new();
    private readonly List<IntPtr> _allocs = new();

    private static readonly object _resolverLock = new();
    private static bool _resolverInstalled;
    private static string _nvrtcSearchDir;
    private static string _cublasSearchDir;

    private static void EnsureNativeResolver()
    {
        lock (_resolverLock)
        {
            if (_resolverInstalled) return;
            NativeLibrary.SetDllImportResolver(typeof(Cuda).Assembly, ResolveNativeLibrary);
            _resolverInstalled = true;
        }
    }

    private static IntPtr ResolveNativeLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != CudaLib && libraryName != NvrtcLib && libraryName != CublasLib)
            return IntPtr.Zero;

        var candidates = new List<string>();
        if (OperatingSystem.IsWindows())
        {
            if (libraryName == CudaLib)
            {
                candidates.Add("nvcuda.dll");
            }
            else if (libraryName == NvrtcLib)
            {
                if (!string.IsNullOrEmpty(_nvrtcSearchDir))
                {
                    candidates.Add(Path.Combine(_nvrtcSearchDir, "bin", "nvrtc64_120_0.dll"));
                    candidates.Add(Path.Combine(_nvrtcSearchDir, "nvrtc64_120_0.dll"));
                }
                candidates.Add("nvrtc64_120_0.dll");
                candidates.Add("nvrtc64_130_0.dll");
            }
            else if (libraryName == CublasLib)
            {
                if (!string.IsNullOrEmpty(_cublasSearchDir))
                {
                    candidates.Add(Path.Combine(_cublasSearchDir, "bin", "cublas64_12.dll"));
                    candidates.Add(Path.Combine(_cublasSearchDir, "cublas64_12.dll"));
                }
                candidates.Add("cublas64_12.dll");
                candidates.Add("cublas64_13.dll");
            }
        }
        else
        {
            var libDirs = new List<string>();
            void AddDir(string dir)
            {
                if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir) && !libDirs.Contains(dir))
                    libDirs.Add(dir);
            }
            if (libraryName == NvrtcLib && !string.IsNullOrEmpty(_nvrtcSearchDir))
            {
                AddDir(Path.Combine(_nvrtcSearchDir, "lib"));
                AddDir(Path.Combine(_nvrtcSearchDir, "lib64"));
                AddDir(_nvrtcSearchDir);
            }
            if (libraryName == CublasLib && !string.IsNullOrEmpty(_cublasSearchDir))
            {
                AddDir(Path.Combine(_cublasSearchDir, "lib"));
                AddDir(Path.Combine(_cublasSearchDir, "lib64"));
                AddDir(_cublasSearchDir);
            }
            foreach (var envVar in new[] { "T4_CUDA_HOME", "CUDA_HOME", "CUDA_PATH" })
            {
                var root = Environment.GetEnvironmentVariable(envVar);
                if (!string.IsNullOrEmpty(root))
                {
                    AddDir(Path.Combine(root, "lib64"));
                    AddDir(Path.Combine(root, "targets", "x86_64-linux", "lib"));
                }
            }
            AddDir("/usr/local/nvidia/lib64");
            AddDir("/usr/local/cuda/lib64");
            AddDir("/usr/local/cuda/targets/x86_64-linux/lib");
            AddDir("/usr/lib/x86_64-linux-gnu");
            AddDir("/usr/lib64");

            string[] names = libraryName switch
            {
                CudaLib => new[] { "libcuda.so.1", "libcuda.so" },
                NvrtcLib => new[] { "libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so" },
                CublasLib => new[] { "libcublas.so.12", "libcublas.so.13", "libcublas.so" },
                _ => Array.Empty<string>(),
            };
            candidates.AddRange(names);
            foreach (var dir in libDirs)
                foreach (var n in names)
                    candidates.Add(Path.Combine(dir, n));
        }

        foreach (var cand in candidates)
        {
            if (NativeLibrary.TryLoad(cand, assembly, searchPath, out IntPtr handle))
                return handle;
        }
        return IntPtr.Zero;
    }

    public static Cuda Create(int deviceOrdinal = 0, string nvrtcDir = null, string cublasDir = null)
    {
        if (!string.IsNullOrEmpty(nvrtcDir)) _nvrtcSearchDir = nvrtcDir;
        if (!string.IsNullOrEmpty(cublasDir)) _cublasSearchDir = cublasDir;
        EnsureNativeResolver();

        if (OperatingSystem.IsWindows() && nvrtcDir != null)
        {
            var nvrtcBin = Path.Combine(nvrtcDir, "bin");
            var cublasBin = cublasDir != null ? Path.Combine(cublasDir, "bin") : nvrtcBin;
            Environment.SetEnvironmentVariable("PATH", nvrtcBin + ";" + cublasBin + ";" + Environment.GetEnvironmentVariable("PATH"));
        }
        int err = cuInit(0);
        if (err != 0) throw new CudaException("cuInit", err);
        int devCount; cuDeviceGetCount(out devCount);
        if (devCount <= deviceOrdinal) throw new CudaException("cuDeviceGetCount", devCount);
        var c = new Cuda();
        err = cuDeviceGet(out c.Device, deviceOrdinal);
        if (err != 0) throw new CudaException("cuDeviceGet", err);
        byte[] nb = new byte[100];
        cuDeviceGetName(nb, 100, c.Device);
        c.Name = System.Text.Encoding.ASCII.GetString(nb).TrimEnd('\0');
        cuDeviceGetAttribute(out int ccMajor, 75, c.Device);
        cuDeviceGetAttribute(out int ccMinor, 76, c.Device);
        cuDeviceGetAttribute(out c.SmCount, 16, c.Device);
        c.SmVersion = ccMajor * 10 + ccMinor;
        err = cuCtxCreate_v2(out c.Ctx, 0x01 /*CU_CTX_SCHED_SPIN*/, c.Device);
        if (err != 0) throw new CudaException("cuCtxCreate", err);
        err = cuStreamCreate(out c.Stream, 0);
        if (err != 0) throw new CudaException("cuStreamCreate", err);
        // Side stream at the highest available priority: its (memory-bound) dequant
        // blocks should claim SM slots as GEMM blocks retire, instead of starving.
        cuCtxGetStreamPriorityRange(out int leastP, out int greatestP);
        if (Environment.GetEnvironmentVariable("T4_DBG") == "1")
            Console.Error.WriteLine($"[init] stream priority range [{leastP}, {greatestP}]");
        err = cuStreamCreateWithPriority(out c.Stream2, 0, greatestP);
        if (err != 0) throw new CudaException("cuStreamCreateWithPriority", err);
        return c;
    }

    // ---- events (for GPU-time benchmarking) ----
    public IntPtr CreateEvent()
    {
        int err = cuEventCreate(out IntPtr ev, 0 /*CU_EVENT_DEFAULT*/);
        if (err != 0) throw new CudaException("cuEventCreate", err);
        return ev;
    }

    public void RecordEvent(IntPtr ev)
    {
        int err = cuEventRecord(ev, Stream);
        if (err != 0) throw new CudaException("cuEventRecord", err);
    }

    /// <summary>Record an event on an arbitrary stream (cross-stream dependency).</summary>
    public void RecordEventOn(IntPtr ev, IntPtr stream)
    {
        int err = cuEventRecord(ev, stream);
        if (err != 0) throw new CudaException("cuEventRecord", err);
    }

    /// <summary>Make `stream` wait until `ev` has completed (enqueued dependency).</summary>
    public void StreamWaitEvent(IntPtr stream, IntPtr ev)
    {
        int err = cuStreamWaitEvent(stream, ev, 0);
        if (err != 0) throw new CudaException("cuStreamWaitEvent", err);
    }

    public void SyncEvent(IntPtr ev)
    {
        int err = cuEventSynchronize(ev);
        if (err != 0) throw new CudaException("cuEventSynchronize", err);
    }

    public float ElapsedMs(IntPtr start, IntPtr end)
    {
        int err = cuEventElapsedTime(out float ms, start, end);
        if (err != 0) throw new CudaException("cuEventElapsedTime", err);
        return ms;
    }

    public void DestroyEvent(IntPtr ev) => cuEventDestroy(ev);

    public void SetBlasDir(string cublasDir)
    {
        int err = cublasCreate_v2(out Blas);
        if (err != 0) throw new CudaException("cublasCreate", err);
        err = cublasSetStream_v2(Blas, Stream);
        if (err != 0) throw new CudaException("cublasSetStream", err);
    }

    /// <summary>Lazily create the cuBLAS handle bound to this device's stream
    /// (the cublas DLL dir is already on PATH from Cuda.Create).</summary>
    void EnsureBlas()
    {
        if (Blas == IntPtr.Zero) SetBlasDir(null);
    }

    public void BindContext()
    {
        int err = cuCtxSetCurrent(Ctx);
        if (err != 0) throw new CudaException("cuCtxSetCurrent", err);
    }

    public bool CanAccessPeer(Cuda peer)
    {
        int err = cuDeviceCanAccessPeer(out int can, Device, peer.Device);
        if (err != 0) throw new CudaException("cuDeviceCanAccessPeer", err);
        return can != 0;
    }

    public void EnablePeerAccess(Cuda peer)
    {
        BindContext();
        int err = cuCtxEnablePeerAccess(peer.Ctx, 0);
        // 704 = CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
        if (err != 0 && err != 704) throw new CudaException("cuCtxEnablePeerAccess", err);
    }

    public void MemcpyPeerAsync(IntPtr dst, Cuda dstCuda, IntPtr src, Cuda srcCuda, long bytes)
    {
        int err = cuMemcpyPeerAsync(dst, dstCuda.Ctx, src, srcCuda.Ctx, (UIntPtr)bytes, Stream);
        if (err != 0) throw new CudaException("cuMemcpyPeerAsync", err);
    }

    public IntPtr AllocHostPinned(long bytes, bool deviceMap = true)
    {
        BindContext();
        uint flags = 1u | (deviceMap ? 2u : 0u); // CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP
        int err = cuMemHostAlloc(out IntPtr p, (UIntPtr)bytes, flags);
        if (err != 0) throw new CudaException($"cuMemHostAlloc({bytes})", err);
        return p;
    }

    public void FreeHostPinned(IntPtr p)
    {
        if (p != IntPtr.Zero) cuMemFreeHost(p);
    }

    public IntPtr HostGetDevicePointer(IntPtr hostPtr)
    {
        BindContext();
        int err = cuMemHostGetDevicePointer_v2(out IntPtr dp, hostPtr, 0);
        if (err != 0) throw new CudaException("cuMemHostGetDevicePointer", err);
        return dp;
    }

    public void HtoDAsync(IntPtr dstDev, IntPtr srcHost, long bytes)
    {
        int err = cuMemcpyHtoDAsync_v2(dstDev, srcHost, (UIntPtr)bytes, Stream);
        if (err != 0) throw new CudaException("cuMemcpyHtoDAsync", err);
    }

    public void DtoHAsync(IntPtr dstHost, IntPtr srcDev, long bytes)
    {
        int err = cuMemcpyDtoHAsync_v2(dstHost, srcDev, (UIntPtr)bytes, Stream);
        if (err != 0) throw new CudaException("cuMemcpyDtoHAsync", err);
    }

    public void MemInfo()
    {
        int err = cuMemGetInfo_v2(ref MemFree, ref MemTotal);
        if (err != 0) throw new CudaException("cuMemGetInfo", err);
    }

    public IntPtr Alloc(long bytes)
    {
        int err = cuMemAlloc_v2(out IntPtr p, (UIntPtr)bytes);
        if (err != 0) throw new CudaException($"cuMemAlloc({bytes})", err);
        _allocs.Add(p);
        return p;
    }

    public void Free(IntPtr p)
    {
        int err = cuMemFree_v2(p);
        if (err != 0) throw new CudaException("cuMemFree", err);
        _allocs.Remove(p);
    }

    public void Memset(IntPtr d, byte v, long bytes)
    {
        int err = cuMemsetD8_v2(d, v, (UIntPtr)bytes);
        if (err != 0) throw new CudaException("cuMemsetD8", err);
    }

    public void MemsetU32Async(IntPtr d, uint v)
    {
        int err = cuMemsetD32Async(d, v, (UIntPtr)1, Stream);
        if (err != 0) throw new CudaException("cuMemsetD32Async", err);
    }

    public void HtoD(IntPtr dst, byte[] src, long count = -1)
    {
        if (count < 0) count = src.Length;
        var h = GCHandle.Alloc(src, GCHandleType.Pinned);
        try
        {
            int err = cuMemcpyHtoD_v2(dst, h.AddrOfPinnedObject(), (UIntPtr)count);
            if (err != 0) throw new CudaException("cuMemcpyHtoD", err);
        }
        finally { h.Free(); }
    }

    public void HtoD<T>(IntPtr dst, T[] src, long count = -1) where T : unmanaged
    {
        if (count < 0) count = src.Length;
        var h = GCHandle.Alloc(src, GCHandleType.Pinned);
        try
        {
            int err = cuMemcpyHtoD_v2(dst, h.AddrOfPinnedObject(), (UIntPtr)(count * System.Runtime.InteropServices.Marshal.SizeOf<T>()));
            if (err != 0) throw new CudaException("cuMemcpyHtoD", err);
        }
        finally { h.Free(); }
    }

    /// <summary>Copy `count` elements starting at srcOffset of a host array to the device.</summary>
    public void HtoD<T>(IntPtr dst, T[] src, int srcOffset, int count) where T : unmanaged
    {
        int sz = System.Runtime.InteropServices.Marshal.SizeOf<T>();
        var h = GCHandle.Alloc(src, GCHandleType.Pinned);
        try
        {
            IntPtr addr = Ptr(h.AddrOfPinnedObject(), (long)srcOffset * sz);
            int err = cuMemcpyHtoD_v2(dst, addr, (UIntPtr)((long)count * sz));
            if (err != 0) throw new CudaException("cuMemcpyHtoD", err);
        }
        finally { h.Free(); }
    }

    public void DtoH(byte[] dst, IntPtr src, long count = -1)
    {
        if (count < 0) count = dst.Length;
        var h = GCHandle.Alloc(dst, GCHandleType.Pinned);
        try
        {
            int err = cuMemcpyDtoH_v2(h.AddrOfPinnedObject(), src, (UIntPtr)(count * System.Runtime.InteropServices.Marshal.SizeOf<byte>()));
            if (err != 0) throw new CudaException("cuMemcpyDtoH", err);
        }
        finally { h.Free(); }
    }

    public void DtoH<T>(IntPtr src, T[] dst, long count = -1) where T : unmanaged
    {
        if (count < 0) count = dst.Length;
        var h = GCHandle.Alloc(dst, GCHandleType.Pinned);
        try
        {
            int err = cuMemcpyDtoH_v2(h.AddrOfPinnedObject(), src, (UIntPtr)(count * System.Runtime.InteropServices.Marshal.SizeOf<T>()));
            if (err != 0) throw new CudaException("cuMemcpyDtoH", err);
        }
        finally { h.Free(); }
    }

    public void DtoH<T>(IntPtr src, T[] dst, int dstOffset, int count) where T : unmanaged
    {
        int sz = System.Runtime.InteropServices.Marshal.SizeOf<T>();
        var h = GCHandle.Alloc(dst, GCHandleType.Pinned);
        try
        {
            IntPtr addr = Ptr(h.AddrOfPinnedObject(), (long)dstOffset * sz);
            int err = cuMemcpyDtoH_v2(addr, src, (UIntPtr)((long)count * sz));
            if (err != 0) throw new CudaException("cuMemcpyDtoH", err);
        }
        finally { h.Free(); }
    }

    /// <summary>Base + offset (offset may exceed Int32; IntPtr.Add cannot).</summary>
    public static IntPtr Ptr(IntPtr p, long offset) => new IntPtr(p.ToInt64() + offset);

    public void DtoD(IntPtr dst, IntPtr src, long bytes)
    {
        int err = cuMemcpyDtoD_v2(dst, src, (UIntPtr)bytes);
        if (err != 0) throw new CudaException("cuMemcpyDtoD", err);
    }

    public void DtoDAsync(IntPtr dst, IntPtr src, long bytes)
    {
        int err = cuMemcpyDtoDAsync_v2(dst, src, (UIntPtr)bytes, Stream);
        if (err != 0) throw new CudaException("cuMemcpyDtoDAsync", err);
    }

    public void Sync()
    {
        int err = cuStreamSynchronize(Stream);
        if (err != 0) throw new CudaException("cuStreamSynchronize", err);
        // Stream2 tasks are all transitively consumed by Stream dependencies, but
        // sync it too so measurement boundaries are airtight.
        err = cuStreamSynchronize(Stream2);
        if (err != 0) throw new CudaException("cuStreamSynchronize", err);
    }

    public void Launch(IntPtr fn, int gx, int gy, int gz, int block, params KArg[] args)
        => Launch(fn, gx, gy, gz, block, 0, args.AsSpan());

    public void Launch(IntPtr fn, int gx, int gy, int gz, int block, int sharedBytes, params KArg[] args)
        => Launch(fn, gx, gy, gz, block, sharedBytes, args.AsSpan());

    public void Launch(IntPtr fn, int gx, int gy, int gz, int block, int sharedBytes, ReadOnlySpan<KArg> args)
    {
        fixed (KArg* pArgs = args)
        {
            IntPtr* kp = stackalloc IntPtr[args.Length];
            for (int i = 0; i < args.Length; i++) kp[i] = (IntPtr)(pArgs + i);
            KProfPre(fn, Stream, out IntPtr e0);
            int err = cuLaunchKernel(fn, (uint)gx, (uint)gy, (uint)gz, (uint)block, 1, 1, (uint)sharedBytes, Stream, kp, IntPtr.Zero);
            if (err != 0) throw new CudaException("cuLaunchKernel", err);
            KProfPost(fn, Stream, e0, gx, gy);
        }
    }

    /// <summary>Launch a kernel on an arbitrary stream (e.g. the dequant side stream).</summary>
    public void LaunchOn(IntPtr stream, IntPtr fn, int gx, int gy, int gz, int block, ReadOnlySpan<KArg> args)
    {
        fixed (KArg* pArgs = args)
        {
            IntPtr* kp = stackalloc IntPtr[args.Length];
            for (int i = 0; i < args.Length; i++) kp[i] = (IntPtr)(pArgs + i);
            int err = cuLaunchKernel(fn, (uint)gx, (uint)gy, (uint)gz, (uint)block, 1, 1, 0, stream, kp, IntPtr.Zero);
            if (err != 0) throw new CudaException("cuLaunchKernel", err);
        }
    }

    public void SetFuncMaxSharedMemory(IntPtr fn, int bytes)
    {
        int err = cuFuncSetAttribute(fn, 8 /* CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE */, bytes);
        if (err != 0) throw new CudaException("cuFuncSetAttribute", err);
    }

    public void BeginCapture()
    {
        int err = cuStreamBeginCapture_v2(Stream, 1 /* CU_STREAM_CAPTURE_MODE_THREAD_LOCAL */);
        if (err != 0) throw new CudaException("cuStreamBeginCapture", err);
        _capturing = true;
    }

    public IntPtr EndCaptureInstantiate()
    {
        _capturing = false;
        int err = cuStreamEndCapture(Stream, out IntPtr graph);
        if (err != 0) throw new CudaException("cuStreamEndCapture", err);
        err = cuGraphInstantiateWithFlags(out IntPtr exec, graph, 0);
        cuGraphDestroy(graph);
        if (err != 0) throw new CudaException("cuGraphInstantiate", err);
        return exec;
    }

    public void LaunchGraph(IntPtr graphExec)
    {
        int err = cuGraphLaunch(graphExec, Stream);
        if (err != 0) throw new CudaException("cuGraphLaunch", err);
    }

    public void DestroyGraphExec(IntPtr graphExec)
    {
        if (graphExec != IntPtr.Zero) cuGraphExecDestroy(graphExec);
    }

    // ---- module / kernel compilation ----
    public IntPtr CompileModule(string source, string moduleName, string extraArch = null)
    {
        IntPtr prog = IntPtr.Zero;
        int err = nvrtcCreateProgram(ref prog, source, moduleName + ".cu", 0, IntPtr.Zero, IntPtr.Zero);
        if (err != 0) throw new CudaException("nvrtcCreateProgram", err);
        var opts = new List<string>
        {
            extraArch ?? $"--gpu-architecture=sm_{SmVersion}",
            "--std=c++17",
        };
        if (Environment.GetEnvironmentVariable("T4_PTXAS_VERBOSE") == "1")
            opts.Add("--ptxas-options=-v");
        foreach (var inc in IncludeDirs)
            opts.Add($"--include-path={inc}");
        int rc = nvrtcCompileProgram(prog, opts.Count, opts.ToArray());
        nvrtcGetProgramLogSize(prog, out nuint logSizeRaw);
        int logSize = checked((int)logSizeRaw);
        if (logSize > 1)
        {
            IntPtr log = Marshal.AllocHGlobal(logSize);
            nvrtcGetProgramLog(prog, log);
            string logStr = Marshal.PtrToStringAnsi(log, logSize);
            Marshal.FreeHGlobal(log);
            if (logStr.Trim().Length > 0) Console.WriteLine($"[NVRTC {moduleName}] {logStr.Trim()}");
        }
        if (rc != 0) { nvrtcDestroyProgram(ref prog); throw new CudaException($"nvrtcCompileProgram {moduleName}", rc); }
        err = nvrtcGetCUBINSize(prog, out nuint cubinSizeRaw);
        int cubinSize = checked((int)cubinSizeRaw);
        if (err != 0) { nvrtcDestroyProgram(ref prog); throw new CudaException("nvrtcGetCUBINSize", err); }
        IntPtr cubin = Marshal.AllocHGlobal(cubinSize);
        err = nvrtcGetCUBIN(prog, cubin);
        if (err != 0) { Marshal.FreeHGlobal(cubin); nvrtcDestroyProgram(ref prog); throw new CudaException("nvrtcGetCUBIN", err); }
        nvrtcDestroyProgram(ref prog);
        err = cuModuleLoadData(out IntPtr mod, cubin);
        Marshal.FreeHGlobal(cubin);
        if (err != 0) throw new CudaException("cuModuleLoadData", err);
        _modules.Add(mod);
        return mod;
    }

    public static List<string> IncludeDirs = new();

    public IntPtr GetFunction(IntPtr module, string name, out int err)
    {
        err = cuModuleGetFunction(out IntPtr fn, module, name);
        if (err != 0) throw new CudaException($"cuModuleGetFunction {name}", err);
        lock (FuncNames) FuncNames[fn] = name;
        return fn;
    }

    // ---- per-kernel profiler (T4_KPROF=1; enable via KProfOn, never during graph capture) ----
    public static readonly Dictionary<IntPtr, string> FuncNames = new();
    public bool KProfOn;
    bool _capturing;
    readonly List<(string name, int gx, int gy, IntPtr e0, IntPtr e1)> _kprofRecs = new();
    readonly Stack<IntPtr> _kprofEvPool = new();
    IntPtr KProfEvent() => _kprofEvPool.Count > 0 ? _kprofEvPool.Pop() : CreateEvent();

    void KProfPre(IntPtr fn, IntPtr stream, out IntPtr e0)
    {
        e0 = IntPtr.Zero;
        if (!KProfOn || _capturing || stream != Stream) return;
        e0 = KProfEvent();
        cuEventRecord(e0, stream);
    }

    void KProfPost(IntPtr fn, IntPtr stream, IntPtr e0, int gx, int gy)
    {
        if (e0 == IntPtr.Zero) return;
        var e1 = KProfEvent();
        cuEventRecord(e1, stream);
        string name;
        lock (FuncNames) name = FuncNames.TryGetValue(fn, out var n) ? n : $"fn{fn:X}";
        _kprofRecs.Add((name, gx, gy, e0, e1));
    }

    /// <summary>Sync and aggregate recorded kernels; returns lines sorted by total time.</summary>
    public List<string> KProfCollect(int steps)
    {
        Sync();
        var agg = new Dictionary<string, (double ms, int n)>();
        double total = 0;
        foreach (var r in _kprofRecs)
        {
            float ms = ElapsedMs(r.e0, r.e1);
            string key = $"{r.name} [{r.gx}x{r.gy}]";
            agg.TryGetValue(key, out var a);
            agg[key] = (a.ms + ms, a.n + 1);
            total += ms;
            _kprofEvPool.Push(r.e0); _kprofEvPool.Push(r.e1);
        }
        _kprofRecs.Clear();
        var lines = new List<string> { $"[kprof] steps={steps} kernels/step={(agg.Values.Sum(v => v.n) / (double)Math.Max(1, steps)):F0} sum/step={total / Math.Max(1, steps):F3} ms" };
        foreach (var kv in agg.OrderByDescending(k => k.Value.ms))
            lines.Add($"[kprof] {kv.Value.ms / Math.Max(1, steps),8:F3} ms/step  n/step={kv.Value.n / (double)Math.Max(1, steps),6:F1}  avg={kv.Value.ms * 1000 / kv.Value.n,7:F1} us  {kv.Key}");
        return lines;
    }

    // HGEMM: C[m,n] (row-major) = A[m,k] * B[k,n] (row-major), all fp16 device pointers
    public void HGemm(IntPtr a, IntPtr b, IntPtr c, int m, int n, int k)
    {
        EnsureBlas();
        ushort alpha = Half.FromFloat(1.0f), beta = Half.FromFloat(0.0f);
        int err = cublasHgemm(Blas, 0, 0, n, m, k, ref alpha, b, n, a, k, ref beta, c, n);
        if (err != 0) throw new CudaException("cublasHgemm", err);
    }

    // cudaDataType / compute types (cublas_api.h)
    public const int CUDA_R_32F = 0;
    public const int CUDA_R_16F = 2;
    public const int CUDA_R_8I = 3;
    public const int CUDA_R_32I = 10;
    public const int CUBLAS_COMPUTE_32F = 68;
    public const int CUBLAS_COMPUTE_32I = 72;
    public const int CUBLAS_GEMM_DEFAULT = -1;
    public const int CUBLAS_OP_N = 0;
    public const int CUBLAS_OP_T = 1;

    /// <summary>
    /// INT8 Tensor-Core GEMM for batched prefill: Y[m,n] (row-major i32) =
    /// X[m,k] (row-major i8) @ W[n,k]^T (row-major i8), i32 accumulate.
    /// Pads m up to a multiple of 4 for IMMA alignment (callers size x/y with +4 rows).
    /// </summary>
    public void GemmI8I32(IntPtr x8, IntPtr w8, IntPtr y32, int m, int n, int k)
    {
        EnsureBlas();
        int mPad = (m + 3) & ~3;
        int alpha = 1, beta = 0;
        int err = cublasGemmExInt(Blas, CUBLAS_OP_T, CUBLAS_OP_N, n, mPad, k,
            ref alpha, w8, CUDA_R_8I, k,
            x8, CUDA_R_8I, k,
            ref beta, y32, CUDA_R_32I, n,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (err != 0) throw new CudaException("cublasGemmExInt8", err);
    }

    /// <summary>
    /// Mixed-precision GEMM for batched prefill: Y[m,n] (row-major f32) =
    /// X[m,k] (row-major f16) @ W[n,k]^T (row-major f16), f32 accumulate.
    /// Column-major identity: Y_row = Y_col^T, so cuBLAS computes
    /// C[n, m]_col = op_T(W_col[k, n]) * X_col[k, m] with ldc = n.
    /// </summary>
    public void GemmF16F32(IntPtr x16, IntPtr w16, IntPtr y32, int m, int n, int k)
    {
        EnsureBlas();
        float alpha = 1.0f, beta = 0.0f;
        int err = cublasGemmEx(Blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
            ref alpha, w16, CUDA_R_16F, k,
            x16, CUDA_R_16F, k,
            ref beta, y32, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (err != 0) throw new CudaException("cublasGemmEx", err);
    }

    /// <summary>
    /// Raw integer-compute GemmEx (alpha/beta int32) with caller-supplied
    /// cudaDataType / cublasComputeType_t enum values, returning the status code
    /// instead of throwing. Used by the `benchgemm` diagnostic to probe which
    /// INT8 (IMMA) configurations this cuBLAS build supports — the enum values
    /// are not exported from cublas64_12.dll, so they are discovered at runtime
    /// by validating against a CPU reference. Same layout as GemmF16F32:
    /// Y[m,n] = X[m,k] @ W[n,k]^T (row-major), lda=ldb=k, ldc=n.
    /// </summary>
    public int GemmExInt(IntPtr x, IntPtr w, IntPtr y, int m, int n, int k,
        int aType, int cType, int computeType)
    {
        EnsureBlas();
        int alpha = 1, beta = 0;
        return cublasGemmExInt(Blas, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
            ref alpha, w, aType, k,
            x, aType, k,
            ref beta, y, cType, n,
            computeType, CUBLAS_GEMM_DEFAULT);
    }

    /// <summary>
    /// Strided-batched mixed-precision GEMM (all column-major): C = alpha*op(A)[m,k]*
    /// op(B)[k,n] + beta*C, f16 inputs / f32 accumulate / f32 output. Strides are in
    /// elements of the respective matrix type; stride 0 broadcasts the same
    /// matrix across the batch (used for the shared K/V cache of a GQA group).
    /// beta=1 accumulates into an existing C (used for split-f16 hi+lo GEMM pairs).
    /// </summary>
    public void GemmStridedF16F32(int transA, int transB, int m, int n, int k,
        IntPtr a, int lda, long strideA, IntPtr b, int ldb, long strideB,
        IntPtr c, int ldc, long strideC, int batch, float alpha = 1.0f, float beta = 0.0f)
    {
        EnsureBlas();
        int err = cublasGemmStridedBatchedEx(Blas, transA, transB, m, n, k,
            ref alpha, a, CUDA_R_16F, lda, strideA,
            b, CUDA_R_16F, ldb, strideB,
            ref beta, c, CUDA_R_32F, ldc, strideC, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (err != 0) throw new CudaException($"cublasGemmStridedBatchedEx({m}x{n}x{k} x{batch})", err);
    }

    public void Dispose()
    {
        if (Ctx == IntPtr.Zero) return;
        cuCtxSetCurrent(Ctx);
        if (Blas != IntPtr.Zero) { cublasDestroy_v2(Blas); Blas = IntPtr.Zero; }
        foreach (var m in _modules) cuModuleUnload(m);
        _modules.Clear();
        foreach (var a in _allocs) cuMemFree_v2(a);
        _allocs.Clear();
        if (Stream != IntPtr.Zero) { cuStreamDestroy_v2(Stream); Stream = IntPtr.Zero; }
        if (Stream2 != IntPtr.Zero) { cuStreamDestroy_v2(Stream2); Stream2 = IntPtr.Zero; }
        if (Ctx != IntPtr.Zero) { cuCtxDestroy_v2(Ctx); Ctx = IntPtr.Zero; }
    }
}

public static class Half
{
    public static ushort FromFloat(float f)
    {
        int bits = BitConverter.SingleToInt32Bits(f);
        uint sign = (uint)((bits >> 16) & 0x8000);
        int exp = ((bits >> 23) & 0xFF) - 127 + 15;
        uint man = (uint)(bits & 0x7FFFFF);
        if (exp <= 0) return (ushort)sign;
        if (exp >= 31) return (ushort)(sign | 0x7C00u);
        return (ushort)(((uint)sign | ((uint)exp << 10) | (man >> 13)) & 0xFFFF);
    }

    public static float ToFloat(ushort h)
    {
        uint sign = (uint)(h & 0x8000) << 16;
        uint exp = (uint)((h >> 10) & 0x1F);
        uint man = (uint)(h & 0x3FF);
        uint outv;
        if (exp == 0)
        {
            if (man == 0)
            {
                outv = sign; // ±0
            }
            else
            {
                // Subnormal half: value = man * 2^-24. Renormalize into a float:
                // man = 2^k * (1 + frac)  =>  value = 2^(k-24) * (1+frac)
                int k = 9;
                while ((man >> k) == 0) k--;
                outv = sign | ((uint)(k + 103) << 23) | ((man - (1u << k)) << (23 - k));
            }
        }
        else if (exp == 31) outv = sign | 0x7F800000u | (man << 13);
        else outv = sign | (((uint)exp + 112u) << 23) | (man << 13);
        return BitConverter.Int32BitsToSingle((int)outv);
    }
}