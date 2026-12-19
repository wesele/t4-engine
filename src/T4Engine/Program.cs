using System.Text;
using T4Engine.GGUF;
using T4Engine.Inference;
using T4Engine.Native;
using T4Engine.Server;
using T4Engine.Tokenization;

namespace T4Engine;

public static class Program
{
    public static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        Console.InputEncoding = new UTF8Encoding(false);
        if (args.Length < 1)
        {
            Console.Error.WriteLine("usage: t4engine <dump|tensors|kv|vocab|tok|decode|template|tokchat|chatjson|bpe|merge|gpuinfo|upload|deqrow|deqdbg|gemv|bench|benchgemm|gen|serve> <gguf-path> [...]");
            return 2;
        }
        if (args[0] == "gpuinfo")
        {
            try
            {
                var (flags, _) = ParseArgs(args, 1);
                int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;
                using var cuda = CreateCuda(dev);
                cuda.MemInfo();
                Console.WriteLine($"device {dev}: {cuda.Name} sm_{cuda.SmVersion} SMs={cuda.SmCount}");
                Console.WriteLine($"mem free={cuda.MemFree.ToUInt64() / 1e6:N0} MB total={cuda.MemTotal.ToUInt64() / 1e6:N0} MB");
                if (flags.ContainsKey("p2p"))
                {
                    using var cuda1 = CreateCuda(1);
                    bool p01 = cuda.CanAccessPeer(cuda1), p10 = cuda1.CanAccessPeer(cuda);
                    Console.WriteLine($"P2P 0->1: {p01}, 1->0: {p10}");
                    if (p01 && p10)
                    {
                        cuda.EnablePeerAccess(cuda1);
                        cuda1.EnablePeerAccess(cuda);
                        Console.WriteLine("EnablePeerAccess OK");
                    }
                    cuda.BindContext();
                    IntPtr a0 = cuda.Alloc(10240);
                    cuda1.BindContext();
                    IntPtr a1 = cuda1.Alloc(10240);
                    cuda.BindContext();
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < 1000; i++)
                    {
                        if (p01) cuda.MemcpyPeerAsync(a1, cuda1, a0, cuda, 10240);
                    }
                    cuda.Sync();
                    sw.Stop();
                    if (p01) Console.WriteLine($"MemcpyPeerAsync 10KB x1000: {sw.Elapsed.TotalMilliseconds:F2} ms ({sw.Elapsed.TotalMilliseconds:F2} us/call)");
                    IntPtr hp = cuda.AllocHostPinned(1024L * 1024, true);
                    IntPtr d0 = cuda.HostGetDevicePointer(hp);
                    cuda1.BindContext();
                    IntPtr d1 = cuda1.HostGetDevicePointer(hp);
                    Console.WriteLine($"Pinned dev ptrs: d0={d0.ToInt64():X}, d1={d1.ToInt64():X}");

                    // Benchmark 64x 10KB (or 5KB) AllReduce roundtrips via mapped pinned host memory
                    const string p2pSrc = @"
extern ""C"" __global__ void p2p_ar(
    const float* __restrict__ localIn, float* __restrict__ localOut,
    float* __restrict__ hostBuf0, float* __restrict__ hostBuf1,
    volatile int* __restrict__ seq0, volatile int* __restrict__ seq1,
    int rank, int step, int n, int* __restrict__ errCnt)
{
    float* myBuf = rank == 0 ? hostBuf0 : hostBuf1;
    const float* peerBuf = rank == 0 ? hostBuf1 : hostBuf0;
    volatile int* mySeq = rank == 0 ? seq0 : seq1;
    const int* peerSeq = (const int*)(rank == 0 ? seq1 : seq0);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        myBuf[i] = localIn[i] + (float)step;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence_system();
        asm volatile(""st.release.sys.global.s32 [%0], %1;\n"" :: ""l""(mySeq), ""r""(step));
        int v = 0;
        do {
            asm volatile(""ld.acquire.sys.global.s32 %0, [%1];\n"" : ""=r""(v) : ""l""(peerSeq));
        } while (v < step);
    }
    __syncthreads();
    float expectedPeer = (float)(2 - rank) + (float)step;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        float pv = peerBuf[i];
        if (errCnt && pv != expectedPeer) atomicAdd(errCnt, 1);
        localOut[i] = localIn[i] + pv;
    }
}
";
                    cuda.BindContext();
                    IntPtr mod0 = cuda.CompileModule(p2pSrc, "p2p.cu");
                    IntPtr fn0 = cuda.GetFunction(mod0, "p2p_ar", out _);
                    IntPtr in0 = cuda.Alloc(10240), out0 = cuda.Alloc(10240), err0 = cuda.Alloc(4);
                    cuda.HtoD(in0, Enumerable.Repeat(1.0f, 2560).ToArray());
                    cuda.Memset(err0, 0, 4);
                    cuda1.BindContext();
                    IntPtr mod1 = cuda1.CompileModule(p2pSrc, "p2p.cu");
                    IntPtr fn1 = cuda1.GetFunction(mod1, "p2p_ar", out _);
                    IntPtr in1 = cuda1.Alloc(10240), out1 = cuda1.Alloc(10240), err1 = cuda1.Alloc(4);
                    cuda1.HtoD(in1, Enumerable.Repeat(2.0f, 2560).ToArray());
                    cuda1.Memset(err1, 0, 4);

                    // Clear seq0, seq1
                    System.Runtime.InteropServices.Marshal.WriteInt32(hp, 0, 0);
                    System.Runtime.InteropServices.Marshal.WriteInt32(hp, 128, 0);
                    IntPtr seq0 = Cuda.Ptr(d0, 0), seq1 = Cuda.Ptr(d0, 128);
                    IntPtr hb0 = Cuda.Ptr(d0, 256), hb1 = Cuda.Ptr(d0, 256 + 16384);

                    // Warmup 10 steps
                    for (int s = 1; s <= 10; s++)
                    {
                        cuda.BindContext();
                        cuda.Launch(fn0, 1, 1, 1, 256, new KArg[] { in0, out0, hb0, hb1, seq0, seq1, 0, s, 2560, err0 });
                        cuda1.BindContext();
                        cuda1.Launch(fn1, 1, 1, 1, 256, new KArg[] { in1, out1, hb0, hb1, seq0, seq1, 1, s, 2560, err1 });
                    }
                    cuda.BindContext(); cuda.Sync();
                    cuda1.BindContext(); cuda1.Sync();

                    // Time 640 AllReduces (= 10 decode tokens) with CUDA Graphs!
                    cuda.BindContext();
                    cuda.BeginCapture();
                    for (int s = 11; s <= 650; s++)
                        cuda.Launch(fn0, 1, 1, 1, 256, new KArg[] { in0, out0, hb0, hb1, seq0, seq1, 0, s, 2560, err0 });
                    IntPtr g0 = cuda.EndCaptureInstantiate();

                    cuda1.BindContext();
                    cuda1.BeginCapture();
                    for (int s = 11; s <= 650; s++)
                        cuda1.Launch(fn1, 1, 1, 1, 256, new KArg[] { in1, out1, hb0, hb1, seq0, seq1, 1, s, 2560, err1 });
                    IntPtr g1 = cuda1.EndCaptureInstantiate();

                    var sw2 = System.Diagnostics.Stopwatch.StartNew();
                    cuda.BindContext(); cuda.LaunchGraph(g0);
                    cuda1.BindContext(); cuda1.LaunchGraph(g1);
                    cuda.BindContext(); cuda.Sync();
                    cuda1.BindContext(); cuda1.Sync();
                    sw2.Stop();
                    var e0 = new int[1]; var e1 = new int[1];
                    cuda.BindContext(); cuda.DtoH(err0, e0);
                    cuda1.BindContext(); cuda1.DtoH(err1, e1);
                    Console.WriteLine($"640x 10KB Graph AllReduce: {sw2.Elapsed.TotalMilliseconds:F2} ms -> {sw2.Elapsed.TotalMilliseconds / 10.0:F2} ms per token (64 ARs), {sw2.Elapsed.TotalMilliseconds * 1000.0 / 640.0:F2} us/AR, errors=({e0[0]}, {e1[0]})");
                    cuda.BindContext(); cuda.DestroyGraphExec(g0);
                    cuda1.BindContext(); cuda1.DestroyGraphExec(g1);
                    cuda.FreeHostPinned(hp);
                }
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine("ERROR: " + ex);
                return 1;
            }
        }
        if (args.Length < 2)
        {
            Console.Error.WriteLine("ERROR: missing <gguf-path>");
            return 2;
        }
        try
        {
            using var gguf = GgufFile.Open(args[1]);
            switch (args[0])
            {
                case "dump":
                    DumpAll(gguf);
                    break;
                case "tensors":
                    DumpTensors(gguf);
                    break;
                case "kv":
                    if (args.Length <= 2)
                    {
                        foreach (var k in gguf.Keys.OrderBy(k => k, StringComparer.Ordinal)) DumpKv(gguf, k);
                    }
                    else
                        for (int i = 2; i < args.Length; i++) DumpKv(gguf, args[i]);
                    break;
                case "vocab":
                    Vocab(gguf, args[2..]);
                    break;
                case "tok":
                    Tok(gguf);
                    break;
                case "decode":
                    Decode(gguf, args[2..]);
                    break;
                case "template":
                    Console.Out.Write(gguf.GetString("tokenizer.chat_template") ?? "<absent>");
                    break;
                case "tokchat":
                    TokChat(gguf, args[2..]);
                    break;
                case "chatjson":
                    ChatJson(gguf, args.Length > 2 && args[2] == "1");
                    break;
                case "upload":
                {
                    var (flags, _) = ParseArgs(args, 2);
                    int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;
                    using var cuda = CreateCuda(dev);
                    var kernels = GpuKernels.Compile(cuda);
                    var ws = WeightStore.Upload(cuda, gguf, kernels, Console.Error.WriteLine);
                    cuda.Sync();
                    cuda.MemInfo();
                    Console.WriteLine($"OK uploaded {ws.TotalBytes:N0} tensor bytes ({ws.PlaneBytes:N0} as planes); free={cuda.MemFree.ToUInt64() / 1e6:N0} MB");
                    break;
                }
                case "deqrow":
                    DeqRow(gguf, args[2..]);
                    break;
                case "deqdbg":
                    DeqDbg(gguf, args[2..]);
                    break;
                case "gemv":
                    Gemv(gguf, args[2..]);
                    break;
                case "bench":
                    Bench(gguf, args[2..]);
                    break;
                case "benchgemm":
                    BenchGemm(gguf, args[2..]);
                    break;
                case "bw":
                    Bw(gguf, args[2..]);
                    break;
                case "gen":
                    Gen(gguf, args[2..]);
                    break;
                case "serve":
                    Serve(gguf, args[1], args[2..]);
                    break;
                case "bpe":
                    BpeDebug(gguf, string.Join(" ", args[2..]));
                    break;
                case "merge":
                    {
                        var tok = new BpeTokenizer(gguf);
                        int rank = tok.MergeRankFor(args[2], args[3]);
                        Console.WriteLine($"merge '{args[2]}'+'{args[3]}' = rank {rank}");
                        break;
                    }
                default:
                    Console.Error.WriteLine($"unknown command {args[0]}");
                    return 2;
            }
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("ERROR: " + ex);
            return 1;
        }
    }

    // ---- GPU test commands ----

    static Cuda CreateCuda(int device)
    {
        var incDirs = new List<string>();
        void AddInc(string dir)
        {
            if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir) && !incDirs.Contains(dir))
                incDirs.Add(dir);
        }

        string nvrtcDir = null;
        string cublasDir = null;

        if (OperatingSystem.IsWindows())
        {
            string site = Environment.GetEnvironmentVariable("T4_SITE_PACKAGES")
                ?? @"C:\Users\Administrator\AppData\Local\Programs\Python\Python311\Lib\site-packages";
            nvrtcDir = Path.Combine(site, "nvidia", "cuda_nvrtc");
            cublasDir = Path.Combine(site, "nvidia", "cublas");
            AddInc(Path.Combine(site, "nvidia", "cuda_runtime", "include"));
            AddInc(Path.Combine(site, "nvidia", "cuda_nvcc", "include", "crt"));
            var cudaPath = Environment.GetEnvironmentVariable("CUDA_PATH");
            if (!string.IsNullOrEmpty(cudaPath))
                AddInc(Path.Combine(cudaPath, "include"));
        }
        else
        {
            foreach (var envVar in new[] { "T4_CUDA_HOME", "CUDA_HOME", "CUDA_PATH" })
            {
                var root = Environment.GetEnvironmentVariable(envVar);
                if (!string.IsNullOrEmpty(root))
                {
                    AddInc(Path.Combine(root, "include"));
                    AddInc(Path.Combine(root, "include", "crt"));
                    AddInc(Path.Combine(root, "targets", "x86_64-linux", "include"));
                }
            }
            AddInc("/usr/local/cuda/include");
            AddInc("/usr/local/cuda/include/crt");
            AddInc("/usr/local/cuda/targets/x86_64-linux/include");

            string site = Environment.GetEnvironmentVariable("T4_SITE_PACKAGES");
            if (!string.IsNullOrEmpty(site))
            {
                nvrtcDir = Path.Combine(site, "nvidia", "cuda_nvrtc");
                cublasDir = Path.Combine(site, "nvidia", "cublas");
                AddInc(Path.Combine(site, "nvidia", "cuda_runtime", "include"));
                AddInc(Path.Combine(site, "nvidia", "cuda_nvcc", "include", "crt"));
            }
        }

        Cuda.IncludeDirs = incDirs;
        return Cuda.Create(device, nvrtcDir, cublasDir);
    }

    static (Dictionary<string, string> flags, List<string> pos) ParseArgs(string[] args, int start)
    {
        var flags = new Dictionary<string, string>(StringComparer.Ordinal);
        var pos = new List<string>();
        for (int i = start; i < args.Length; i++)
        {
            if (args[i].StartsWith("--"))
            {
                string key = args[i][2..];
                if (i + 1 < args.Length && !args[i + 1].StartsWith("--"))
                { flags[key] = args[++i]; }
                else flags[key] = "1";
            }
            else pos.Add(args[i]);
        }
        return (flags, pos);
    }

    /// <summary>deqdbg &lt;tensor&gt; [--row R] [--count C] [--offset O] [--len L] [--device N] — full GPU-vs-CPU compare + mismatch histogram.</summary>
    static void DeqDbg(GgufFile gguf, string[] rest)
    {
        var (flags, pos) = ParseArgs(rest, 0);
        string tensorName = pos[0];
        int row0 = flags.TryGetValue("row", out var rs) ? int.Parse(rs) : 0;
        int count = flags.TryGetValue("count", out var cs) ? int.Parse(cs) : 1;
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;

        using var cuda = CreateCuda(dev);
        var kernels = GpuKernels.Compile(cuda);
        var ws = WeightStore.Upload(cuda, gguf, kernels);
        var tv = ws.Get(tensorName);
        var t = gguf.Tensor(tensorName);

        Console.WriteLine($"tensor {tensorName} {tv.Type} [{tv.Rows}x{tv.Cols}] fileOff=0x{t.DataOffset:X} bytes={t.Bytes} rowBytes={tv.RowBytes} devOff=0x{tv.DevOffset:X}");

        int cols = tv.Cols;
        long n = (long)count * cols;

        // byte compare at row start
        long byteOff = (long)row0 * tv.RowBytes;
        var hostBuf = new byte[32];
        gguf.ReadAt(t.DataOffset + byteOff, hostBuf, 32);
        var devBuf = new byte[32];
        cuda.DtoH(devBuf, Cuda.Ptr(tv.Dev, byteOff));
        Console.WriteLine("host bytes: " + Convert.ToHexString(hostBuf));
        Console.WriteLine("dev  bytes: " + Convert.ToHexString(devBuf));
        bool bytesSame = hostBuf.AsSpan().SequenceEqual(devBuf);
        Console.WriteLine(bytesSame ? "BYTES IDENTICAL at row start" : "BYTES DIFFER at row start!");

        // full GPU vs CPU value compare
        IntPtr dst = cuda.Alloc(n * 4);
        kernels.DequantF32(Cuda.Ptr(tv.Dev, byteOff), dst, tv.Type, count, cols, tv.RowBytes);
        cuda.Sync();
        var gpuVals = new float[n];
        cuda.DtoH(dst, gpuVals);
        cuda.Free(dst);

        byte[] host = ws.ReadHost(tensorName);
        var cpuVals = new float[n];
        CpuDequant.DequantRows(tv.Type, host, row0, count, cols, cpuVals);

        // verify ReadHost blob against direct file reads at several offsets
        int blobDiffs = 0;
        for (long probe = 0; probe < host.Length; probe += Math.Max(1, host.Length / 64))
        {
            int ln = (int)Math.Min(64, host.Length - probe);
            var fb = new byte[ln];
            gguf.ReadAt(t.DataOffset + probe, fb, ln);
            if (!fb.AsSpan().SequenceEqual(host.AsSpan((int)probe, ln))) blobDiffs++;
        }
        Console.WriteLine(blobDiffs == 0 ? "ReadHost blob == file region (64 probes)" : $"ReadHost blob DIFFERS from file at {blobDiffs} probes!");

        int mism = 0;
        var histBySub = new int[8];    // (col & 255) / 32 for K-quants / 32-blocks
        var histByBlock = new int[64]; // col / 256 (capped)
        int firstShown = 0;
        for (int i = 0; i < n; i++)
        {
            if (gpuVals[i].Equals(cpuVals[i])) continue;
            mism++;
            int r = i / cols, c = i % cols;
            histBySub[Math.Min(7, (c & 255) / 32)]++;
            histByBlock[Math.Min(63, c / 256)]++;
            if (firstShown < 8)
            {
                firstShown++;
                Console.WriteLine($"  MISMATCH [{i}] row={r} col={c} (sub={(c & 255) / 32}, blk={(c & 255)}, rowblk={c / 256}) gpu={gpuVals[i]:F6} cpu={cpuVals[i]:F6}");
                if (tv.Type == GgmlType.Q5_K)
                {
                    long rowStart = ((long)row0 + r) * tv.RowBytes;
                    long bb = rowStart + (long)(c / 256) * 176;
                    Console.WriteLine($"    Q5K intermediates: b={bb} d={Native.Half.ToFloat((ushort)(host[bb] | (host[bb + 1] << 8))):E4} dmin={Native.Half.ToFloat((ushort)(host[bb + 2] | (host[bb + 3] << 8))):E4} sc0={host[bb + 4]} m0={host[bb + 8]} packed0={host[bb + 48]} qh0={host[bb + 16]}");
                    Console.WriteLine($"    d bits: {Convert.ToHexString(new[] { host[bb], host[bb + 1] })} dmin bits: {Convert.ToHexString(new[] { host[bb + 2], host[bb + 3] })}");
                }
            }
        }
        Console.WriteLine($"mismatches: {mism}/{n}");
        Console.Write("  by sub (col&255)/32: ");
        for (int s = 0; s < 8; s++) Console.Write($"{histBySub[s]} ");
        Console.WriteLine();
        int nzBlocks = histByBlock.Count(x => x > 0);
        Console.WriteLine($"  rowblocks (col/256) with mismatches: {nzBlocks}/{Math.Min(64, (cols + 255) / 256)}");
    }

    /// <summary>deqrow &lt;tensor&gt; [--row R] [--count C] [--device N] — GPU dequant vs CPU reference.</summary>
    static void DeqRow(GgufFile gguf, string[] rest)
    {
        var (flags, pos) = ParseArgs(rest, 0);
        string tensorName = pos[0];
        int row0 = flags.TryGetValue("row", out var r0) ? int.Parse(r0) : 0;
        int count = flags.TryGetValue("count", out var cc) ? int.Parse(cc) : 8;
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;

        using var cuda = CreateCuda(dev);
        var kernels = GpuKernels.Compile(cuda);
        var ws = WeightStore.Upload(cuda, gguf, kernels);
        var tv = ws.Get(tensorName);

        int cols = tv.Cols;
        long n = (long)count * cols;
        IntPtr dst = cuda.Alloc(n * 4);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        kernels.DequantF32(Cuda.Ptr(tv.Dev, (long)row0 * tv.RowBytes), dst, tv.Type, count, cols, tv.RowBytes);
        cuda.Sync();
        sw.Stop();

        var gpu = new float[n];
        cuda.DtoH(dst, gpu);
        cuda.Free(dst);

        byte[] host = ws.ReadHost(tensorName);
        var cpu = new float[n];
        CpuDequant.DequantRows(tv.Type, host, row0, count, cols, cpu);

        float maxAbs = 0; int bitSame = 0;
        for (int i = 0; i < n; i++)
        {
            float d = Math.Abs(gpu[i] - cpu[i]);
            if (d > maxAbs) maxAbs = d;
            if (gpu[i].Equals(cpu[i])) bitSame++;
        }
        Console.WriteLine($"tensor {tensorName} {tv.Type} [{tv.Rows}x{tv.Cols}] rows [{row0},{row0 + count})");
        Console.WriteLine($"  gpu dequant: {sw.Elapsed.TotalMilliseconds:F2} ms ({n / 1e6 / Math.Max(0.001, sw.Elapsed.TotalMilliseconds):F1} Melem/s)");
        Console.WriteLine($"  bit-identical: {bitSame}/{n}  max|diff| = {maxAbs:E3}");
        Console.Write("  sample gpu: ");
        for (int i = 0; i < Math.Min(8, n); i++) Console.Write($"{gpu[i]:F6} ");
        Console.WriteLine();
        Console.Write("  sample cpu: ");
        for (int i = 0; i < Math.Min(8, n); i++) Console.Write($"{cpu[i]:F6} ");
        Console.WriteLine();
        Console.WriteLine(maxAbs < 1e-4f ? "PASS" : "FAIL");
    }

    /// <summary>Process-stable string hash (String.GetHashCode is randomized per process,
    /// which made the gemv parity x-vector differ between runs).</summary>
    static int StableHash(string s)
    {
        uint h = 2166136261u;
        foreach (char c in s) { h = (h ^ c) * 16777619u; }
        return (int)h;
    }

    /// <summary>gemv &lt;tensor&gt; [--seed S] [--rows R] [--device N] — GPU quant GEMV vs CPU reference.</summary>
    static void Gemv(GgufFile gguf, string[] rest)
    {
        var (flags, pos) = ParseArgs(rest, 0);
        string tensorName = pos[0];
        int seed = flags.TryGetValue("seed", out var sd) ? int.Parse(sd) : 12345;
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;

        using var cuda = CreateCuda(dev);
        var kernels = GpuKernels.Compile(cuda);
        var ws = WeightStore.Upload(cuda, gguf, kernels);
        var tv = ws.Get(tensorName);

        int rows = Math.Min(flags.TryGetValue("rows", out var rr) ? int.Parse(rr) : Math.Min(tv.Rows, 256), tv.Rows);
        int cols = tv.Cols;

        // deterministic input vector
        var rng = new Random(seed ^ StableHash(tensorName));
        var x = new float[cols];
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        IntPtr dx = cuda.Alloc((long)cols * 4);
        cuda.HtoD(dx, x);
        IntPtr dy = cuda.Alloc((long)rows * 4);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        kernels.GemvQ(tv, dx, dy);
        cuda.Sync();
        sw.Stop();

        var yGpu = new float[rows];
        cuda.DtoH(dy, yGpu);
        cuda.Free(dx); cuda.Free(dy);

        // CPU reference
        byte[] host = ws.ReadHost(tensorName);
        var yCpu = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            long rs = (long)r * tv.RowBytes;
            float acc = 0;
            for (int c = 0; c < cols; c++)
                acc += CpuDequant.ValueAt(tv.Type, host, rs, c) * x[c];
            yCpu[r] = acc;
        }

        float maxAbs = 0, maxRel = 0;
        int shown = 0;
        for (int r = 0; r < rows; r++)
        {
            float d = Math.Abs(yGpu[r] - yCpu[r]);
            float rel = d / Math.Max(1e-3f, Math.Abs(yCpu[r]));
            if (d > maxAbs) maxAbs = d;
            if (rel > maxRel) maxRel = rel;
            if (d > 1e-3f && shown < 20)
            {
                Console.WriteLine($"  MISMATCH row {r}: gpu={yGpu[r]:F6} cpu={yCpu[r]:F6} diff={d:E3}");
                shown++;
            }
        }
        double gflops = 2.0 * rows * cols / (sw.Elapsed.TotalMilliseconds / 1000.0) / 1e9;
        Console.WriteLine($"tensor {tensorName} {tv.Type} [{tv.Rows}x{tv.Cols}] rows=[0,{rows}) seed={seed}");
        Console.WriteLine($"  gpu gemv: {sw.Elapsed.TotalMilliseconds:F2} ms  ({gflops:F1} GFLOP/s effective)");
        Console.WriteLine($"  max|diff| = {maxAbs:E3}   max rel = {maxRel:E3}");
        Console.Write("  sample gpu: ");
        for (int i = 0; i < Math.Min(6, rows); i++) Console.Write($"{yGpu[i]:F5} ");
        Console.WriteLine();
        Console.Write("  sample cpu: ");
        for (int i = 0; i < Math.Min(6, rows); i++) Console.Write($"{yCpu[i]:F5} ");
        Console.WriteLine();
        Console.WriteLine(maxRel < 2e-3f ? "PASS" : "FAIL");
    }

    /// <summary>
    /// benchgemm [--m N] [--device N] — cuBLAS INT8 (IMMA) vs FP16 GEMM
    /// microbenchmark: quantifies the headroom of a hypothetical INT8 W8A8
    /// prefill path on this GPU. First probes (aType, cType, computeType)
    /// enum triples against a CPU reference on a small GEMM (the values are
    /// not exported from cublas64_12.dll; only an exact int32 match is
    /// accepted, so a mis-typed reinterpretation can't slip through). Then
    /// measures the real prefill GEMM shapes with interleaved f16/int8
    /// rounds (min of 5 rounds x 10 iters each, to cancel 70 W throttle
    /// drift between the two measurements).
    /// </summary>
    static void BenchGemm(GgufFile gguf, string[] rest)
    {
        var (flags, _) = ParseArgs(rest, 0);
        int m = flags.TryGetValue("m", out var ms) ? int.Parse(ms) : 1640;
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;
        using var cuda = CreateCuda(dev);

        // ---- 1. Probe a valid INT8 config against a CPU reference ----
        // sm_75 INT8 MMA granularity is m16n8k32 — use IMMA-friendly dims.
        const int pm = 16, pn = 8, pk = 32;
        var px = new int[pm * pk];
        var pw = new int[pn * pk];
        var rnd = new Random(12345);
        for (int i = 0; i < px.Length; i++) px[i] = rnd.Next(-4, 5);
        for (int i = 0; i < pw.Length; i++) pw[i] = rnd.Next(-4, 5);
        var pxb = new byte[pm * pk];
        var pwb = new byte[pn * pk];
        for (int i = 0; i < px.Length; i++) pxb[i] = (byte)(sbyte)px[i];
        for (int i = 0; i < pw.Length; i++) pwb[i] = (byte)(sbyte)pw[i];
        IntPtr dpx = cuda.Alloc((long)pm * pk), dpw = cuda.Alloc((long)pn * pk), dpy = cuda.Alloc((long)pm * pn * 4);
        cuda.HtoD(dpx, pxb);
        cuda.HtoD(dpw, pwb);

        // Candidate enum values (cudaDataType is small-valued; the FP8/FP4
        // additions came later, so INT8/INT32 must be <= 14; compute types
        // live in the 68..80 block). Values that overflow int8 C wrap and
        // fail the exact-match check, so only true int32-C configs survive.
        // Validated on this cuBLAS (CUDA 12.4): CUDA_R_8I=3, CUDA_R_32I=10,
        // CUBLAS_COMPUTE_32I=72.
        int[] aCand = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
        int[] cCand = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
        int[] tCand = { 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80 };
        int aType = -1, cType = -1, compType = -1;
        var hist = new System.Collections.Generic.Dictionary<int, int>();
        foreach (int a in aCand)
        {
            foreach (int c in cCand)
            {
                foreach (int t in tCand)
                {
                    cuda.Memset(dpy, 0, (long)pm * pn * 4);
                    int st = cuda.GemmExInt(dpx, dpw, dpy, pm, pn, pk, a, c, t);
                    hist[st] = hist.TryGetValue(st, out var hv) ? hv + 1 : 1;
                    if (st != 0) continue;
                    cuda.Sync();
                    var got = new int[pm * pn];
                    cuda.DtoH(dpy, got);
                    bool ok = true;
                    for (int i = 0; i < pm && ok; i++)
                        for (int j = 0; j < pn; j++)
                        {
                            int refv = 0;
                            for (int kk = 0; kk < pk; kk++) refv += px[i * pk + kk] * pw[j * pk + kk];
                            if (got[i * pn + j] != refv) { ok = false; break; }
                        }
                    if (ok) { aType = a; cType = c; compType = t; break; }
                }
                if (aType >= 0) break;
            }
            if (aType >= 0) break;
        }
        Console.WriteLine("probe status histogram: " + string.Join(", ", hist.OrderBy(kv => kv.Key).Select(kv => $"status {kv.Key} x{kv.Value}")));
        if (aType < 0)
        {
            Console.Error.WriteLine("benchgemm: no INT8 GemmEx configuration validated on this cuBLAS build");
            return;
        }
        Console.WriteLine($"int8 config validated: A/B type={aType} C type={cType} compute={compType} ({pm}x{pn}x{pk} exact vs CPU int32 reference)");

        // ---- 2. Throughput on real prefill GEMM shapes ----
        (int n, int k, string name)[] shapes =
        {
            (9216, 2560, "ffn_gate/up"),
            (2560, 9216, "ffn_down   "),
            (6144, 2560, "attn_qkv   "),
        };
        foreach (var (n, k, name) in shapes)
        {
            long xE = (long)m * k, wE = (long)n * k;
            IntPtr dx8 = cuda.Alloc(xE), dw8 = cuda.Alloc(wE), dy8 = cuda.Alloc((long)m * n * 4);
            IntPtr dx16 = cuda.Alloc(xE * 2), dw16 = cuda.Alloc(wE * 2), dy16 = cuda.Alloc((long)m * n * 4);
            cuda.Memset(dx8, 0x21, xE);       // int8 operands = 33 (nonzero, data-independent TC rate)
            cuda.Memset(dw8, 0x21, wE);
            cuda.Memset(dx16, 0x3C, xE * 2);  // f16 ~1.059 (0x3C3C), normal range
            cuda.Memset(dw16, 0x3C, wE * 2);
            for (int i = 0; i < 3; i++)       // warmup (first-call heuristics)
            {
                cuda.GemmF16F32(dx16, dw16, dy16, m, n, k);
                cuda.GemmExInt(dx8, dw8, dy8, m, n, k, aType, cType, compType);
            }
            cuda.Sync();
            const int rounds = 5, iters = 10;
            double bestF = double.MaxValue, bestI = double.MaxValue;
            for (int r = 0; r < rounds; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                for (int i = 0; i < iters; i++) cuda.GemmF16F32(dx16, dw16, dy16, m, n, k);
                cuda.Sync(); sw.Stop();
                if (sw.Elapsed.TotalMilliseconds < bestF) bestF = sw.Elapsed.TotalMilliseconds;
                sw.Restart();
                for (int i = 0; i < iters; i++) cuda.GemmExInt(dx8, dw8, dy8, m, n, k, aType, cType, compType);
                cuda.Sync(); sw.Stop();
                if (sw.Elapsed.TotalMilliseconds < bestI) bestI = sw.Elapsed.TotalMilliseconds;
            }
            double gflop = 2.0 * m * n * k / 1e9;
            double fMs = bestF / iters, iMs = bestI / iters;
            Console.WriteLine($"{name} m={m} n={n} k={k}: f16 {fMs:N3} ms ({gflop / fMs:N1} TFLOP/s) | int8 {iMs:N3} ms ({gflop / iMs:N1} TOPS) | int8 speedup {fMs / iMs:N2}x");
            cuda.Free(dx8); cuda.Free(dw8); cuda.Free(dy8); cuda.Free(dx16); cuda.Free(dw16); cuda.Free(dy16);
        }
    }

    /// <summary>bench &lt;tensor&gt; [--iters N] [--device N] [--fn NAME] [--block B] — GPU-time vs wall-time per GEMV launch.</summary>
    static void Bench(GgufFile gguf, string[] rest)
    {
        var (flags, pos) = ParseArgs(rest, 0);
        string tensorName = pos[0];
        int iters = flags.TryGetValue("iters", out var it) ? int.Parse(it) : 100;
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;
        string fn = flags.TryGetValue("fn", out var fs) ? fs : null;
        int block = flags.TryGetValue("block", out var bs) ? int.Parse(bs) : 128;

        using var cuda = CreateCuda(dev);
        var kernels = GpuKernels.Compile(cuda);
        var ws = WeightStore.Upload(cuda, gguf, kernels);
        var tv = ws.Get(tensorName);

        int rows = tv.Rows, cols = tv.Cols;
        var rng = new Random(12345 ^ StableHash(tensorName));
        var x = new float[cols];
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        IntPtr dx = cuda.Alloc((long)cols * 4);
        cuda.HtoD(dx, x);
        IntPtr dy = cuda.Alloc((long)rows * 4);

        void Launch()
        {
            if (fn == "plane_smemx") { kernels.GemvPlaneSmemx(tv, dx, dy, rows); return; }
            if (fn == null) { kernels.GemvQ(tv, dx, dy, rows); return; }
            if (tv.PlaneMode == 0) kernels.GemvByName(fn, tv.Dev, dx, dy, rows, cols, tv.RowBytes, block);
            else
            {
                long qrb = (tv.PlaneMode <= 2 || tv.PlaneMode == 5) ? tv.Cols / 2 : tv.Cols;
                kernels.GemvByName(fn, tv.PQ, dx, dy, rows, cols, qrb, block);
            }
        }

        // warmup
        for (int i = 0; i < 5; i++) Launch();
        cuda.Sync();

        // GPU time per launch (events bracket each launch)
        IntPtr evStart = cuda.CreateEvent(), evEnd = cuda.CreateEvent();
        double gpuMsTotal = 0;
        for (int i = 0; i < iters; i++)
        {
            cuda.RecordEvent(evStart);
            Launch();
            cuda.RecordEvent(evEnd);
            cuda.SyncEvent(evEnd);
            gpuMsTotal += cuda.ElapsedMs(evStart, evEnd);
        }

        // wall time for iters launches + 1 sync (pipelined)
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iters; i++) Launch();
        cuda.Sync();
        sw.Stop();

        double bytes = tv.PlaneMode != 0 ? tv.PlaneQBytes + tv.PlaneSCBytes : (double)rows * tv.RowBytes;
        double gpuMs = gpuMsTotal / iters;
        double wallMs = sw.Elapsed.TotalMilliseconds / iters;
        Console.WriteLine($"tensor {tensorName} {tv.Type} [{rows}x{cols}] iters={iters} block={block} fn={fn ?? tv.Type.ToString()} bytes={bytes:N0}");
        Console.WriteLine($"  GPU  per launch: {gpuMs:F4} ms  ({bytes / (gpuMs / 1000.0) / 1e9:F1} GB/s)");
        Console.WriteLine($"  wall per launch: {wallMs:F4} ms  ({bytes / (wallMs / 1000.0) / 1e9:F1} GB/s)");
        cuda.DestroyEvent(evStart); cuda.DestroyEvent(evEnd);
        cuda.Free(dx); cuda.Free(dy);
    }

    /// <summary>bw &lt;tensor&gt; [--device N] [--iters N] — raw DRAM read bandwidth of a device buffer.</summary>
    static void Bw(GgufFile gguf, string[] rest)
    {
        var (flags, pos) = ParseArgs(rest, 0);
        string tensorName = pos[0];
        int iters = flags.TryGetValue("iters", out var it) ? int.Parse(it) : 50;
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;

        using var cuda = CreateCuda(dev);
        var kernels = GpuKernels.Compile(cuda);
        var ws = WeightStore.Upload(cuda, gguf, kernels);
        var tv = ws.Get(tensorName);
        // repacked tensors expose only their planes; probe those instead of the (freed) original.
        long bytes = tv.PlaneMode != 0 ? tv.PlaneQBytes + tv.PlaneSCBytes : (long)tv.Rows * tv.RowBytes;
        IntPtr sink = cuda.Alloc(4);

        for (int i = 0; i < 3; i++) kernels.BwProbe(Cuda.Ptr(tv.Dev, 0), sink, bytes);
        cuda.Sync();

        IntPtr evS = cuda.CreateEvent(), evE = cuda.CreateEvent();
        double tot = 0;
        for (int i = 0; i < iters; i++)
        {
            cuda.RecordEvent(evS);
            kernels.BwProbe(Cuda.Ptr(tv.Dev, 0), sink, bytes);
            cuda.RecordEvent(evE);
            cuda.SyncEvent(evE);
            tot += cuda.ElapsedMs(evS, evE);
        }
        double ms = tot / iters;
        Console.WriteLine($"bw {tensorName} bytes={bytes:N0} iters={iters}");
        Console.WriteLine($"  {ms:F4} ms  ->  {bytes / (ms / 1000.0) / 1e9:F1} GB/s read");
        cuda.DestroyEvent(evS); cuda.DestroyEvent(evE); cuda.Free(sink);
    }

    /// <summary>
    /// gen [--prompt TEXT | --prompt-file F] [--max-tokens N] [--device N] [--max-seq N]
    ///     [--no-chat] [--parity] [--topk N] [--prefill-chunk N] [--prefill-min N]
    /// Runs the full engine: tokenize -> prefill -> greedy decode. --parity prints only the
    /// generated token ids (one line) for diffing against an oracle. Prefill is batched
    /// (chunked GEMM) for prompts of --prefill-min tokens or more; --prefill-chunk 0 forces
    /// the per-token path.
    /// </summary>
    static int[] ParseDevices(Dictionary<string, string> flags)
    {
        if (flags.TryGetValue("devices", out var dvs))
        {
            var arr = dvs.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                         .Select(int.Parse).ToArray();
            if (arr.Length != 1 && arr.Length != 2)
                throw new ArgumentException($"--devices must specify 1 or 2 GPUs (got {arr.Length})");
            return arr;
        }
        if (flags.TryGetValue("tp", out var tp) && int.Parse(tp) == 2)
            return new[] { 0, 1 };
        int dev = flags.TryGetValue("device", out var ds) ? int.Parse(ds) : 0;
        return new[] { dev };
    }

    static (IInferenceEngine engine, List<Cuda> cudas, GpuKernels? singleKernels, Engine? singleEngine) CreateInferenceEngine(
        GgufFile gguf, int[] devices, int maxSeq, bool smemx, Action<string>? log)
    {
        var cfg = EngineConfig.From(gguf);
        var cudas = new List<Cuda>(devices.Length);
        try
        {
            Task<HostPleTable?>? pleTask = cfg.IsQwen4
                ? Task.Run(() => HostPleTable.TryOpen(gguf, preload: Environment.GetEnvironmentVariable("T4_PLE_MMAP") != "1", log))
                : null;

            if (devices.Length == 1)
            {
                var cuda = CreateCuda(devices[0]);
                cudas.Add(cuda);
                var kernels = GpuKernels.Compile(cuda);
                kernels.SmemxQ4 = smemx;
                var ws = WeightStore.Upload(cuda, gguf, kernels, log);
                var pleTable = pleTask != null ? pleTask.GetAwaiter().GetResult() : null;
                if (cfg.IsQwen4)
                {
                    var q4 = new Qwen4Engine(cuda, kernels, ws, cfg, maxSeq, pleTable);
                    return (q4, cudas, kernels, null);
                }
                var eng = new Engine(cuda, kernels, ws, cfg, maxSeq);
                return (eng, cudas, kernels, eng);
            }
            else
            {
                log?.Invoke($"[tp=2] initializing GPUs {devices[0]} and {devices[1]}...");
                var cuda0 = CreateCuda(devices[0]);
                cudas.Add(cuda0);
                var cuda1 = CreateCuda(devices[1]);
                cudas.Add(cuda1);

                GpuKernels k0 = null!, k1 = null!;
                WeightStore ws0 = null!, ws1 = null!;
                var t0 = Task.Run(() =>
                {
                    cuda0.BindContext();
                    k0 = GpuKernels.Compile(cuda0);
                    k0.SmemxQ4 = smemx;
                    ws0 = WeightStore.UploadSharded(cuda0, gguf, k0, 0, 2, cfg, log);
                });
                var t1 = Task.Run(() =>
                {
                    cuda1.BindContext();
                    k1 = GpuKernels.Compile(cuda1);
                    k1.SmemxQ4 = smemx;
                    ws1 = WeightStore.UploadSharded(cuda1, gguf, k1, 1, 2, cfg, log);
                });
                Task.WaitAll(t0, t1);
                var pleTable = pleTask != null ? pleTask.GetAwaiter().GetResult() : null;

                if (cfg.IsQwen4)
                {
                    var tp2q4 = new Tp2Qwen4Engine(cuda0, cuda1, k0, k1, ws0, ws1, cfg, maxSeq, pleTable);
                    return (tp2q4, cudas, null, null);
                }
                var tp2 = new Tp2Engine(cuda0, cuda1, k0, k1, ws0, ws1, cfg, maxSeq);
                return (tp2, cudas, null, null);
            }
        }
        catch
        {
            foreach (var c in cudas) c.Dispose();
            throw;
        }
    }

    static void Gen(GgufFile gguf, string[] rest)
    {
        var (flags, pos) = ParseArgs(rest, 0);
        string prompt = flags.TryGetValue("prompt-file", out var pf)
            ? File.ReadAllText(pf)
            : flags.TryGetValue("prompt", out var ps) ? ps : Console.In.ReadToEnd();
        int maxTokens = flags.TryGetValue("max-tokens", out var ms) ? int.Parse(ms) : 64;
        int[] devices = ParseDevices(flags);
        int maxSeq = flags.TryGetValue("max-seq", out var mq) ? int.Parse(mq) : 4096;
        bool noChat = flags.ContainsKey("no-chat");
        bool parity = flags.ContainsKey("parity");
        bool prof = flags.ContainsKey("prof");
        bool kprof = flags.ContainsKey("kprof");
        bool smemx = flags.ContainsKey("smemx");
        int kprofAt = flags.TryGetValue("kprof-at", out var kpa) ? int.Parse(kpa) : 2;
        int kprofN = flags.TryGetValue("kprof-n", out var kpn) ? int.Parse(kpn) : 1;
        int topk = flags.TryGetValue("topk", out var tk) ? int.Parse(tk) : 0;

        var tok = new BpeTokenizer(gguf);
        var style = ChatTemplate.StyleForArchitecture(gguf.GetString("general.architecture"));
        List<int> promptIds;
        if (noChat)
        {
            promptIds = tok.Encode(prompt, parseSpecial: true, addSpecialTokens: false);
        }
        else
        {
            string rendered = ChatTemplate.Render(
                new List<ChatMessage> { new ChatMessage { Role = "user", Content = prompt } },
                enableThinking: !flags.ContainsKey("no-think"), addGenerationPrompt: true, style);
            promptIds = tok.Encode(rendered, parseSpecial: true, addSpecialTokens: false);
        }
        if (maxSeq < 1 || maxSeq > 307200)
            throw new ArgumentException($"max-seq {maxSeq} must be between 1 and 307200");
        if (promptIds.Count + maxTokens > maxSeq)
            throw new ArgumentException($"prompt ({promptIds.Count} tokens) + max-tokens ({maxTokens}) exceeds max-seq {maxSeq}");

        var (engine, cudas, singleKernels, singleEngine) = CreateInferenceEngine(
            gguf, devices, maxSeq, smemx, parity ? null : Console.Error.WriteLine);
        try
        {
            using (engine)
            {
                var cfg = engine.Cfg;
                engine.Prof = prof;

                var sw = System.Diagnostics.Stopwatch.StartNew();
                engine.Reset();
                int pfChunk = flags.TryGetValue("prefill-chunk", out var pcf) ? int.Parse(pcf) : 512;
                int pfMin = flags.TryGetValue("prefill-min", out var pmn) ? int.Parse(pmn) : 6;
                bool batchedPrefill = pfChunk > 0 && promptIds.Count >= pfMin;
                if (prof && singleKernels != null) { singleKernels.Prof = true; singleKernels.ProfBegin(); }
                var pfTracker = parity ? null : new PrefillProgressTracker("[gen]");
                var swPf = System.Diagnostics.Stopwatch.StartNew();
                if (batchedPrefill) engine.Prefill(promptIds.ToArray(), pfChunk, pfTracker == null ? null : (done, total) => pfTracker.Report(done, total));
                else foreach (int id in promptIds) engine.ForwardToken(id);
                swPf.Stop();
                double prefillIssueMs = swPf.Elapsed.TotalMilliseconds;
                engine.Sync();
                double prefillMs = sw.Elapsed.TotalMilliseconds;
                if (!parity) PrefillProgressTracker.LogDone("[gen]", promptIds.Count, 0, prefillMs);
                if (prof && singleKernels != null) { singleKernels.ProfDump(25); singleKernels.Prof = false; }

                var gen = new List<int>();
                double profBody = 0, profHead = 0; int profN = 0;
                bool kprofDone = false; int kprofTok = 0;
                var decTracker = parity ? null : new DecodeProgressTracker("[gen]", maxTokens);

                var mtp = engine as IMtpEngine;
                if (mtp != null && flags.ContainsKey("no-mtp")) mtp.MtpEnabled = false;
                bool useMtp = mtp != null && mtp.HasMtp && mtp.MtpEnabled && !prof && !kprof;
                int endOfTextId = tok.LookupToken("<|endoftext|>");
                int mtpSteps = 0, mtpDrafts = 0, mtpAccepted = 0;

                sw.Restart();
                if (maxTokens > 0)
                {
                    int cur = engine.GreedyNext();
                    gen.Add(cur);
                    decTracker?.Tick(gen.Count);
                    while (gen.Count < maxTokens && cur != cfg.Eos && (endOfTextId < 0 || cur != endOfTextId))
                    {
                        if (useMtp && gen.Count + 1 < maxTokens && engine.Pos + 4 <= engine.MaxSeq)
                        {
                            int maxDraft = Math.Min(5, maxTokens - gen.Count - 1);
                            var res = mtp!.SpeculativeStepGreedy(cur, maxDraft, cfg.Eos, endOfTextId);
                            mtpSteps++;
                            mtpDrafts += mtp.LastDraftCount;
                            mtpAccepted += mtp.LastAcceptedCount;
                            foreach (int id in res)
                            {
                                gen.Add(id);
                                decTracker?.Tick(gen.Count);
                                cur = id;
                                if (gen.Count >= maxTokens || cur == cfg.Eos || (endOfTextId >= 0 && cur == endOfTextId))
                                    break;
                            }
                        }
                        else
                        {
                            if (kprof && singleKernels != null && !kprofDone && gen.Count >= kprofAt) { if (kprofTok == 0) { singleKernels.Prof = true; singleKernels.ProfBegin(); } kprofTok++; }
                            engine.ForwardToken(cur);
                            if (kprof && singleKernels != null && !kprofDone && kprofTok >= kprofN) { engine.Sync(); singleKernels.ProfDump(500); singleKernels.Prof = false; kprofDone = true; }
                            if (prof && singleEngine != null) { engine.Sync(); var (ly, hd) = singleEngine.ReadProfile(); profBody += ly; profHead += hd; profN++; }
                            cur = engine.GreedyNext();
                            gen.Add(cur);
                            decTracker?.Tick(gen.Count);
                        }
                    }
                }
                sw.Stop();

                if (prof && profN > 0)
                    Console.Error.WriteLine($"[prof] decode avg over {profN} tok: body={profBody / profN:F2} ms  head={profHead / profN:F2} ms  total={(profBody + profHead) / profN:F2} ms");

                if (parity)
                {
                    Console.Out.WriteLine(string.Join(" ", gen));
                    return;
                }

                DecodeProgressTracker.LogDone("[gen]", gen.Count, promptIds.Count, prefillMs, sw.Elapsed.TotalMilliseconds);
                double msPerTok = gen.Count > 0 ? sw.Elapsed.TotalMilliseconds / gen.Count : 0;
                string mtpStat = mtpSteps > 0
                    ? $", mtp=({mtpAccepted}/{mtpDrafts} accepted, {(double)(mtpAccepted + mtpSteps) / mtpSteps:F2} tok/step)"
                    : "";
                Console.Error.WriteLine($"[gen] prompt={promptIds.Count} tok, prefill={(batchedPrefill ? $"batched(c={pfChunk})" : "per-token")}={prefillMs:F1} ms " +
                    $"({promptIds.Count / Math.Max(prefillMs, 1e-9) * 1000:F1} tok/s), " +
                    $"gen={gen.Count} tok in {sw.Elapsed.TotalMilliseconds:F1} ms ({(msPerTok > 0 ? 1000.0 / msPerTok : 0):F1} tok/s{mtpStat})");
                if (Environment.GetEnvironmentVariable("T4_HOSTPROF") == "1" && singleEngine != null)
                {
                    var (hms, hc, qkms, pvms) = singleEngine.ReadHostAttnGemm();
                    Console.Error.WriteLine($"[hostprof] prefill host-issue={prefillIssueMs:F1} ms | attn-core: {hc} strided-batched GEMMs host={hms:F1} ms ({hms / Math.Max(hc, 1) * 1000:F0} us/call) gpu: QK={qkms:F1} ms PV={pvms:F1} ms");
                }
                string text = tok.Decode(gen);
                Console.Out.Write(text);
                Console.Out.WriteLine();
                Console.Error.WriteLine("[gen] IDS: " + string.Join(" ", gen));

                if (topk > 0)
                {
                    foreach (var (val, id) in engine.TopK(topk))
                        Console.Error.WriteLine($"  topk: {id,7} {val:F4}");
                }
            }
        }
        finally
        {
            foreach (var c in cudas) c.Dispose();
        }
    }

    static void Serve(GgufFile gguf, string ggufPath, string[] rest)
    {
        var (flags, _) = ParseArgs(rest, 0);
        int[] devices = ParseDevices(flags);
        var opts = new ServeOptions
        {
            Host = flags.TryGetValue("host", out var hs) ? hs : "0.0.0.0",
            Port = flags.TryGetValue("port", out var ps) ? int.Parse(ps) : 80,
            Devices = devices,
            MaxSeq = flags.TryGetValue("max-seq", out var mq) ? int.Parse(mq) : 307200,
            PrefillChunk = flags.TryGetValue("prefill-chunk", out var pcf) ? int.Parse(pcf) : 2048,
            PrefillMin = flags.TryGetValue("prefill-min", out var pmn) ? int.Parse(pmn) : 6,
            ModelName = flags.TryGetValue("model-name", out var mn) ? mn : null,
            DefaultEnableThinking = !flags.ContainsKey("no-think"),
            MtpEnabled = !flags.ContainsKey("no-mtp"),
        };
        if (opts.MaxSeq < 1 || opts.MaxSeq > 307200)
            throw new ArgumentException($"max-seq {opts.MaxSeq} must be between 1 and 307200");

        Console.Error.WriteLine($"[serve] loading tokenizer from {ggufPath}...");
        var tok = new BpeTokenizer(gguf);
        Console.Error.WriteLine($"[serve] initializing {devices.Length} GPU(s): [{string.Join(",", devices)}] (max_seq={opts.MaxSeq})...");
        var (engine, cudas, _, _) = CreateInferenceEngine(gguf, devices, opts.MaxSeq, smemx: false, Console.Error.WriteLine);
        try
        {
            if (engine is IMtpEngine mtp && !opts.MtpEnabled) mtp.MtpEnabled = false;
            using (engine)
                OpenAiServer.Run(engine, tok, engine.Cfg, ggufPath, opts);
        }
        finally
        {
            foreach (var c in cudas) c.Dispose();
        }
    }

    /// <summary>Encode stdin (UTF-8) to token ids; prints ids space-separated on one line.</summary>
    private static void Tok(GgufFile gguf)
    {
        var tok = new BpeTokenizer(gguf);
        string text = Console.In.ReadToEnd();
        var ids = tok.Encode(text, parseSpecial: true, addSpecialTokens: false);
        Console.Out.WriteLine(string.Join(" ", ids));
    }

    private static void Decode(GgufFile gguf, string[] args)
    {
        var tok = new BpeTokenizer(gguf);
        var ids = new List<int>(args.Length);
        foreach (var a in args) ids.Add(int.Parse(a));
        Console.Out.Write(tok.Decode(ids));
    }

    /// <summary>tokchat &lt;role&gt;:&lt;content&gt; ... — renders the chat template, prints RENDER hex + IDS.</summary>
    private static void TokChat(GgufFile gguf, string[] args)
    {
        var msgs = new List<ChatMessage>();
        foreach (var a in args)
        {
            int c = a.IndexOf(':');
            if (c < 0) throw new ArgumentException($"expected role:content, got '{a}'");
            msgs.Add(new ChatMessage { Role = a[..c], Content = a[(c + 1)..] });
        }
        var style = ChatTemplate.StyleForArchitecture(gguf.GetString("general.architecture"));
        string rendered = ChatTemplate.Render(msgs, enableThinking: true, addGenerationPrompt: true, style);
        Console.Out.Write("RENDER_HEX:" + Convert.ToHexString(Encoding.UTF8.GetBytes(rendered)));
        Console.Out.WriteLine();
        var ids = new BpeTokenizer(gguf).Encode(rendered, parseSpecial: true, addSpecialTokens: false);
        Console.Out.WriteLine("IDS:" + string.Join(" ", ids));
    }

    /// <summary>
    /// chatjson [enable_thinking 0|1] — reads a JSON array of {role, content, reasoning_content?}
    /// from stdin, renders the chat template (add_generation_prompt=true), prints RENDER_HEX + IDS.
    /// </summary>
    private static void ChatJson(GgufFile gguf, bool enableThinking)
    {
        string json = Console.In.ReadToEnd();
        using var doc = System.Text.Json.JsonDocument.Parse(json);
        var msgs = new List<ChatMessage>();
        foreach (var el in doc.RootElement.EnumerateArray())
        {
            var m = new ChatMessage { Role = el.GetProperty("role").GetString()! };
            var c = el.GetProperty("content");
            m.Content = c.ValueKind == System.Text.Json.JsonValueKind.String ? c.GetString()! : c.GetRawText();
            if (el.TryGetProperty("reasoning_content", out var rc) && rc.ValueKind == System.Text.Json.JsonValueKind.String)
                m.ReasoningContent = rc.GetString();
            msgs.Add(m);
        }
        var style = ChatTemplate.StyleForArchitecture(gguf.GetString("general.architecture"));
        string rendered = ChatTemplate.Render(msgs, enableThinking, addGenerationPrompt: true, style);
        Console.Out.Write("RENDER_HEX:" + Convert.ToHexString(Encoding.UTF8.GetBytes(rendered)));
        Console.Out.WriteLine();
        var ids = new BpeTokenizer(gguf).Encode(rendered, parseSpecial: true, addSpecialTokens: false);
        Console.Out.WriteLine("IDS:" + string.Join(" ", ids));
    }

    private static void BpeDebug(GgufFile gguf, string text)
    {
        var tok = new BpeTokenizer(gguf);
        var toks = gguf.GetStringArray("tokenizer.ggml.tokens");
        foreach (var id in tok.DebugEncode(text, out var splits))
        {
            foreach (var s in splits)
                Console.WriteLine($"  split '{Hex(s.Text)}' -> norm '{Hex(s.Normalized)}' direct={(s.DirectId >= 0 ? s.DirectId.ToString() : "-")} bpe=[{string.Join(",", s.BpeIds)}]");
            Console.WriteLine($"  => {id,7} '{Hex(toks[id])}'");
        }
    }

    private static void DumpAll(GgufFile gguf)
    {
        Console.WriteLine($"version={gguf.Version} alignment={gguf.Alignment} dataOffset={gguf.DataOffset} fileSize={gguf.FileSize}");
        Console.WriteLine("--- metadata ---");
        DumpKv(gguf, "general.name");
        DumpKv(gguf, "general.architecture");
        DumpKv(gguf, "general.file_type");
        foreach (var key in new[] {
            "qwen35.block_count","qwen35.context_length","qwen35.embedding_length","qwen35.feed_forward_length",
            "qwen35.attention.head_count","qwen35.attention.head_count_kv","qwen35.attention.key_length",
            "qwen35.attention.value_length","qwen35.attention.layer_norm_rms_epsilon",
            "qwen35.attention.rope.freq_base","qwen35.attention.rope.dimension_sections",
            "qwen35.attention.layer_types",
            "qwen35.ssm.conv_kernel","qwen35.ssm.group_count","qwen35.ssm.head_dim",
            "qwen35.ssm.state_size","qwen35.ssm.inner_size",
        }) DumpKv(gguf, key);
        Console.WriteLine("--- tokenizer ---");
        var toks = gguf.GetStringArray("tokenizer.ggml.tokens");
        var merges = gguf.GetStringArray("tokenizer.ggml.merges");
        var scores = gguf.GetF32Array("tokenizer.ggml.scores");
        Console.WriteLine($"tokens={toks?.Length} merges={merges?.Length} scores={scores?.Length}");
        DumpKv(gguf, "tokenizer.ggml.model");
        DumpKv(gguf, "tokenizer.ggml.bos_token_id");
        DumpKv(gguf, "tokenizer.ggml.eos_token_id");
        DumpKv(gguf, "tokenizer.ggml.add_bos_token");
        DumpKv(gguf, "tokenizer.ggml.add_eos_token");
        DumpKv(gguf, "tokenizer.ggml.add_prefix_token");
        DumpKv(gguf, "tokenizer.ggml.add_suffix_token");
        DumpKv(gguf, "tokenizer.ggml.pre");
        var ct = gguf.GetString("tokenizer.chat_template");
        Console.WriteLine($"chat_template length={ct?.Length ?? -1}");
        Console.WriteLine("--- tensors ---");
        DumpTensors(gguf);
    }

    private static void DumpKv(GgufFile gguf, string key)
    {
        var v = gguf.Get(key);
        if (v == null) { Console.WriteLine($"{key}: <absent>"); return; }
        string desc = v.Type switch
        {
            KvType.Str => $"str[{v.Str.Length}] {Truncate(v.Str)}",
            KvType.Bool => $"bool {v.Scalar}",
            KvType.F32 => $"f32 {v.Scalar}",
            KvType.F64 => $"f64 {v.Scalar}",
            KvType.U32 or KvType.I32 => $"{(v.Type == KvType.U32 ? "u32" : "i32")} {v.Scalar}",
            KvType.U64 or KvType.I64 => $"{(v.Type == KvType.U64 ? "u64" : "i64")} {v.Scalar}",
            KvType.Array => DescArray(v),
            _ => v.Type.ToString(),
        };
        Console.WriteLine($"{key}: {desc}");
    }

    private static string DescArray(GgufValue v)
    {
        return v.Items switch
        {
            string[] s => $"array[str;{s.Length}] [{string.Join(" | ", s.Take(6).Select(Truncate))}...]",
            float[] f => $"array[f32;{f.Length}] [{string.Join(", ", f.Take(10))}]",
            int[] i => $"array[i32;{i.Length}] [{string.Join(", ", i.Take(10))}]",
            uint[] u => $"array[u32;{u.Length}] [{string.Join(", ", u.Take(10))}]",
            ulong[] u64 => $"array[u64;{u64.Length}] [{string.Join(", ", u64.Take(10))}]",
            bool[] b => $"array[bool;{b.Length}] [{string.Join(", ", b.Take(10))}]",
            _ => $"array<?>;{v.Items?.Length}",
        };
    }

    private static string Truncate(string s, int max = 96)
    {
        s = s.Replace("\n", "\\n").Replace("\r", "\\r");
        return s.Length <= max ? s : s.Substring(0, max) + $"...(+{s.Length - max})";
    }

    private static void Vocab(GgufFile gguf, string[] args)
    {
        var toks = gguf.GetStringArray("tokenizer.ggml.tokens");
        var types = gguf.GetU32Array("tokenizer.ggml.token_type");
        Console.WriteLine($"tokens={toks.Length} types={types?.Length}");
        if (args.Length == 0) return;
        switch (args[0])
        {
            case "range":
            {
                int lo = int.Parse(args[1]), hi = int.Parse(args[2]);
                for (int i = lo; i <= hi && i < toks.Length; i++)
                    Console.WriteLine($"{i,7} t{types[i]} {Hex(toks[i])}");
                break;
            }
            case "special":
            {
                for (int i = 0; i < toks.Length; i++)
                    if (types[i] == 3 || types[i] == 4)
                        Console.WriteLine($"{i,7} t{types[i]} {Hex(toks[i])}");
                break;
            }
            case "find":
            {
                string needle = args[1];
                for (int i = 0; i < toks.Length; i++)
                    if (toks[i] == needle)
                        Console.WriteLine($"{i,7} t{types[i]} {Hex(toks[i])}");
                break;
            }
            default:
                Console.Error.WriteLine("usage: vocab range <lo> <hi> | vocab special | vocab find <text>");
                break;
        }
    }

    private static string Hex(string s)
    {
        var bytes = Encoding.UTF8.GetBytes(s);
        var sb = new StringBuilder();
        foreach (var b in bytes)
        {
            if (b >= 0x20 && b < 0x7f) sb.Append((char)b);
            else sb.Append("\\x").Append(b.ToString("x2"));
        }
        return sb.ToString();
    }

    private static void DumpTensors(GgufFile gguf)
    {
        long total = 0;
        var byType = new SortedDictionary<GgmlType, (int count, long bytes)>();
        foreach (var t in gguf.Tensors)
        {
            total += t.Bytes;
            var e = byType.TryGetValue(t.Type, out var cur) ? cur : (0, 0);
            byType[t.Type] = (e.count + 1, e.bytes + t.Bytes);
            Console.WriteLine($"{t.Name,-52} {t.Type,-6} [{string.Join("x", t.Shape),-18}] {t.Bytes,12:N0} bytes  off=0x{t.DataOffset:X}");
        }
        Console.WriteLine($"--- {gguf.Tensors.Count} tensors, {total:N0} bytes total ---");
        foreach (var (t, e) in byType)
            Console.WriteLine($"  {t,-6} {e.count,4} tensors {e.bytes,12:N0} bytes");
    }
}