# q4m.ps1 - 自包含 bundle 的引擎（20261212-03）
# 子命令：check（只算账，不加载模型）| start | stop | status | smoke（小模型冒烟，不建显存上下文）
# 口径抄 20261211-12/run_q4m.py：预检（注册表 VGM + WDDM + 提交内存 + 实测余量 13.0 GiB）、
# HOME 补丁（少了它新机器直接崩 strlen(NULL)）、只按自己记录的 pid 收尾。
# 红线：不按进程名 kill；不改 carve-out / 驱动 / 注册表；一切路径相对本脚本所在目录。

param(
    [Parameter(Position = 0)][string]$Cmd = 'check',
    [string]$Config = '',
    [string[]]$Set = @(),
    [int]$Port = 0,
    [int]$TimeoutSec = 0,
    [switch]$Yes,
    [switch]$Keep
)

$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}

$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$G = 1GB

function J($p) { if ([IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $HERE $p } }
function R2($v) { if ($null -eq $v) { 'None' } else { [math]::Round($v, 2) } }
# 打印一律走 Write-Host：Write-Output 会被调用方的赋值吃掉（Show-Check / Start-Server 的返回值都靠管道，
# 用 Write-Output 就一行都看不见——这是上一版「跑完没输出」的原因）。
function L($m) { Write-Host $m }

# ---------------- 配置 ----------------
$CFG = [ordered]@{}
$cfgPath = if ($Config) { J $Config } else { Join-Path $HERE 'config.txt' }
if (Test-Path $cfgPath) {
    foreach ($ln in (Get-Content -Path $cfgPath -Encoding UTF8)) {
        $s = ($ln -split '#', 2)[0].Trim()
        if ($s -and $s.Contains('=')) {
            $k, $v = $s -split '=', 2
            $CFG[$k.Trim()] = $v.Trim()
        }
    }
}
foreach ($kv in $Set) {
    # 一个 -Set 里可以用分号串多条（-File 传数组时逗号会被拼成一个字符串，分号更稳）
    foreach ($one in ($kv -split ';')) {
        if ($one -match '^\s*([A-Za-z0-9_]+)=(.*)$') { $CFG[$matches[1]] = $matches[2].Trim() }
    }
}
function g($k, $d = '') { if ($CFG.Contains($k) -and $CFG[$k] -ne '') { $CFG[$k] } else { "$d" } }
function gf($k, $d) { $t = g $k ''; if ($t -eq '') { return [double]$d }; try { return [double]$t } catch { return [double]$d } }

$GGML_BLOCK = @{ 0 = @(1, 4); 1 = @(1, 2); 30 = @(1, 2); 2 = @(32, 18); 3 = @(32, 20); 4 = @(32, 22); 5 = @(32, 24); 8 = @(32, 34); 12 = @(256, 144); 13 = @(256, 176); 14 = @(256, 210); 20 = @(32, 17); 23 = @(256, 132); 26 = @(256, 156) }
$KV_BPE = @{ f32 = 4.0; f16 = 2.0; bf16 = 2.0; q8_0 = 34 / 32; q4_0 = 18 / 32; q4_1 = 20 / 32; iq4_nl = 17 / 32 }

# ---------------- GGUF 账（读文件头，不加载模型） ----------------
function ReadStr($br) {
    # 词表里有 24 万条字符串，单条很短；上限放宽只为了「读到错位就报错」，不是限制正常文件
    $n = [int64]($br.ReadUInt64())
    if ($n -lt 0 -or $n -gt 1048576) { throw "GGUF 字符串长度异常：$n" }
    [Text.Encoding]::UTF8.GetString($br.ReadBytes([int]$n))
}
function ReadVal($br, $t) {
    switch ($t) {
        0 { $br.ReadByte() } 1 { $br.ReadSByte() }
        2 { $br.ReadUInt16() } 3 { $br.ReadInt16() }
        4 { $br.ReadUInt32() } 5 { $br.ReadInt32() }
        6 { $br.ReadSingle() } 7 { $br.ReadByte() }
        8 { ReadStr $br }
        9 {
            $et = $br.ReadUInt32(); $n = [int64]($br.ReadUInt64())
            if ($n -lt 0 -or $n -gt 4194304) { throw "GGUF 数组长度异常：$n" }
            $acc = @(); $cap = [math]::Min([int]$n, 64)
            for ($j = 0; $j -lt [int]$n; $j++) { $v = ReadVal $br $et; if ($j -lt $cap) { $acc += $v } }
            ,$acc
        }
        10 { $br.ReadUInt64() } 11 { $br.ReadInt64() } 12 { $br.ReadDouble() }
        default { throw "GGUF 未知值类型 $t" }
    }
}
function Read-Gguf([string]$path, [string]$wantTensor) {
    if (-not (Test-Path $path)) { return [pscustomobject]@{ ok = $false; note = "读不到文件：$path" } }
    $fs = [IO.File]::OpenRead($path)
    try {
        $br = New-Object IO.BinaryReader($fs)
        if ([Text.Encoding]::ASCII.GetString($br.ReadBytes(4)) -ne 'GGUF') { return [pscustomobject]@{ ok = $false; note = '不是 GGUF' } }
        $ver = $br.ReadUInt32(); $nT = [int64]($br.ReadUInt64()); $nKV = [int64]($br.ReadUInt64())
        $meta = @{}
        for ($i = 0; $i -lt $nKV; $i++) {
            $k = ReadStr $br; $t = $br.ReadUInt32()
            $meta[$k] = ReadVal $br $t
        }
        $ple = [int64]0; $pleType = ''
        for ($i = 0; $i -lt $nT; $i++) {
            $nm = ReadStr $br
            $nd = [int]$br.ReadUInt32()
            $dims = @(); $ne = [int64]1
            for ($d = 0; $d -lt $nd; $d++) { $q = [int64]($br.ReadUInt64()); $dims += $q; $ne *= $q }
            $ty = [int]$br.ReadUInt32()
            # 字段到 offset 为止：gguf.cpp:668-764 里每个 tensor 只有 name/n_dims/dims/type/offset，
            # 没有 per-tensor alignment（数据段的对齐是整段一次 pad，见 :777），多读 4 字节就会错位。
            [void]$br.ReadUInt64()
            if ($nm -eq $wantTensor) {
                $blk = if ($GGML_BLOCK.ContainsKey($ty)) { $GGML_BLOCK[$ty] } else { @(1, 2) }
                $bs = [int64]$blk[0]; $tsz = [int64]$blk[1]
                $ple = [int64][math]::Ceiling($ne / $bs) * $tsz
                $pleType = "ggml_type_$ty"
            }
        }
        return [pscustomobject]@{ ok = $true; version = $ver; n_tensors = $nT; meta = $meta; ple_bytes = $ple; ple_type = $pleType; note = '' }
    } finally { $fs.Dispose() }
}

# ---------------- 读数 ----------------} 
function Get-Mem {
    if (-not ('Q4M.MEM' -as [type])) {
        Add-Type -Namespace Q4M -Name MEM -MemberDefinition @'
[StructLayout(LayoutKind.Sequential)]
public class MEMORYSTATUSEX { public uint dwLength; public uint dwMemoryLoad; public ulong ullTotalPhys; public ulong ullAvailPhys; public ulong ullTotalPageFile; public ulong ullAvailPageFile; public ulong ullTotalVirtual; public ulong ullAvailVirtual; public ulong ullAvailExtendedVirtual; }
[System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError=true)]
public static extern bool GlobalMemoryStatusEx(MEMORYSTATUSEX lpBuffer);
public static MEMORYSTATUSEX Get() { MEMORYSTATUSEX m = new MEMORYSTATUSEX(); m.dwLength = (uint)System.Runtime.InteropServices.Marshal.SizeOf(typeof(MEMORYSTATUSEX)); GlobalMemoryStatusEx(m); return m; }
'@ -ErrorAction SilentlyContinue
    }
    $m = [Q4M.MEM]::Get()
    [pscustomobject]@{
        phys_avail = [double]$m.ullAvailPhys / $G
        commit_free = [double]$m.ullAvailPageFile / $G
        commit_total = [double]$m.ullTotalPageFile / $G
    }
}
function Get-Carveout {
    $base = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    $out = [pscustomobject]@{ ok = $false; GiB = $null; note = '' }
    try {
        foreach ($k in (Get-ChildItem $base -ErrorAction SilentlyContinue)) {
            if ($k.PSChildName -notmatch '^\d{4}$') { continue }
            try {
                $p = Get-ItemProperty -Path $k.PSPath -Name 'HardwareInformation.qwMemorySize' -ErrorAction Stop
                $v = $p.'HardwareInformation.qwMemorySize'
                if ($v -is [byte[]]) { $v = [BitConverter]::ToUInt64($v, 0) }
                if ($v -and ([double]$v / $G) -gt 4) { $out.GiB = [double]$v / $G; $out.ok = $true }
            } catch { }
        }
        if (-not $out.ok) { $out.note = '注册表里读不到 HardwareInformation.qwMemorySize（驱动未装或未设 carve-out）' }
    } catch { $out.note = "注册表读取失败：$($_.Exception.Message)" }
    return $out
}
function Get-Wddm {
    $r = [pscustomobject]@{ ok = $false; total = $null; procs = @{}; note = '' }
    try {
        $a = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
        $p = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop).CounterSamples
        $tot = 0.0
        foreach ($s in $a) { if ([double]$s.CookedValue -gt $tot) { $tot = [double]$s.CookedValue } }
        # 计数器给的是字节，统一换成 GiB（这里不换，预检里就会出现「可用 = -681 亿 GiB」那种荒谬数字）
        $r.total = $tot / $G
        foreach ($s in $p) {
            if ($s.InstanceName -match 'pid_(\d+)_') {
                $id = [int]$matches[1]
                if (-not $r.procs.ContainsKey($id)) { $r.procs[$id] = 0.0 }
                $r.procs[$id] += [double]$s.CookedValue / $G
            }
        }
        $r.ok = ($r.procs.Count -gt 0)
        if (-not $r.ok) { $r.note = '按进程的显存读数全为 0（可能没有 GPU 进程）' }
    } catch { $r.note = "显存读数失败：$($_.Exception.Message)" }
    return $r
}

# ---------------- 运行时目录（第三次窗口的教训：起服务之前就必须建好且可写） ----------------
function Ensure-Dirs {
    $ok = $true
    foreach ($d in @('logs', 'state')) {
        $p = Join-Path $HERE $d
        try {
            if (-not (Test-Path $p)) { New-Item -ItemType Directory -Path $p -Force | Out-Null }
            $probe = Join-Path $p '.q4m_probe'
            Set-Content -Path $probe -Value 'ok' -NoNewline
            Remove-Item $probe -Force
            L "目录 ｜ $d → 可写"
        } catch { $ok = $false; L "目录 ｜ $d → 不可写：$($_.Exception.Message)" }
    }
    if (-not $ok) { L '目录结论：不可写 → 不起服务' }
    return $ok
}

# ---------------- 子进程环境（HOME 补丁必须在） ----------------
function Set-ChildEnv {
    if ($env:HOME) { $home2 = $env:HOME; $src = '继承已有 HOME' }
    elseif ($env:USERPROFILE) { $home2 = $env:USERPROFILE; $src = '没有 HOME，用 USERPROFILE 补' }
    else { $home2 = $HERE; $src = '没有 HOME 也没有 USERPROFILE，用脚本目录补' }
    $env:HOME = $home2
    $env:HON6_MTP_VOCAB = g 'HON6_MTP_VOCAB' '0'
    $rt = J (g 'HON6_RT' 'bin\hon6rt.dll')
    $env:LLAMA_NO_COUT = '1'
    foreach ($k in @($CFG.Keys)) { if ($k -like 'HON6_*' -and $k -ne 'HON6_RT') { Set-Item -Path "Env:$k" -Value (g $k) } }
    $env:HON6_RT = $rt
    $env:HIP_PATH = J 'runtime'
    $env:HIP_PATH_70 = J 'runtime'
    $env:HIP_PLATFORM = 'amd'
    $env:ROCBLAS_PATH = Join-Path (J 'runtime') 'rocblas'
    $env:PATH = (J 'bin') + ';' + (J 'runtime') + ';' + $env:PATH
    L "环境 ｜ 子进程 HOME=$env:HOME（$src）｜ HON6_MTP_VOCAB=$env:HON6_MTP_VOCAB"
    L "环境 ｜ HON6_RT=$(if (Test-Path $rt) { $rt } else { 'MISSING: ' + $rt })"
}

# ---------------- 预检 ----------------
function Get-Preflight {
    $mp = J (g 'MODEL' '')
    $want = g 'PLE_TENSOR' 'per_layer_token_embd.weight'
    $acct = [ordered]@{ model = $mp; exists = Test-Path $mp; total = 0.0; ple = 0.0; on_gpu = 0.0; arch = ''; note = '' }
    $kv = [ordered]@{ GiB = 0.0; ctx = [int](g 'CTX' 4096); note = '' }
    if ($acct.exists) {
        $acct.total = (Get-Item $mp).Length / $G
        $gi = Read-Gguf $mp $want
        if ($gi.ok) {
            $acct.arch = "$($gi.meta['general.architecture'])"
            $acct.ple = $gi.ple_bytes / $G
            $arch = $acct.arch
            $nl = [int]($gi.meta["$arch.block_count"]); $nh = [int]($gi.meta["$arch.attention.head_count"]); $nkv = [int]($gi.meta["$arch.attention.head_count_kv"]); $emb = [int]($gi.meta["$arch.embedding_length"])
            $hd = if ($nh) { [int]($emb / $nh) } else { 0 }
            if ($nl -and $nkv -and $hd) {
                $bk = $KV_BPE[(g 'KV_TYPE_K' 'f16').ToLower()]; $bv = $KV_BPE[(g 'KV_TYPE_V' 'f16').ToLower()]
                $kv.GiB = $kv.ctx * $nl * $nkv * $hd * ($bk + $bv) / $G
                $kv.n_layer = $nl; $kv.n_head_kv = $nkv; $kv.head_dim = $hd
            } else { $kv.note = 'GGUF 缺结构参数 → KV 按 0' }
        } else { $acct.note = $gi.note }
        if ((g 'PLE_ON' '').ToUpper() -eq 'CPU') { $acct.on_gpu = ($acct.total - $acct.ple) } else { $acct.on_gpu = $acct.total }
    } else { $acct.note = 'MODEL 读不到 → 账按 0，预检不可信' }

    $cpuOnly = ((g 'DEVICE' '').Trim().ToLower() -eq 'none') -or ([int](g 'NGL' 0) -eq 0)
    if ($cpuOnly) { $acct.on_gpu = 0.0 }

    $mem = Get-Mem; $carve = Get-Carveout; $wd = Get-Wddm
    $free = if ($carve.ok -and ($null -ne $wd.total)) { $carve.GiB - $wd.total } else { $null }
    $mfix = gf 'MARGIN_FIXED_GB' 13.0; $mratio = gf 'MARGIN_RATIO' 0.0
    $margin = $mfix + $mratio * $acct.on_gpu
    if ((g 'MARGIN_GB' '') -ne '') { $margin = gf 'MARGIN_GB' 0 }
    $commitMin = gf 'COMMIT_MIN_GB' 4
    $pleHost = if ((g 'PLE_ON' '').ToUpper() -eq 'CPU') { $acct.ple } else { 0.0 }
    $needGpu = $acct.on_gpu + $kv.GiB + $margin
    $needCommit = $pleHost + $commitMin

    $lines = @()
    $lines += "预算（注册表 VGM）= $(R2 $carve.GiB) GiB ｜ 整卡 WDDM 按进程求和 = $(R2 $wd.total) GiB ｜ 真实可用 = $(R2 $free) GiB"
    $lines += ("需要上卡 = 权重 {0}（模型合计 {1}，PLE 表 {2}，PLE_ON={3}）+ KV {4}（ctx {5}, -ctk/{6} -ctv/{7}）+ 余量 {8} = {9} GiB" -f `
            (R2 $acct.on_gpu), (R2 $acct.total), (R2 $acct.ple), (g 'PLE_ON' '-'), (R2 $kv.GiB), $kv.ctx, (g 'KV_TYPE_K' '-'), (g 'KV_TYPE_V' '-'), (R2 $margin), (R2 $needGpu))
    $lines += "余量算法：MARGIN_FIXED_GB {0} + MARGIN_RATIO {1} × 权重 {2}（实测口径：权重之外多占 11.95~13.91 GiB，与权重无关）" -f (R2 $mfix), $mratio, (R2 $acct.on_gpu)
    $ok = $true
    if ($cpuOnly) {
        $lines += "CPU 档（-ngl $(g 'NGL' 0) / --device $(if (g 'DEVICE' '') { g 'DEVICE' '' } else { '(auto)' })）→ 显存门槛不适用"
    } elseif ($null -eq $free) {
        $lines += "占用读数失败（$($carve.note)$($wd.note)）→ 不敢放行"; $ok = $false
    } elseif ($needGpu -gt $free) {
        $lines += ("显存不够：差 {0} GiB（腾显存 / 降 ctx / 换档；本包不动 carve-out）" -f (R2 ($needGpu - $free))); $ok = $false
    } else {
        $lines += ("显存够：可用 {0} − 需要 {1} = 余 {2} GiB" -f (R2 $free), (R2 $needGpu), (R2 ($free - $needGpu)))
    }
    $lines += ("提交内存：现在余 {0} ｜ 要求 ≥ {1}（PLE 放主机 {2} + 下限 {3}）｜ 物理可用 {4} GiB" -f `
            (R2 $mem.commit_free), (R2 $needCommit), $(if ($pleHost) { "要 $(R2 $pleHost)" } else { '不要' }), (R2 $commitMin), (R2 $mem.phys_avail))
    if ($mem.commit_free -lt $needCommit) {
        $lines += ("提交内存不够：差 {0} GiB（关掉吃内存的程序，尤其正在服务的其它模型）" -f (R2 ($needCommit - $mem.commit_free))); $ok = $false
    }
    if (-not $acct.exists) { $lines += "模型文件缺失：$mp"; $ok = $false }
    foreach ($bin in @('bin\llama-server.exe', (g 'HON6_RT' 'bin\hon6rt.dll'), 'runtime\amdhip64_7.dll', 'runtime\rocblas.dll', 'bin\libomp140.x86_64.dll')) {
        if (-not (Test-Path (J $bin))) { $lines += "缺文件：$bin"; $ok = $false }
    }
    $acct.need_gpu = $needGpu; $acct.need_commit = $needCommit; $acct.margin = $margin
    return [pscustomobject]@{ ok = $ok; lines = $lines; acct = $acct; kv = $kv; free = $free; carve = $carve; wd = $wd; mem = $mem; cpu_only = $cpuOnly }
}

function Show-Check {
    $pf = Get-Preflight
    foreach ($ln in $pf.lines) { L "预检 ｜ $ln" }
    L ("预检结论：{0}" -f $(if ($pf.ok) { '够' } else { '不够' }))
    return $pf
}

# ---------------- carve-out 防呆（只读比对，不改） ----------------
function Carveout-Gate {
    $carve = Get-Carveout
    $tol = gf 'CARVEOUT_TOL_GB' 4
    $want = gf 'CARVEOUT_EXPECT_GB' 0
    L ''
    L "防呆 ｜ 注册表实测 carve-out = $(R2 $carve.GiB) GiB ｜ 配置声明 = $(R2 $want) GiB ｜ 容差 ±$([int]$tol) GiB"
    if (-not $carve.ok) { L '防呆 ｜ 读不到实测值 → 拒绝（驱动没装好或注册表键缺失）'; return $false }
    $d = [math]::Abs($want - $carve.GiB)
    if ($d -gt $tol) { L ("防呆 ｜ 对不上：差 {0} GiB > 容差 {1} → 拒绝" -f (R2 $d), [int]$tol); return $false }
    L ("防呆 ｜ 对得上：差 {0} GiB → 放行" -f (R2 $d))
    if (-not $Yes) {
        $ans = Read-Host '将建立 GPU 上下文并加载权重（正在服务的其它模型会被逐出）。继续？[y/N]'
        if ($ans -notmatch '^[yY]') { L '用户取消'; return $false }
    }
    return $true
}

# ---------------- pid 记录 ----------------
$PIDFILE = Join-Path $HERE 'state\q4m.pid'
function Read-Pid {
    if (-not (Test-Path $PIDFILE)) { return $null }
    $t = (Get-Content $PIDFILE -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($t -match '^\s*(\d+)') { return [int]$matches[1] }
    return $null
}
function Write-Pid($pid2) {
    if (-not (Test-Path (Join-Path $HERE 'state'))) { New-Item -ItemType Directory -Path (Join-Path $HERE 'state') -Force | Out-Null }
    Set-Content -Path $PIDFILE -Value "$pid2" -NoNewline -Encoding ASCII
    $back = (Get-Content $PIDFILE -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ("$back".Trim() -ne "$pid2") { throw "pid 文件读回不一致：写 $pid2 读到 $back" }
    return $PIDFILE
}
function Pid-Alive($p) { if ($null -eq $p) { return $false }; [bool](Get-Process -Id $p -ErrorAction SilentlyContinue) }

# 端口记录：用户手填端口最容易填错（上一次的旧端口），所以起服务成功后单独记一份，status 直接读
$PORTFILE = Join-Path $HERE 'state\q4m.port'
function Write-Port($pt) {
    if (-not (Test-Path (Join-Path $HERE 'state'))) { New-Item -ItemType Directory -Path (Join-Path $HERE 'state') -Force | Out-Null }
    Set-Content -Path $PORTFILE -Value "$pt" -NoNewline -Encoding ASCII
    return $PORTFILE
}
function Read-Port {
    if (Test-Path $PORTFILE) {
        $t = (Get-Content $PORTFILE -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($t -match '\d+') { return [int]$matches[0] }
    }
    return $null
}

# ---------------- 起服务 ----------------
function Get-Args($port, $cpuOnlySmoke) {
    $a = @('--model', (J (g 'MODEL' '')), '--host', '127.0.0.1', '--port', "$port")
    $map = @{ NGL = '-ngl'; CTX = '-c'; BATCH = '-b'; UBATCH = '-ub'; PARALLEL = '--parallel'; FLASH_ATTN = '-fa'; KV_TYPE_K = '-ctk'; KV_TYPE_V = '-ctv'; THREADS = '-t'; DEVICE = '--device'; LOAD_MODE = '-lm' }
    foreach ($k in 'NGL', 'CTX', 'BATCH', 'UBATCH', 'PARALLEL', 'FLASH_ATTN', 'KV_TYPE_K', 'KV_TYPE_V', 'THREADS', 'DEVICE', 'LOAD_MODE') {
        $v = g $k ''
        if ($cpuOnlySmoke -and ($k -eq 'NGL' -or $k -eq 'DEVICE')) { continue }
        if ($v -ne '') { $a += @($map[$k], $v) }
    }
    if ($cpuOnlySmoke) { $a += @('-ngl', '0', '--device', 'none') }
    if ((g 'PLE_ON' '') -ne '' -and (g 'PLE_TENSOR' '') -ne '' -and -not $cpuOnlySmoke) {
        $buft = g 'PLE_BUFT' ''
        if ($buft -eq '') { $pu = (g 'PLE_ON' '').ToUpper(); $buft = @{ CPU = 'CPU'; GPU = 'ROCm0' }[$pu]; if (-not $buft) { $buft = $pu } }
        $a += @('--override-tensor', "$(g 'PLE_TENSOR')=$buft")
    }
    $a += @('--no-webui', '-lv', '4')
    if ($cpuOnlySmoke) { $a += @('-fit', 'off') }
    return $a
}
function Free-Port {
    if ($Port -gt 0) { return $Port }
    $c = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, 0)
    $c.Start(); $p = $c.LocalEndpoint.Port; $c.Stop(); return $p
}
function Wait-Health($port, $deadline, $procObj, $errLog) {
    while ((Get-Date) -lt $deadline) {
        if ($procObj -and $procObj.HasExited) { return "服务进程提前退出 exit=0x{0:X8}" -f $procObj.ExitCode }
        try {
            $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$port/health" -TimeoutSec 10
            $body = $r.Content
            if ($r.StatusCode -eq 200 -and $body -match '"status"\s*:\s*"ok"') { return $null }
        } catch {}
        Start-Sleep -Seconds 5
    }
    return "等 /health 超时（尾部日志见 $errLog）"
}
function Start-Server([bool]$smokeMode) {
    if (-not (Ensure-Dirs)) { return 2 }
    $old = Read-Pid
    if (Pid-Alive $old) { L "已有一个服务在跑（pid=$old）。先运行 停止.bat"; return 2 }
    if (Test-Path $PIDFILE) { L "清掉上次留下的 pid 记录（pid=$old 已不存在）"; Remove-Item $PIDFILE -Force }

    if ($smokeMode) {
        # 冒烟：小模型 + -ngl 0 --device none（不建显存上下文、不挂引擎），预检也按这份小账算
        $CFG['MODEL'] = g 'SMOKE_MODEL' ''
        $CFG['NGL'] = '0'; $CFG['DEVICE'] = 'none'; $CFG['PLE_ON'] = ''; $CFG['PLE_TENSOR'] = ''
        if (-not (Test-Path (J (g 'MODEL' '')))) { L "冒烟 ｜ 小模型不存在：$(g 'MODEL' '')"; return 2 }
        L ''
        L '冒烟 ｜ 用小模型 + -ngl 0 --device none：不建显存上下文、不挂引擎'
        $pf = Show-Check
        if (-not $pf.ok) { L '冒烟 ｜ 预检不过 → 不起服务'; return 2 }
    } else {
        $pf = Show-Check
        if (-not $pf.ok) { L '预检不过 → 不起服务'; return 2 }
        if (-not (Carveout-Gate)) { return 2 }
    }
    Set-ChildEnv

    $port = Free-Port
    $ts = Get-Date -Format 'yyyyMMdd-HHmmss'
    $outLog = Join-Path $HERE "logs\server-$ts.log"
    $errLog = Join-Path $HERE "logs\server-$ts-err.log"
    $mp = if ($smokeMode) { J (g 'SMOKE_MODEL' '') } else { J (g 'MODEL' '') }
    $argv = Get-Args $port $smokeMode
    L ''
    L "起服务 ｜ $(J 'bin\llama-server.exe')"
    L "参数 ｜ $($argv -join ' ')"
    $p = Start-Process -FilePath (J 'bin\llama-server.exe') -ArgumentList $argv -WorkingDirectory $HERE `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog -WindowStyle Hidden -PassThru
    L "进程 ｜ pid=$($p.Id)"
    $pth = Write-Pid $p.Id
    L "pid 记录 ｜ $pth（读回 = $(Get-Content $pth)）"

    $deadline = (Get-Date).AddSeconds($(if ($TimeoutSec) { $TimeoutSec } elseif ($smokeMode) { 180 } else { 900 }))
    $err = Wait-Health $port $deadline $p $errLog
    if ($err) {
        L "健康检查 ｜ 失败：$err"
        if (Pid-Alive $p.Id) { L '收尾（按 pid）…'; Stop-ByPid | Out-Null }
        L "日志 ｜ $outLog / $errLog"
        return 3
    }
    L "健康检查 ｜ /health 200 ok（port=$port）"
    Write-Port $port
    L "端口记录 ｜ $PORTFILE（`q4m.ps1 status` 直接读它，不用翻日志）"
    L "接口 ｜ http://127.0.0.1:$port/v1/chat/completions ｜ 界面 ｜ webui\index.html（浏览器直接打开这个文件）"
    L "提示 ｜ 引擎挂载行要等你发第一句话才出现；之后用 `q4m.ps1 status` 一并回显挂没挂"
    if ($smokeMode) {
        try {
            $body = @{ model = 'q4m'; messages = @(@{ role = 'user'; content = '只回一个字：好' }); max_tokens = 8; temperature = 0 } | ConvertTo-Json -Depth 5
            $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$port/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 180
            L "对话 ｜ HTTP $($r.StatusCode) 返回：$($r.Content.Substring(0, [math]::Min(140, $r.Content.Length)))"
        } catch { L "对话 ｜ 失败：$($_.Exception.Message)" }
        if ($Keep) {
            L '冒烟 ｜ -Keep：服务留着，用 停止.bat 收尾（专门用来验停止路径）'
        } else {
            L '冒烟 ｜ 按 pid 收尾'
            Stop-ByPid | Out-Null
            L '冒烟五步 ｜ 起服务 / 写 pid / /health / 按 pid 收尾 / 复核消失 —— 见上面各行'
        }
    } else {
        L ''
        L '服务在后台运行。关掉这个窗口不会停它；要停用 停止.bat。'
    }
    return 0
}

# ---------------- 停止（只按记录的 pid，绝不按名字） ----------------
function Stop-ByPid {
    $p = Read-Pid
    if ($null -eq $p) { L "停止 ｜ 没有 pid 记录（$PIDFILE 不存在）"; return $true }
    $proc2 = Get-Process -Id $p -ErrorAction SilentlyContinue
    if (-not $proc2) { L "停止 ｜ pid=$p 已经不存在，只清记录"; Remove-Item $PIDFILE -Force -ErrorAction SilentlyContinue; return $true }
    $path = ''
    try { $path = $proc2.Path } catch {}
    if ($path -and -not $path.StartsWith($HERE, [StringComparison]::OrdinalIgnoreCase)) {
        L "停止 ｜ pid=$p 的可执行路径不在本包内（$path）→ 拒绝动它"; return $false
    }
    $before = (Get-Wddm).procs[$p]
    L "停止 ｜ 按 pid 收尾：pid=$p 名字=$($proc2.ProcessName) 本 pid 显存读数=$(R2 $before) GiB"
    Stop-Process -Id $p -Force
    $gone = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 500
        if (-not (Pid-Alive $p)) { $gone = $true; break }
    }
    $after = (Get-Wddm)
    L ("复核 ｜ pid {0} 已消失={1} ｜ 本 pid 显存读数残留 = {2} GiB ｜ 整卡 WDDM = {3} GiB" -f $p, $gone, $(if ($after.procs.ContainsKey($p)) { R2 $after.procs[$p] } else { '0.00' }), (R2 $after.total))
    if ($gone) { Remove-Item $PIDFILE -Force -ErrorAction SilentlyContinue; Remove-Item $PORTFILE -Force -ErrorAction SilentlyContinue; L "停止 ｜ pid 与端口记录已清除" }
    return $gone
}

function Show-Mount([string]$logGlob = '') {
    # 挂没挂只看日志：挂载行是在「第一次生成」时才打的（模型加载完不打），所以没发过请求的日志里查不到属正常
    $g = if ($logGlob) { J $logGlob } else { Join-Path $HERE 'logs\server-*-err.log' }
    $f = Get-ChildItem $g -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $f) { L '引擎 ｜ 找不到服务日志（logs\server-*-err.log）'; return }
    $txt = Get-Content $f.FullName -Encoding UTF8 -ErrorAction SilentlyContinue
    $loaded = @($txt | Select-String -Pattern 'hon6rt: 已加载' -Encoding UTF8)
    $reject = @($txt | Select-String -Pattern '当前模型不支持，生成退回|dlopen|符号缺失' -Encoding UTF8)
    $kvbad = @($txt | Select-String -Pattern 'KV 不是 f16' -Encoding UTF8)
    $gen = @($txt | Select-String -Pattern 'processing task' -Encoding UTF8)
    L "引擎 ｜ 日志 $($f.Name)（$($f.Length) B，最后写入 $($f.LastWriteTime.ToString('HH:mm:ss'))）"
    L "引擎 ｜ 已加载=$($loaded.Count) ｜ 退回 llama.cpp=$($reject.Count) ｜ KV 类型被拒=$($kvbad.Count) ｜ 收到过请求=$($gen.Count)"
    if ($loaded.Count) { L "引擎 ｜ 挂着（看这一行：$($loaded[0].Line.Trim())）" }
    elseif ($gen.Count -eq 0) { L '引擎 ｜ 看不出来：这份日志里一次请求都没有（挂载行要等第一次生成才打）。先在界面发一句话，再跑 status' }
    elseif ($reject.Count) { L "引擎 ｜ 没挂上：$($reject[0].Line.Trim())" }
    else { L '引擎 ｜ 没挂上，也没打拒绝行 → 检查 config.txt 的 HON6_RT（脚本会解析成绝对路径再传给子进程）' }
}

function Show-Status {
    $p = Read-Pid
    $pt = Read-Port
    if ($null -eq $p) { L "状态 ｜ 没有 pid 记录 → 服务没在跑。先双击 启动.bat" }
    else {
        $proc2 = Get-Process -Id $p -ErrorAction SilentlyContinue
        if (-not $proc2) { L "状态 ｜ pid=$p 不存在（残留记录），服务没在跑 → 先双击 启动.bat" }
        else {
            $wd = Get-Wddm
            L "状态 ｜ pid=$p 在跑 ｜ 本 pid 显存读数=$(R2 $wd.procs[$p]) GiB ｜ 整卡 WDDM=$(R2 $wd.total) GiB"
            if ($null -ne $pt) {
                L "状态 ｜ 当前端口 = $pt ｜ 接口 http://127.0.0.1:$pt/v1/chat/completions ｜ 把它填进 webui\index.html 左上角"
                try { $h = Invoke-WebRequest -UseBasicParsing "http://127.0.0.1:$pt/health" -TimeoutSec 10; L "状态 ｜ /health = $($h.StatusCode) $($h.Content)" } catch { L "状态 ｜ /health 连不上：$($_.Exception.Message)" }
            } else { L '状态 ｜ 没有端口记录（state\q4m.port）—— 这次启动没走到 /health 成功那步' }
        }
    }
    Show-Mount
}

# ---------------- 入口 ----------------
switch ($Cmd.ToLower()) {
    'check' { $pf = Show-Check; exit $(if ($pf.ok) { 0 } else { 2 }) }
    'start' { exit (Start-Server $false) }
    'smoke' { exit (Start-Server $true) }
    'stop' { exit $(if (Stop-ByPid) { 0 } else { 2 }) }
    'status' { $p = Read-Pid; Show-Status; exit $(if (Pid-Alive $p) { 0 } else { 3 }) }
    'mount' { Show-Mount; exit 0 }
    default {
        L '用法：自检.bat ｜ 启动.bat ｜ 停止.bat'
        L '或：q4m.ps1 check|start|smoke|stop|status|mount [-Set KEY=VALUE ...] [-Yes]'
        exit 2
    }
}
