# 20261213-04: quantize runner + progress line every 10 min (ASCII only for Windows PowerShell 5.1)
# usage: powershell -NoProfile -ExecutionPolicy Bypass -File .\run_hq.ps1
$ErrorActionPreference = 'Stop'
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$log  = Join-Path $HERE 'logs\quantize.log'
$prog = Join-Path $HERE 'logs\progress.txt'
$out  = Join-Path $HERE 'out\Qwen4-35B-A3B-hq-v34.gguf'
New-Item -ItemType Directory -Force -Path (Join-Path $HERE 'logs'), (Join-Path $HERE 'out'), (Join-Path $HERE 'state') | Out-Null

$t0 = Get-Date
"$($t0.ToString('s')) | START run_hq.cmd" | Add-Content -Path $prog -Encoding ASCII
$p = Start-Process -FilePath (Join-Path $HERE 'run_hq.cmd') -WorkingDirectory $HERE `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $HERE 'logs\quantize-err.log') `
        -WindowStyle Hidden -PassThru
Set-Content -Path (Join-Path $HERE 'state\quantize.pid') -Value $p.Id -NoNewline -Encoding ASCII
"pid=$($p.Id) | recorded in state\quantize.pid (cleanup by this pid only)" | Add-Content -Path $prog -Encoding ASCII

while (-not $p.HasExited) {
    Start-Sleep -Seconds 60
    if (-not $p.HasExited) {
        $el = [int]((Get-Date) - $t0).TotalSeconds
        if ($el % 600 -lt 61) {
            $sz = 0
            if (Test-Path $out) { $sz = [math]::Round((Get-Item $out).Length / 1GB, 2) }
            $done = 0
            if (Test-Path $log) { $done = (Select-String -Path $log -Pattern '^\[\s*\d+/\s*\d+\]' | Measure-Object).Count }
            "$(Get-Date -Format 's') | progress elapsed=${el}s tensors=$done out=${sz} GiB" | Add-Content -Path $prog -Encoding ASCII
        }
    }
}
$p.WaitForExit()
$fin = 'MISSING'
if (Test-Path $out) { $fin = [math]::Round((Get-Item $out).Length / 1GB, 3) }
"$(Get-Date -Format 's') | EXIT=$($p.ExitCode) out=${fin} GiB" | Add-Content -Path $prog -Encoding ASCII
exit $p.ExitCode
