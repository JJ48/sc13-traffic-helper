<#
.SYNOPSIS
  Between A/B arms: stop SimCity, restore the golden Riverbend save, relaunch SimCity.

.DESCRIPTION
  Use only after ab_day_bench.py has exited 0 (DLL drained/unloaded, vanilla bytes verified,
  Frida detached). Refuses to touch SimCity if any of these is true:
    - -BenchExitCode is not 0
    - a python process is still running ab_day_bench.py / sc13probe.py / run_probe.py
    - SimCity.exe still has sim_runtime.dll or a frida agent module loaded (or modules can't be listed)
  Then: Stop-Process SimCity.exe -> wait for exit -> restore_golden.ps1 (manifest + attrib -R)
  -> launch SimCity.exe directly (-ViaEaApp: origin2:// URI) -> wait for a SimCity.exe that stays up.

.PARAMETER BenchExitCode
  Mandatory. Exit code of the ab_day_bench.py run that just finished; anything but 0 refuses (exit 2).
.PARAMETER NoLaunch
  Stop + restore only; leave SimCity closed (use auto_launch_riverbend.py to relaunch + Resume).

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\windows-phase0\golden_reset.ps1 -BenchExitCode 0 -NoLaunch
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\windows-phase0\golden_reset.ps1 -BenchExitCode 0 [-ViaEaApp] [-LaunchTimeoutSec 45]

.NOTES
  Exit codes: 0 restored (and relaunched unless -NoLaunch)
              2 refused for safety (bench exit != 0, bench/probe python running, sim_runtime/frida loaded,
                modules not enumerable, >1 SimCity.exe) - SimCity untouched
              1 error (SimCity would not exit, restore_golden.ps1 failed / manifest mismatch, ...)
              3 restored, but SimCity not up within -LaunchTimeoutSec (EA permission dialog? click Ok)
#>
param(
    [Parameter(Mandatory = $true)][int]$BenchExitCode,
    [string]$Exe = 'C:\Program Files\EA Games\SimCity\SimCity\SimCity.exe',
    [string]$OfferId = 'OFB-EAST:109547430',
    [switch]$ViaEaApp,
    [int]$LaunchTimeoutSec = 45,
    [switch]$NoLaunch
)
$ErrorActionPreference = 'Stop'
trap { Write-Host "GOLDEN_RESET_ERROR: $_"; exit 1 }
function Refuse([string]$why) { Write-Host "GOLDEN_RESET_REFUSED: $why - SimCity untouched"; exit 2 }
if ($BenchExitCode -ne 0) { Refuse "bench exit code $BenchExitCode != 0" }

$bench = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'ab_day_bench\.py|sc13probe\.py|run_probe\.py' })
if ($bench.Count) { Refuse "probe/bench python still running (pid $($bench.ProcessId -join ','))" }

$modScript = @'
import ctypes, sys
from ctypes import wintypes as W
pid = int(sys.argv[1])
k = ctypes.WinDLL('kernel32', use_last_error=True); ps = ctypes.WinDLL('psapi', use_last_error=True)
k.OpenProcess.restype = W.HANDLE
k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
ps.EnumProcessModulesEx.argtypes = [W.HANDLE, ctypes.c_void_p, W.DWORD, ctypes.POINTER(W.DWORD), W.DWORD]
ps.GetModuleBaseNameW.argtypes = [W.HANDLE, ctypes.c_void_p, W.LPWSTR, W.DWORD]
h = k.OpenProcess(0x0410, False, pid)
if not h: sys.exit(2)
arr = (ctypes.c_void_p * 4096)(); need = W.DWORD()
if not ps.EnumProcessModulesEx(h, arr, ctypes.sizeof(arr), ctypes.byref(need), 3): sys.exit(3)
name = ctypes.create_unicode_buffer(260)
for i in range(min(need.value // ctypes.sizeof(ctypes.c_void_p), 4096)):
    ps.GetModuleBaseNameW(h, arr[i], name, 260); print(name.value)
'@

$sc = @(Get-Process -Name SimCity -ErrorAction SilentlyContinue)
if ($sc.Count -gt 1) { Refuse "more than one SimCity.exe running" }
if ($sc.Count -eq 1) {
    $py = Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'
    $tmp = Join-Path $env:TEMP 'sc13_list_modules.py'
    Set-Content -Path $tmp -Value $modScript -Encoding ascii
    $mods = @(& $py $tmp $sc[0].Id)
    if ($LASTEXITCODE -ne 0 -or $mods.Count -lt 10) { Refuse "could not enumerate SimCity modules (exit $LASTEXITCODE)" }
    $bad = @($mods | Where-Object { $_ -match '^sim_runtime\.dll$|frida' })
    if ($bad.Count) { Refuse "SimCity still has $($bad -join ', ') loaded" }
    Write-Host "SimCity pid $($sc[0].Id): $($mods.Count) modules, no sim_runtime/frida -> stopping"
    Stop-Process -Id $sc[0].Id -Force
    $sc[0].WaitForExit(60000) | Out-Null
    $deadline = (Get-Date).AddSeconds(30)
    while (@(Get-Process -Name SimCity -ErrorAction SilentlyContinue).Count -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    if (@(Get-Process -Name SimCity -ErrorAction SilentlyContinue).Count) { throw "SimCity did not exit" }
    Start-Sleep -Seconds 2   # let file handles close
}

& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'restore_golden.ps1')
if ($LASTEXITCODE -ne 0) { Write-Host "GOLDEN_RESET_ERROR: restore_golden.ps1 exit $LASTEXITCODE"; exit 1 }

if ($NoLaunch) { Write-Host 'GOLDEN_RESET_OK restored; -NoLaunch given'; exit 0 }
if ($ViaEaApp) { Start-Process "origin2://game/launch?offerIds=$OfferId" }
else { Start-Process -FilePath $Exe -WorkingDirectory (Split-Path $Exe) }
# The exe may hand off to the EA app and respawn: wait for one SimCity.exe that stays up 15 s.
$deadline = (Get-Date).AddSeconds($LaunchTimeoutSec); $stable = $null
while ((Get-Date) -lt $deadline) {
    $cur = @(Get-Process -Name SimCity -ErrorAction SilentlyContinue)
    if ($cur.Count -eq 1 -and ((Get-Date) - $cur[0].StartTime).TotalSeconds -ge 15) { $stable = $cur[0]; break }
    Start-Sleep -Seconds 1
}
if (-not $stable) {
    # EA Desktop may show "This game requires permissions" (admin grant, Ok/Close) before SimCity starts:
    # report instead of blocking; the operator clicks Ok (screenshot first) and SimCity then starts.
    Write-Host "SimCity not up after $LaunchTimeoutSec s - check for the EA 'This game requires permissions' dialog (click Ok)"
    exit 3
}
Write-Host "GOLDEN_RESET_OK SimCity relaunched: pid $($stable.Id) (next: auto_launch_riverbend.py --no-start)"
exit 0
