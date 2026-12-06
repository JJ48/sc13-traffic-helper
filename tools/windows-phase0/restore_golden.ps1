<#
.SYNOPSIS
  Restore the golden Riverbend region 2 + Preferences.prop for A -> restore -> B bench runs.

.DESCRIPTION
  - Refuses if SimCity.exe is running (the game rewrites saves on exit).
  - Verifies the golden copy against its MANIFEST.sha256 before touching anything.
  - Backs up the live region 2 + Preferences.prop to out\Games-before-golden-restore-<ts>\ (moved, not deleted).
  - Copies golden 2\ -> live <Games>\<games-id>\2 and golden Preferences.prop -> %APPDATA%\SimCity\Preferences.
  - Clears read-only on the live copy (attrib -R /S) and re-verifies the live files against the manifest.
  - -DryRun only verifies the golden copy and prints what would happen.

.NOTES
  Exit codes: 0 restored + verified (or -DryRun verified the golden copy)  [RESTORE_GOLDEN_OK]
              2 refused: SimCity.exe is running - nothing touched          [RESTORE_GOLDEN_REFUSED]
              1 error: manifest mismatch, missing path, read-only files ... [RESTORE_GOLDEN_ERROR]

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File tools\windows-phase0\restore_golden.ps1
  powershell -ExecutionPolicy Bypass -File tools\windows-phase0\restore_golden.ps1 -DryRun
#>
param(
    [string]$Golden = (Join-Path $PSScriptRoot 'out\golden-riverbend-region2'),
    [string]$Games = (Join-Path $env:USERPROFILE 'OneDrive\Documents\SimCity\Games\<games-id>'),
    [string]$Prefs = (Join-Path $env:APPDATA 'SimCity\Preferences\Preferences.prop'),
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
trap { Write-Host "RESTORE_GOLDEN_ERROR: $_"; exit 1 }

function Read-Manifest([string]$path) {
    $rows = @()
    foreach ($line in Get-Content $path) {
        if ($line -match '^\s*#' -or -not $line.Trim()) { continue }
        if ($line -notmatch '^([0-9A-Fa-f]{64})\s+(\d+)\s+(.+)$') { throw "bad manifest line: $line" }
        $rows += [pscustomobject]@{ Hash = $Matches[1].ToUpper(); Len = [int64]$Matches[2]; Rel = $Matches[3].Trim() }
    }
    if ($rows.Count -eq 0) { throw "empty manifest: $path" }
    $rows
}

function Test-Tree([object[]]$manifest, [string]$regionRoot, [string]$prefsPath, [string]$label) {
    $bad = 0
    foreach ($m in $manifest) {
        if ($m.Rel -eq 'Preferences.prop') { $f = $prefsPath }
        elseif ($m.Rel -like '2\*') { $f = Join-Path $regionRoot $m.Rel.Substring(2) }
        else { throw "unexpected manifest path: $($m.Rel)" }
        if (-not (Test-Path -LiteralPath $f)) { Write-Host "  MISSING $($m.Rel)"; $bad++; continue }
        $len = (Get-Item -LiteralPath $f).Length
        $h = (Get-FileHash -LiteralPath $f -Algorithm SHA256).Hash
        if ($len -ne $m.Len -or $h -ne $m.Hash) { Write-Host "  MISMATCH $($m.Rel) ($len B)"; $bad++ }
    }
    $regionFiles = @(Get-ChildItem -LiteralPath $regionRoot -Recurse -File -Force).Count
    $expected = @($manifest | Where-Object { $_.Rel -like '2\*' }).Count
    if ($regionFiles -ne $expected) { Write-Host "  file count $regionFiles != manifest $expected"; $bad++ }
    Write-Host ("{0}: {1} manifest entries, {2} region files, mismatches {3}" -f $label, $manifest.Count, $regionFiles, $bad)
    $bad
}

if (@(Get-Process -Name SimCity -ErrorAction SilentlyContinue).Count -ne 0) {
    Write-Host 'RESTORE_GOLDEN_REFUSED: SimCity.exe is running - exit SimCity fully (it saves on exit) and re-run.'
    exit 2
}
foreach ($p in @($Golden, (Join-Path $Golden '2'), (Join-Path $Golden 'Preferences.prop'), (Join-Path $Golden 'MANIFEST.sha256'), $Games, $Prefs)) {
    if (-not (Test-Path -LiteralPath $p)) { throw "missing: $p" }
}
$manifest = Read-Manifest (Join-Path $Golden 'MANIFEST.sha256')
if ((Test-Tree $manifest (Join-Path $Golden '2') (Join-Path $Golden 'Preferences.prop') 'golden') -ne 0) {
    throw 'golden copy does not match its MANIFEST.sha256 - refusing'
}

$ts = Get-Date -Format 'yyyyMMdd-HHmmss'
$backup = Join-Path $PSScriptRoot "out\Games-before-golden-restore-$ts"
$liveRegion = Join-Path $Games '2'
if ($DryRun) {
    Write-Host "DRY RUN: would move $liveRegion -> $backup\region2, copy $Prefs -> $backup\Preferences.prop,"
    Write-Host "         then copy golden 2\ -> $liveRegion and golden Preferences.prop -> $Prefs."
    Write-Host 'RESTORE_GOLDEN_OK dry run'
    exit 0
}

New-Item -ItemType Directory -Path $backup | Out-Null
Copy-Item -LiteralPath $Prefs -Destination (Join-Path $backup 'Preferences.prop')
if (Test-Path -LiteralPath $liveRegion) { Move-Item -LiteralPath $liveRegion -Destination (Join-Path $backup 'region2') }
Write-Host "live region 2 + Preferences.prop backed up to $backup"

Copy-Item -LiteralPath (Join-Path $Golden '2') -Destination $liveRegion -Recurse
Copy-Item -LiteralPath (Join-Path $Golden 'Preferences.prop') -Destination $Prefs -Force
& attrib.exe -R "$liveRegion\*" /S /D | Out-Null
(Get-Item -LiteralPath $Prefs).IsReadOnly = $false
$ro = @(Get-ChildItem -LiteralPath $liveRegion -Recurse -File -Force | Where-Object IsReadOnly).Count
if ($ro -ne 0) { throw "$ro live files are still read-only" }

if ((Test-Tree $manifest $liveRegion $Prefs 'live') -ne 0) { throw 'live copy does not match MANIFEST.sha256 after restore' }
$box = (Select-String -LiteralPath $Prefs -Pattern 'scOfflineLastPlayedBoxId' | Select-Object -First 1).Line
Write-Host "restored OK; $($box.Trim()); backup: $backup"
Write-Host 'Let OneDrive finish syncing (or pause it) before launching SimCity.'
Write-Host 'RESTORE_GOLDEN_OK'
exit 0
