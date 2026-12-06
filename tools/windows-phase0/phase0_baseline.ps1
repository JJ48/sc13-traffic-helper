<#
.SYNOPSIS
    Phase 0 baseline inspection, save backup, and optional WPR CPU profile for retail Windows SimCity (2013).
.DESCRIPTION
    Read-only inspection of SimCity.exe (SHA-256, PE Machine, LAA, ASLR, ImageBase),
    optional SHA-256-verified backup of Documents\SimCity\Games, and optional 30s WPR CPU trace.
#>
[CmdletBinding()]
param(
    [string]$SimCityExe = "",
    [string]$GamesDir = (Join-Path ([Environment]::GetFolderPath("MyDocuments")) "SimCity\Games"),
    [string]$OutputDir = "",
    [switch]$BackupSaves,
    [int]$ProfileSeconds = 0
)

$ErrorActionPreference = "Stop"
if (-not $OutputDir) {
    $OutputDir = Join-Path $PSScriptRoot "out"
}
$OpenScpExpectedSha256 = "2b0aff527baa3aa536aca6c68332c208d1dbd904695f0f985d17d56b128d48ab"
$KnownRetailProfiles = @{
    "2b0aff527baa3aa536aca6c68332c208d1dbd904695f0f985d17d56b128d48ab" = "openscp-retail-2b0aff52"
    "4e5f136a7bf58a52c4b97ed9c9a615a118d4a696e13aa8caa6a0a51fd4516d35" = "ea-app-10.3.6.0-cl997255"
}

function Find-SimCityExe {
    param([string]$Explicit)
    if ($Explicit -and (Test-Path -LiteralPath $Explicit -PathType Leaf)) {
        return (Resolve-Path -LiteralPath $Explicit).Path
    }
    $candidates = @(
        "C:\Program Files\EA Games\SimCity\SimCity\SimCity.exe",
        "C:\Program Files (x86)\Origin Games\SimCity\SimCity\SimCity.exe",
        "C:\Games\SimCity\SimCity\SimCity.exe",
        "D:\Games\SimCity\SimCity\SimCity.exe",
        "D:\EA Games\SimCity\SimCity\SimCity.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c -PathType Leaf) {
            return (Resolve-Path -LiteralPath $c).Path
        }
    }
    throw "SimCity.exe not found. Pass -SimCityExe '<path\to\SimCity.exe>'."
}

function Read-PeInfo {
    param([string]$Path)
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -lt 0x100 -or $bytes[0] -ne 0x4D -or $bytes[1] -ne 0x5A) {
        throw "Not a valid MZ/PE executable: $Path"
    }
    $peOffset = [BitConverter]::ToInt32($bytes, 0x3C)
    if ($bytes[$peOffset] -ne 0x50 -or $bytes[$peOffset + 1] -ne 0x45) {
        throw "Missing PE signature at offset $peOffset"
    }
    $machine = [BitConverter]::ToUInt16($bytes, $peOffset + 4)
    $timestamp = [BitConverter]::ToUInt32($bytes, $peOffset + 8)
    $characteristics = [BitConverter]::ToUInt16($bytes, $peOffset + 22)
    $optOffset = $peOffset + 24
    $optMagic = [BitConverter]::ToUInt16($bytes, $optOffset)
    $isPe32 = ($optMagic -eq 0x10B)
    $imageBase = if ($isPe32) {
        "0x{0:X8}" -f [BitConverter]::ToUInt32($bytes, $optOffset + 28)
    } else {
        "0x{0:X16}" -f [BitConverter]::ToUInt64($bytes, $optOffset + 24)
    }
    $dllCharacteristics = [BitConverter]::ToUInt16($bytes, $optOffset + 70)

    [ordered]@{
        machineHex           = ("0x{0:X4}" -f $machine)
        is32BitX86           = ($machine -eq 0x014C -and $isPe32)
        largeAddressAware    = [bool]($characteristics -band 0x0020)
        aslrDynamicBase      = [bool]($dllCharacteristics -band 0x0040)
        nxCompat             = [bool]($dllCharacteristics -band 0x0100)
        imageBase            = $imageBase
        peTimestampUtc       = ([DateTimeOffset]::FromUnixTimeSeconds($timestamp).UtcDateTime.ToString("o"))
        fileSizeBytes        = $bytes.Length
    }
}

New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$exePath = Find-SimCityExe -Explicit $SimCityExe
$sha256 = (Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash.ToLowerInvariant()
$pe = Read-PeInfo -Path $exePath
$fileVersion = (Get-Item -LiteralPath $exePath).VersionInfo.FileVersion

$matchedProfile = if ($KnownRetailProfiles.ContainsKey($sha256)) { $KnownRetailProfiles[$sha256] } else { $null }

Write-Host "=== SimCity.exe Phase 0 Baseline ===" -ForegroundColor Cyan
Write-Host "Path:               $exePath"
Write-Host "SHA-256:            $sha256"
Write-Host "Verified Profile:   $(if ($matchedProfile) { $matchedProfile } else { 'UNKNOWN (unmapped RVAs)' })"
Write-Host "Matches OpenSCP RE: $($sha256 -eq $OpenScpExpectedSha256)"
Write-Host "32-bit x86 (PE32):  $($pe.is32BitX86) (ImageBase $($pe.imageBase))"
Write-Host "Large Address Aware:$($pe.largeAddressAware) ($(if ($pe.largeAddressAware) { '4 GB VAS on Win64' } else { '2 GB VAS!' }))"
Write-Host "ASLR (DYNAMICBASE): $($pe.aslrDynamicBase)"
Write-Host "FileVersion:        $fileVersion"

$backupManifest = $null
if ($BackupSaves) {
    if (-not (Test-Path -LiteralPath $GamesDir -PathType Container)) {
        Write-Warning "Games directory not found at $GamesDir — skipping backup."
    } else {
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $backupDest = Join-Path $OutputDir "Games-backup-$stamp"
        Copy-Item -LiteralPath $GamesDir -Destination $backupDest -Recurse -Force
        $files = Get-ChildItem -LiteralPath $backupDest -Recurse -File | ForEach-Object {
            [ordered]@{
                relative = $_.FullName.Substring($backupDest.Length + 1)
                bytes    = $_.Length
                sha256   = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            }
        }
        $backupManifest = [ordered]@{
            source    = $GamesDir
            backupDir = $backupDest
            fileCount = @($files).Count
            files     = @($files)
        }
        Write-Host "Backed up $(@($files).Count) save files -> $backupDest" -ForegroundColor Green
    }
}

$etlPath = $null
if ($ProfileSeconds -gt 0) {
    $proc = Get-Process -Name "SimCity" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $proc) {
        throw "SimCity.exe is not running. Load your dense 2k city, unpause it, and re-run with -ProfileSeconds $ProfileSeconds."
    }
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $etlPath = Join-Path $OutputDir "phase0-cpu-${ProfileSeconds}s-$stamp.etl"
    Write-Host "Starting ${ProfileSeconds}s WPR CPU profile on SimCity.exe (PID $($proc.Id))..." -ForegroundColor Yellow
    wpr -start CPU -filemode
    Start-Sleep -Seconds $ProfileSeconds
    wpr -stop $etlPath
    Write-Host "WPR trace saved -> $etlPath" -ForegroundColor Green
}

$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$report = [ordered]@{
    capturedAtUtc       = (Get-Date).ToUniversalTime().ToString("o")
    cpuName             = $cpu.Name
    logicalProcessors   = $cpu.NumberOfLogicalProcessors
    exePath             = $exePath
    exeSha256           = $sha256
    verifiedProfile     = $matchedProfile
    matchesOpenScpBase  = ($sha256 -eq $OpenScpExpectedSha256)
    expectedOpenScpHash = $OpenScpExpectedSha256
    fileVersion         = $fileVersion
    pe                  = $pe
    backup              = $backupManifest
    wprTrace            = $etlPath
}

$reportPath = Join-Path $OutputDir "phase0-baseline.json"
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $reportPath -Encoding UTF8
Write-Host "Wrote baseline report -> $reportPath" -ForegroundColor Cyan
