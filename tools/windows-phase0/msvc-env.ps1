# Dot-source to build the workspace for x86_64 and i686 Windows with an existing
# (not installed / no vcvars / no admin) MSVC toolchain + Windows SDK:
#
#   . .\tools\windows-phase0\msvc-env.ps1
#   cargo test --workspace --all-features                 # x86_64 (host)
#   Invoke-Cargo686 test --workspace --all-features        # i686-pc-windows-msvc
#
# Host artifacts (and build scripts) link as x64 through LIB. i686 artifacts get
# the x86 library paths through CARGO_ENCODED_RUSTFLAGS / CARGO_ENCODED_RUSTDOCFLAGS,
# which with an explicit --target apply to target artifacts only. The encoded
# (0x1f-separated) form is needed because the paths contain spaces.
param(
    [string]$MsvcRoot = "",
    [string]$SdkRoot = "F:\Program Files (x86)\Windows Kits\10",
    [string]$SdkVersion = ""
)

if (-not $MsvcRoot) {
    $found = Get-ChildItem "F:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*",
        "C:\Program Files*\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*" -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name | Select-Object -Last 1
    if (-not $found) { throw "No MSVC toolchain found; pass -MsvcRoot." }
    $MsvcRoot = $found.FullName
}
if (-not $SdkVersion) {
    $SdkVersion = (Get-ChildItem "$SdkRoot\Lib" -Directory | Sort-Object Name | Select-Object -Last 1).Name
}

function Get-Sc13LibDirs([string]$arch) {
    @("$MsvcRoot\lib\$arch", "$SdkRoot\Lib\$SdkVersion\um\$arch", "$SdkRoot\Lib\$SdkVersion\ucrt\$arch")
}

foreach ($d in (Get-Sc13LibDirs x64) + (Get-Sc13LibDirs x86)) {
    if (-not (Test-Path $d)) { throw "Missing library directory: $d" }
}

$env:LIB = (Get-Sc13LibDirs x64) -join ';'
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = "$MsvcRoot\bin\Hostx64\x64\link.exe"
$env:CARGO_TARGET_I686_PC_WINDOWS_MSVC_LINKER = "$MsvcRoot\bin\Hostx64\x86\link.exe"
# +crt-static: the in-process runtime DLL must not depend on VCRUNTIME140.dll /
# the UCRT forwarders being installed next to SimCity.exe. Keep in sync with
# .cargo/config.toml (CARGO_ENCODED_RUSTFLAGS overrides config rustflags).
$env:SC13_I686_LINK_ARGS = (@("-Ctarget-feature=+crt-static") + (Get-Sc13LibDirs x86 | ForEach-Object { "-Clink-arg=/LIBPATH:$_" })) -join [char]0x1f

function global:Invoke-Cargo686 {
    $env:CARGO_ENCODED_RUSTFLAGS = $env:SC13_I686_LINK_ARGS
    $env:CARGO_ENCODED_RUSTDOCFLAGS = $env:SC13_I686_LINK_ARGS
    try {
        cargo @args --target i686-pc-windows-msvc
    } finally {
        Remove-Item Env:CARGO_ENCODED_RUSTFLAGS, Env:CARGO_ENCODED_RUSTDOCFLAGS -ErrorAction SilentlyContinue
    }
}

Write-Host "MSVC: $MsvcRoot"
Write-Host "SDK:  $SdkRoot ($SdkVersion)"
Write-Host "x86_64: plain cargo.  i686: Invoke-Cargo686 <cargo args>"
