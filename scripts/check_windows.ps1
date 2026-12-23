param(
    [switch]$Strict
)

$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$target = 'riscv64gc-unknown-linux-musl'
$ok = $true

function Check-Command([string]$Name, [string]$Hint) {
    if (Get-Command $Name -ErrorAction SilentlyContinue) {
        Write-Host "[OK] $Name"
    } else {
        Write-Host "[MISSING] $Name - $Hint" -ForegroundColor Yellow
        $script:ok = $false
    }
}

Write-Host "AKRS Windows environment check: $root"
Check-Command git 'Install Git for Windows.'
Check-Command rustc 'Install rustup, then reopen PowerShell.'
Check-Command cargo 'Install rustup, then reopen PowerShell.'
Check-Command rustup 'Install rustup from https://rustup.rs.'
Check-Command wsl 'Install WSL2 with an Ubuntu distribution for EXT4 access.'

$sdk = Join-Path $root 'toolchains/tpu-sdk-sg200x'
if ((Test-Path (Join-Path $sdk 'include/cviruntime.h')) -and
    (Test-Path (Join-Path $sdk 'lib/libcviruntime.so')) -and
    (Test-Path (Join-Path $sdk 'lib/libcvikernel.so'))) {
    Write-Host '[OK] TPU SDK submodule'
} else {
    Write-Host '[MISSING] TPU SDK submodule contents - run: git submodule update --init --recursive' -ForegroundColor Yellow
    $ok = $false
}

if (Get-Command rustup -ErrorAction SilentlyContinue) {
    $installed = rustup target list --installed 2>$null
    if ($installed -contains $target) { Write-Host "[OK] Rust target $target" }
    else { Write-Host "[MISSING] Rust target $target - run: rustup target add $target" -ForegroundColor Yellow; $ok = $false }
}

if (Test-Path (Join-Path $root 'toolchains/xuantie-v3.4.0/bin/riscv64-unknown-linux-musl-gcc')) {
    Write-Host '[OK] Xuantie musl toolchain'
} else {
    Write-Host '[INFO] Xuantie toolchain not installed; required for board release builds. Run scripts/setup.sh in WSL.' -ForegroundColor Cyan
}

if ($ok) { Write-Host 'Base checks passed.' } else { Write-Host 'Base checks have missing items.' -ForegroundColor Yellow }
if ($Strict -and -not $ok) { exit 1 }
