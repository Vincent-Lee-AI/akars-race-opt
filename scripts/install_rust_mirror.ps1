param(
    [ValidateSet('aliyun', 'tsinghua')]
    [string]$Mirror = 'aliyun',
    [string]$Target = 'riscv64gc-unknown-linux-musl'
)

$ErrorActionPreference = 'Stop'

$mirrors = @{
    aliyun = @{
        Dist = 'https://mirrors.aliyun.com/rustup'
        Update = 'https://mirrors.aliyun.com/rustup/rustup'
    }
    tsinghua = @{
        Dist = 'https://mirrors.tuna.tsinghua.edu.cn/rustup'
        Update = 'https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup'
    }
}

$env:RUSTUP_DIST_SERVER = $mirrors[$Mirror].Dist
$env:RUSTUP_UPDATE_ROOT = $mirrors[$Mirror].Update
[Environment]::SetEnvironmentVariable('RUSTUP_DIST_SERVER', $env:RUSTUP_DIST_SERVER, 'User')
[Environment]::SetEnvironmentVariable('RUSTUP_UPDATE_ROOT', $env:RUSTUP_UPDATE_ROOT, 'User')

$cargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
$env:Path = "$cargoBin;$env:Path"

Write-Host "Rust mirror: $Mirror ($($env:RUSTUP_DIST_SERVER))"

$rustup = Get-Command rustup -ErrorAction SilentlyContinue
if (-not $rustup) {
    $installer = Join-Path $env:TEMP 'rustup-init.exe'
    Invoke-WebRequest -Uri 'https://mirrors.aliyun.com/rustup/rustup-init.exe' -OutFile $installer
    & $installer -y --default-toolchain none
}

& (Join-Path $cargoBin 'rustup.exe') toolchain install stable --profile minimal
& (Join-Path $cargoBin 'rustup.exe') default stable
& (Join-Path $cargoBin 'rustup.exe') target add $Target

Write-Host "rustc: $(& (Join-Path $cargoBin 'rustc.exe') --version)"
Write-Host "cargo: $(& (Join-Path $cargoBin 'cargo.exe') --version)"
Write-Host "target: $Target"
Write-Host 'Rust installation completed. Open a new PowerShell window to inherit persistent settings.'
