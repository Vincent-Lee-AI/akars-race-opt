<#
.SYNOPSIS
    Zero-dependency Windows serial boot logger & stage profiler (.NET SerialPort).

.EXAMPLE
    # 1) List available COM ports
    powershell -ExecutionPolicy Bypass -File scripts/boot_profile.ps1 -ListPorts

    # 2) Record a full boot (press Enter -> power on robot -> Ctrl+C after first_ball_seen)
    powershell -ExecutionPolicy Bypass -File scripts/boot_profile.ps1 -Port COM3 -Baud 115200

    # 3) Parse an existing boot log
    powershell -ExecutionPolicy Bypass -File scripts/boot_profile.ps1 -ParseFile boot_profile.log
#>
param(
    [string]$Port = "",
    [int]$Baud = 115200,
    [string]$Out = "",
    [switch]$ListPorts,
    [string]$ParseFile = ""
)

$ErrorActionPreference = 'Stop'

function Show-BootSummary {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        Write-Host "[error] log file not found: $Path" -ForegroundColor Red
        return
    }

    $lines = Get-Content -Path $Path -Encoding UTF8
    $hostT0 = $null
    $events = New-Object System.Collections.Generic.List[object]
    $hostStageTimes = @{}
    $akarsStageTimes = @{}
    $parallelWall = $null
    $serialSum = $null

    foreach ($line in $lines) {
        if ($line -match '^\[\s*(\d+(?:\.\d+)?)ms\]\s*(.*)$') {
            $hostMs = [double]$Matches[1]
            $body = $Matches[2]
            if ($null -eq $hostT0) { $hostT0 = $hostMs }
            $relHost = $hostMs - $hostT0

            if ($body -match 'U-Boot|OpenSBI|fsbl|cv1812|SG2002') {
                if (-not $hostStageTimes.ContainsKey('uboot_or_sbi')) {
                    $hostStageTimes['uboot_or_sbi'] = $relHost
                    $events.Add([pscustomobject]@{ Kind = 'host'; TimeMs = $relHost; Stage = 'BootROM/FSBL/U-Boot'; Detail = $body.Trim() })
                }
            }
            if ($body -match 'Welcome to.*Starry|Primary CPU 0 started|arch\s*=\s*riscv64') {
                if (-not $hostStageTimes.ContainsKey('starry_kernel')) {
                    $hostStageTimes['starry_kernel'] = $relHost
                    $events.Add([pscustomobject]@{ Kind = 'host'; TimeMs = $relHost; Stage = 'StarryOS Kernel Start'; Detail = $body.Trim() })
                }
            }
            if ($body -match 'STARRY_GROUPED_AUTORUN_INIT|chenlongos-init|run\.sh') {
                if (-not $hostStageTimes.ContainsKey('init_sh')) {
                    $hostStageTimes['init_sh'] = $relHost
                    $events.Add([pscustomobject]@{ Kind = 'host'; TimeMs = $relHost; Stage = 'init.sh -> autorun'; Detail = $body.Trim() })
                }
            }
            if ($body -match '\[boot \+\s*(\d+)ms\]\s*([^:]+):\s*(.*)$') {
                $akarsMs = [double]$Matches[1]
                $stage = $Matches[2].Trim()
                $detail = $Matches[3].Trim()
                $key = "akars_$stage"
                if (-not $akarsStageTimes.ContainsKey($key)) {
                    $akarsStageTimes[$key] = $akarsMs
                    if ($key -eq 'akars_config') {
                        $hostStageTimes['akars_config'] = $relHost
                    }
                    if ($stage -eq 'init_done' -and $detail -match 'parallel wall=([\d.]+)ms.*serial_sum=([\d.]+)ms') {
                        $parallelWall = [double]$Matches[1]
                        $serialSum = [double]$Matches[2]
                    }
                    $events.Add([pscustomobject]@{ Kind = 'akars'; TimeMs = $akarsMs; Stage = "akars:$stage"; Detail = "$detail (host +$([math]::Round($relHost,1))ms)" })
                }
            }
            if ($body -match '\[motor\]\s*CMD_INIT:\s*NO REPLY') {
                $events.Add([pscustomobject]@{ Kind = 'warn'; TimeMs = $relHost; Stage = 'WARN:motor_timeout'; Detail = $body.Trim() })
            }
        }
    }

    Write-Host ""
    Write-Host "================ Boot Stage Timing Summary ================" -ForegroundColor Cyan
    Write-Host "Log file: $Path"
    if ($events.Count -eq 0) {
        Write-Host "No boot markers found. Check baud rate (115200) and raw log content." -ForegroundColor Yellow
        return
    }

    $prevClock = @{ host = 0.0; akars = 0.0; warn = 0.0 }
    foreach ($ev in $events) {
        $delta = [math]::Max(0.0, $ev.TimeMs - $prevClock[$ev.Kind])
        $color = if ($ev.Kind -eq 'warn') { 'Red' } elseif ($delta -ge 1000) { 'Yellow' } else { 'Green' }
        Write-Host ("  [{0}] +{1,8:N1} ms  (d {2,7:N1} ms)  {3,-24}  {4}" -f $ev.Kind, $ev.TimeMs, $delta, $ev.Stage, $ev.Detail) -ForegroundColor $color
        if ($ev.Kind -ne 'warn') {
            $prevClock[$ev.Kind] = $ev.TimeMs
        }
    }

    Write-Host "-----------------------------------------------------------" -ForegroundColor Cyan
    if ($hostStageTimes.ContainsKey('uboot_or_sbi') -and $hostStageTimes.ContainsKey('starry_kernel')) {
        $d = $hostStageTimes['starry_kernel'] - $hostStageTimes['uboot_or_sbi']
        Write-Host ("  [host] FSBL/OpenSBI/U-Boot stage  : ~{0:N1} ms" -f $d) -ForegroundColor White
    }
    if ($hostStageTimes.ContainsKey('starry_kernel') -and $hostStageTimes.ContainsKey('init_sh')) {
        $d = $hostStageTimes['init_sh'] - $hostStageTimes['starry_kernel']
        Write-Host ("  [host] Kernel init + EXT4 mount   : ~{0:N1} ms" -f $d) -ForegroundColor White
    }
    if ($hostStageTimes.ContainsKey('init_sh') -and $hostStageTimes.ContainsKey('akars_config')) {
        $d = $hostStageTimes['akars_config'] - $hostStageTimes['init_sh']
        Write-Host ("  [host] Autorun script -> akars    : ~{0:N1} ms" -f $d) -ForegroundColor White
    }
    if ($null -ne $parallelWall -and $null -ne $serialSum) {
        $saved = [math]::Max(0.0, $serialSum - $parallelWall)
        Write-Host ("  [akrs] Parallel init gain: wall {0:N1} ms vs serial {1:N1} ms -> saved {2:N1} ms" -f $parallelWall, $serialSum, $saved) -ForegroundColor White
    }
    if ($akarsStageTimes.ContainsKey('akars_init_done')) {
        Write-Host ("  [akrs] Parallel init done (proc)  : {0:N1} ms" -f $akarsStageTimes['akars_init_done']) -ForegroundColor White
    }
    if ($akarsStageTimes.ContainsKey('akars_first_infer')) {
        Write-Host ("  [akrs] First infer done   (proc)  : {0:N1} ms" -f $akarsStageTimes['akars_first_infer']) -ForegroundColor White
    }
    if ($akarsStageTimes.ContainsKey('akars_first_ball_seen')) {
        Write-Host ("  [akrs] First ball seen    (proc)  : {0:N1} ms" -f $akarsStageTimes['akars_first_ball_seen']) -ForegroundColor White
    }
    Write-Host "===========================================================" -ForegroundColor Cyan
}

if ($ParseFile -ne "") {
    Show-BootSummary -Path $ParseFile
    exit 0
}

$available = [System.IO.Ports.SerialPort]::GetPortNames() | Sort-Object
if ($ListPorts -or $Port -eq "") {
    Write-Host "Available COM ports:" -ForegroundColor Cyan
    if ($available.Count -eq 0) {
        Write-Host "  (none detected - check USB-TTL connection and driver)" -ForegroundColor Yellow
    } else {
        foreach ($p in $available) { Write-Host "  $p" }
    }
    if ($Port -eq "") {
        Write-Host "`nUsage: powershell -ExecutionPolicy Bypass -File scripts/boot_profile.ps1 -Port COM3" -ForegroundColor Gray
        exit 0
    }
}

if ($Out -eq "") {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $Out = "boot_profile_$stamp.log"
}

$sp = New-Object System.IO.Ports.SerialPort $Port, $Baud, ([System.IO.Ports.Parity]::None), 8, ([System.IO.Ports.StopBits]::One)
$sp.ReadTimeout = 50
$sp.Encoding = [System.Text.Encoding]::UTF8

try {
    $sp.Open()
} catch {
    Write-Host "[error] Failed to open $Port : $_" -ForegroundColor Red
    exit 1
}

Write-Host "Opened $Port ($Baud 8N1)." -ForegroundColor Green
Write-Host "Power off the robot, press [Enter] to start recording, then power on. Press Ctrl+C after first_ball_seen." -ForegroundColor Cyan
[void](Read-Host)

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$writer = New-Object System.IO.StreamWriter($Out, $false, $utf8NoBom)
$writer.AutoFlush = $true
$buf = New-Object System.Text.StringBuilder

Write-Host "Recording -> $Out (Ctrl+C to stop and print summary)..." -ForegroundColor Green

try {
    while ($true) {
        try {
            $chunk = $sp.ReadExisting()
        } catch [System.TimeoutException] {
            $chunk = ""
        }
        if ($chunk.Length -gt 0) {
            [void]$buf.Append($chunk)
            $text = $buf.ToString()
            $parts = $text -split "`r?`n", -1
            [void]$buf.Clear()
            [void]$buf.Append($parts[$parts.Length - 1])

            for ($i = 0; $i -lt $parts.Length - 1; $i++) {
                $ms = $sw.Elapsed.TotalMilliseconds
                $line = $parts[$i]
                $recorded = ("[{0,9:N1}ms] {1}" -f $ms, $line)
                Write-Host $recorded
                $writer.WriteLine($recorded)

                if ($line -match 'first_ball_seen') {
                    Write-Host "`n[OK] Captured first_ball_seen! Press Ctrl+C to finish and print summary." -ForegroundColor Green
                }
            }
        } else {
            Start-Sleep -Milliseconds 10
        }
    }
} finally {
    if ($buf.Length -gt 0) {
        $ms = $sw.Elapsed.TotalMilliseconds
        $recorded = ("[{0,9:N1}ms] {1}" -f $ms, $buf.ToString())
        Write-Host $recorded
        $writer.WriteLine($recorded)
    }
    $writer.Close()
    if ($sp.IsOpen) { $sp.Close() }
    Write-Host "`nSerial closed. Saved log to: $Out" -ForegroundColor Cyan
    Show-BootSummary -Path $Out
}
