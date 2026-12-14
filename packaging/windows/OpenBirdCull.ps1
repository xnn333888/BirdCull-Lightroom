param([switch]$Background, [switch]$Restart, [int]$WaitSeconds = 120)
$ErrorActionPreference = 'Stop'
$DataDir = Join-Path $env:LOCALAPPDATA 'BirdCull'
$Marker = Join-Path $DataDir 'runtime-path'
$Python = if (Test-Path -LiteralPath $Marker) {
    (Get-Content -LiteralPath $Marker -Raw -Encoding UTF8).TrimEnd("`r", "`n")
} else {
    Join-Path $DataDir 'runtime\Scripts\python.exe'
}
$Logs = Join-Path $DataDir 'logs'
$PidPath = Join-Path $DataDir 'server.pid'
$Url = 'http://127.0.0.1:8765/'
$env:BIRDCULL_DATA_DIR = $DataDir
$env:PYTHONUTF8 = '1'

function Test-BirdCull {
    try {
        $Health = Invoke-RestMethod -Uri ($Url + 'health') -TimeoutSec 2
        return $Health.service -eq 'BirdCull' -and $Health.version -eq $Version -and $Health.yolo_ready
    } catch { return $false }
}

$Mutex = [Threading.Mutex]::new($false, 'Local\BirdCullLauncher')
$Locked = $false
try {
    try { $Locked = $Mutex.WaitOne([TimeSpan]::FromSeconds(90)) }
    catch [Threading.AbandonedMutexException] { $Locked = $true }
    if (-not $Locked) { throw 'Another BirdCull startup is in progress.' }
    if (-not (Test-Path -LiteralPath $Python)) { throw 'Run the BirdCull installer first.' }
    $Version = & $Python -c 'from birdcull import __version__; print(__version__)'
    if ($LASTEXITCODE -ne 0) { throw 'BirdCull Python is unavailable.' }

    if ($Restart -and (Test-Path -LiteralPath $PidPath)) {
        $ServerPid = 0
        if ([int]::TryParse((Get-Content -LiteralPath $PidPath -Raw).Trim(), [ref]$ServerPid) -and $ServerPid -gt 0) {
            $Previous = Get-CimInstance Win32_Process -Filter "ProcessId=$ServerPid"
            $PreviousPath = $Previous.ExecutablePath
            $LegacyPython = Join-Path $DataDir 'runtime\Scripts\python.exe'
            $ManagedRuntimes = (Join-Path $DataDir 'runtimes') + '\'
            $IsBirdCullPython = $PreviousPath -and ($PreviousPath -eq $LegacyPython -or
                $PreviousPath.StartsWith($ManagedRuntimes, [StringComparison]::OrdinalIgnoreCase))
            if ($IsBirdCullPython -and $Previous.CommandLine -match '-m birdcull\.cli serve') {
                $Child = Get-CimInstance Win32_Process -Filter "ParentProcessId=$ServerPid" |
                    Where-Object { $_.CommandLine -match '-m birdcull\.cli serve' }
                if ($Child) { $Child | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue } }
                Stop-Process -Id $ServerPid -ErrorAction SilentlyContinue
                Wait-Process -Id $ServerPid -Timeout 10 -ErrorAction SilentlyContinue
            }
        }
    }

    if (-not (Test-BirdCull)) {
        $Server = Start-Process -FilePath $Python -ArgumentList @('-m', 'birdcull.cli', 'serve') -WorkingDirectory $DataDir -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $Logs 'server.out.log') -RedirectStandardError (Join-Path $Logs 'server.err.log')
        Set-Content -LiteralPath $PidPath -Value $Server.Id
        # The first start after an install can take minutes while antivirus scans
        # the freshly copied runtime, so wait by time rather than a fixed count.
        $Deadline = (Get-Date).AddSeconds($WaitSeconds)
        while ((Get-Date) -lt $Deadline -and -not (Test-BirdCull)) {
            if ($Server.HasExited) { break }
            Start-Sleep -Seconds 2
        }
    }
    if (-not (Test-BirdCull)) {
        $ErrLog = Join-Path $Logs 'server.err.log'
        $Tail = if (Test-Path -LiteralPath $ErrLog) { (Get-Content -LiteralPath $ErrLog -Tail 25 -Encoding UTF8) -join "`n" } else { '' }
        $State = if ($Server -and $Server.HasExited) { "exited with code $($Server.ExitCode)" } else { "not answering after $WaitSeconds s" }
        throw "BirdCull engine did not start ($State). Check port 8765 and $ErrLog.`n--- server.err.log (last lines) ---`n$Tail"
    }
    if (-not $Background) { Start-Process $Url }
} catch {
    if (-not $Background) {
        Add-Type -AssemblyName System.Windows.Forms
        [void][Windows.Forms.MessageBox]::Show($_.Exception.Message, 'BirdCull')
    }
    throw
} finally {
    if ($Locked) { $Mutex.ReleaseMutex() }
    $Mutex.Dispose()
}
