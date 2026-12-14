param([switch]$NoLaunch)
$ErrorActionPreference = 'Stop'
$DataDir = Join-Path $env:LOCALAPPDATA 'BirdCull'
$LogDir = Join-Path $DataDir 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Start-Transcript -Path (Join-Path $LogDir 'install.log') -Append

function Stop-BirdCullEngines {
    # Every process run from BirdCull's own runtimes (servers of any earlier
    # version and their workers), so their files can be replaced.
    $Prefix = $DataDir + '\'
    $Procs = @(Get-CimInstance Win32_Process | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Prefix, [StringComparison]::OrdinalIgnoreCase)
    })
    foreach ($P in $Procs) {
        Write-Host "Stopping old BirdCull engine (process $($P.ProcessId))"
        Stop-Process -Id $P.ProcessId -Force -ErrorAction SilentlyContinue
    }
    foreach ($P in $Procs) { Wait-Process -Id $P.ProcessId -Timeout 15 -ErrorAction SilentlyContinue }
}

function Get-CurrentRuntime {
    $Marker = Join-Path $DataDir 'runtime-path'
    if (Test-Path -LiteralPath $Marker) {
        return (Get-Content -LiteralPath $Marker -Raw -Encoding UTF8).TrimEnd("`r", "`n")
    }
    return ''
}

function Remove-OldRuntimes([string]$Keep) {
    # Delete every runtime folder except the one $Keep (a python.exe path) lives in.
    # A folder still in use is reported, never fatal.
    $Old = @(Get-ChildItem -LiteralPath (Join-Path $DataDir 'runtimes') -Directory -Filter 'python-*' -ErrorAction SilentlyContinue |
        Where-Object { -not ($Keep -and $Keep.StartsWith($_.FullName + '\', [StringComparison]::OrdinalIgnoreCase)) })
    $Legacy = Join-Path $DataDir 'runtime'
    if ((Test-Path -LiteralPath $Legacy) -and -not ($Keep -and $Keep.StartsWith($Legacy + '\', [StringComparison]::OrdinalIgnoreCase))) {
        $Old += Get-Item -LiteralPath $Legacy
    }
    foreach ($Dir in $Old) {
        Write-Host "Removing old runtime $($Dir.FullName)"
        Remove-Item -LiteralPath $Dir.FullName -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $Dir.FullName) { Write-Warning "Could not fully remove $($Dir.FullName)" }
    }
}

function Get-FolderBytes([string]$Path) {
    $Sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
    if ($Sum) { return [int64]$Sum } else { return [int64]0 }
}

try {
    if (-not [Environment]::Is64BitProcess -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'BirdCull requires 64-bit x86 Windows.'
    }

    $env:BIRDCULL_DATA_DIR = $DataDir
    $Payload = Join-Path $PSScriptRoot 'payload'

    # 1. Stop any running engine so its runtime can be replaced, then free the
    #    space taken by runtimes earlier installs left behind. The runtime in
    #    use until now is kept until the new one is up.
    Stop-BirdCullEngines
    $Previous = Get-CurrentRuntime
    Remove-OldRuntimes -Keep $Previous

    # 2. Check there is room for the new runtime and models.
    $Needed = (Get-FolderBytes (Join-Path $Payload 'python')) + (Get-FolderBytes (Join-Path $Payload 'models')) + 300MB
    $Drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($DataDir))
    if ($Drive.AvailableFreeSpace -lt $Needed) {
        throw ("Not enough disk space on {0}: BirdCull needs {1:N1} GB free, {2:N1} GB available. " +
            "Free some space and run setup again.") -f $Drive.Name, ($Needed / 1GB), ($Drive.AvailableFreeSpace / 1GB)
    }

    Write-Host 'Installing bundled Python and models.'
    & (Join-Path $Payload 'python\python.exe') -I (Join-Path $Payload 'offline_payload.py')
    if ($LASTEXITCODE -ne 0) { throw 'Bundled runtime installation failed.' }
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'OpenBirdCull.ps1') -Destination $DataDir -Force

    # 3. Install the Lightroom plug-in before starting the engine, so a slow
    #    first start never leaves Lightroom without the plug-in.
    $Modules = Join-Path $env:APPDATA 'Adobe\Lightroom\Modules'
    $Plugin = Join-Path $Modules 'BirdCull.lrplugin'
    New-Item -ItemType Directory -Force -Path $Modules | Out-Null
    $Stage = Join-Path $Modules ('.birdcull-' + [guid]::NewGuid())
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'payload\plugin\BirdCull.lrplugin') -Destination $Stage -Recurse
    try {
        if (Get-Item -LiteralPath $Plugin -Force -ErrorAction SilentlyContinue) {
            # Keep only the backup of the plug-in this install replaces.
            $Backups = Join-Path $DataDir 'plugin-backups'
            Get-ChildItem -LiteralPath $Backups -Directory -ErrorAction SilentlyContinue |
                ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }
            $Backup = Join-Path $Backups ([guid]::NewGuid())
            New-Item -ItemType Directory -Force -Path $Backup | Out-Null
            Move-Item -LiteralPath $Plugin -Destination $Backup
        }
        Move-Item -LiteralPath $Stage -Destination $Plugin
    } finally {
        if (Test-Path -LiteralPath $Stage) { Remove-Item -LiteralPath $Stage -Recurse -Force }
    }

    # 4. Start the new engine. The first start after copying a fresh runtime can
    #    take minutes while antivirus scans it, so allow up to 5 minutes.
    Write-Host 'Starting the BirdCull engine (the first start can take a few minutes).'
    & (Join-Path $DataDir 'OpenBirdCull.ps1') -Background -Restart -WaitSeconds 300

    # 5. The new engine is running: remove the runtime the previous version used.
    Remove-OldRuntimes -Keep (Get-CurrentRuntime)

    if (-not $NoLaunch) {
        $Programs = [Environment]::GetFolderPath('Programs')
        $Shell = New-Object -ComObject WScript.Shell
        $Shortcut = $Shell.CreateShortcut((Join-Path $Programs 'BirdCull.lnk'))
        $Shortcut.TargetPath = Join-Path $PSHOME 'powershell.exe'
        $Shortcut.Arguments = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' + (Join-Path $DataDir 'OpenBirdCull.ps1') + '"'
        $Shortcut.Save()
        Start-Process 'http://127.0.0.1:8765/'
    }
    Write-Host 'BirdCull is ready. Restart Lightroom Classic to load the plug-in.'
} catch {
    Write-Host "BirdCull setup failed: $($_.Exception.Message)"
    throw
} finally {
    Stop-Transcript
}
