param([switch]$NoLaunch)
$ErrorActionPreference = 'Stop'
$DataDir = Join-Path $env:LOCALAPPDATA 'BirdCull'
$LogDir = Join-Path $DataDir 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Start-Transcript -Path (Join-Path $LogDir 'install.log') -Append
try {
    if (-not [Environment]::Is64BitProcess -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'BirdCull requires 64-bit x86 Windows.'
    }

    $env:BIRDCULL_DATA_DIR = $DataDir
    $Payload = Join-Path $PSScriptRoot 'payload'
    Write-Host 'Installing bundled Python and models.'
    & (Join-Path $Payload 'python\python.exe') -I (Join-Path $Payload 'offline_payload.py')
    if ($LASTEXITCODE -ne 0) { throw 'Bundled runtime installation failed.' }

    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'OpenBirdCull.ps1') -Destination $DataDir -Force
    & (Join-Path $DataDir 'OpenBirdCull.ps1') -Background -Restart

    # The new engine is running; remove runtimes left by earlier versions.
    # Failure here (a file still in use) must not fail the upgrade.
    $Current = (Get-Content -LiteralPath (Join-Path $DataDir 'runtime-path') -Raw -Encoding UTF8).TrimEnd("`r", "`n")
    $Runtimes = Join-Path $DataDir 'runtimes'
    $OldRuntimes = @(Get-ChildItem -LiteralPath $Runtimes -Directory -Filter 'python-*' -ErrorAction SilentlyContinue |
        Where-Object { -not $Current.StartsWith($_.FullName + '\', [StringComparison]::OrdinalIgnoreCase) })
    $Legacy = Join-Path $DataDir 'runtime'
    if ((Test-Path -LiteralPath $Legacy) -and -not $Current.StartsWith($Legacy + '\', [StringComparison]::OrdinalIgnoreCase)) {
        $OldRuntimes += Get-Item -LiteralPath $Legacy
    }
    foreach ($Old in $OldRuntimes) {
        Write-Host "Removing old runtime $($Old.FullName)"
        Remove-Item -LiteralPath $Old.FullName -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $Old.FullName) { Write-Warning "Could not fully remove $($Old.FullName)" }
    }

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
} finally {
    Stop-Transcript
}
