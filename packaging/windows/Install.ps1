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
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $DataDir 'tools\python'
    $env:UV_CACHE_DIR = Join-Path $DataDir 'cache\uv'
    $env:UV_PYTHON_PREFERENCE = 'only-managed'
    $env:UV_LINK_MODE = 'copy'
    $env:UV_INSTALL_DIR = Join-Path $DataDir 'tools\bin'
    $env:UV_NO_MODIFY_PATH = '1'
    $Uv = Join-Path $env:UV_INSTALL_DIR 'uv.exe'
    if (-not (Test-Path $Uv)) {
        $Bootstrap = Join-Path ([IO.Path]::GetTempPath()) ('birdcull-uv-' + [guid]::NewGuid() + '.ps1')
        try {
            Invoke-WebRequest -UseBasicParsing -Uri 'https://astral.sh/uv/0.9.26/install.ps1' -OutFile $Bootstrap
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $Bootstrap
            if ($LASTEXITCODE -ne 0) { throw 'uv installation failed.' }
        } finally {
            Remove-Item -LiteralPath $Bootstrap -ErrorAction SilentlyContinue
        }
    }
    if (-not (Test-Path $Uv)) { throw 'uv.exe is missing.' }

    $Runtime = Join-Path $DataDir 'runtime'
    $Python = Join-Path $Runtime 'Scripts\python.exe'
    if (-not (Test-Path $Python)) {
        & $Uv venv --python 3.12 $Runtime
        if ($LASTEXITCODE -ne 0) { throw 'Python environment setup failed.' }
    }
    $Wheel = Get-ChildItem -Path (Join-Path $PSScriptRoot 'payload') -Filter 'birdcull-*.whl' -File
    if (@($Wheel).Count -ne 1) { throw 'BirdCull installer payload is incomplete.' }
    & $Uv --preview pip install --torch-backend cpu --only-binary ':all:' --python $Python $Wheel.FullName
    if ($LASTEXITCODE -ne 0) { throw 'BirdCull dependency installation failed.' }

    & $Python -m birdcull.cli download-models --vlm none --require-standard
    if ($LASTEXITCODE -ne 0) { throw 'Required model download failed.' }

    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'OpenBirdCull.ps1') -Destination $DataDir -Force
    & (Join-Path $DataDir 'OpenBirdCull.ps1') -Background -Restart

    $Modules = Join-Path $env:APPDATA 'Adobe\Lightroom\Modules'
    $Plugin = Join-Path $Modules 'BirdCull.lrplugin'
    New-Item -ItemType Directory -Force -Path $Modules | Out-Null
    $Stage = Join-Path $Modules ('.birdcull-' + [guid]::NewGuid())
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'payload\plugin\BirdCull.lrplugin') -Destination $Stage -Recurse
    try {
        if (Get-Item -LiteralPath $Plugin -Force -ErrorAction SilentlyContinue) {
            $Backup = Join-Path $DataDir ('plugin-backups\' + [guid]::NewGuid())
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
