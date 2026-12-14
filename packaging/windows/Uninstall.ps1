# Called by the NSIS uninstaller: stop the BirdCull engine and remove the
# Lightroom plug-in. The uninstaller then deletes %LOCALAPPDATA%\BirdCull.
# Photos, ratings and keywords already written to the Lightroom catalog stay.
$ErrorActionPreference = 'Continue'
$DataDir = Join-Path $env:LOCALAPPDATA 'BirdCull'
$Prefix = $DataDir + '\'

# Every process started from BirdCull's own runtimes (the server and its workers).
$Procs = @(Get-CimInstance Win32_Process | Where-Object {
    $_.ExecutablePath -and $_.ExecutablePath.StartsWith($Prefix, [StringComparison]::OrdinalIgnoreCase)
})
foreach ($P in $Procs) {
    Write-Host "Stopping $($P.Name) ($($P.ProcessId))"
    Stop-Process -Id $P.ProcessId -Force -ErrorAction SilentlyContinue
}
foreach ($P in $Procs) { Wait-Process -Id $P.ProcessId -Timeout 15 -ErrorAction SilentlyContinue }

$Plugin = Join-Path $env:APPDATA 'Adobe\Lightroom\Modules\BirdCull.lrplugin'
if (Test-Path -LiteralPath $Plugin) {
    Remove-Item -LiteralPath $Plugin -Recurse -Force -ErrorAction SilentlyContinue
}
