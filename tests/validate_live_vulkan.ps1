# Runs the desktop presentation path; offscreen screenshots do not exercise presentation
# semaphores or overlapping frame submissions. The smoke test restores the wallpaper on exit.
[CmdletBinding()]
param(
    [ValidateSet('win-clang-debug', 'win-msvc-debug')]
    [string]$Preset = 'win-clang-debug',
    [ValidatePattern('^[A-Za-z0-9_/-]+$')]
    [string[]]$Maps = @('background01', 'background02'),
    [ValidateRange(5, 120)]
    [int]$Seconds = 20,
    [switch]$IsolateLayers,
    [string]$OutputDirectory = ''
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$daemon = Join-Path $workspace "build/$Preset/apps/daemon/slw-daemon.exe"
if (!(Test-Path -LiteralPath $daemon)) { throw "Build $Preset before running live validation." }
if (Get-Process -Name slw-daemon -ErrorAction SilentlyContinue) {
    throw 'Exit the running daemon before the live validation test.'
}
if (!$OutputDirectory) { $OutputDirectory = Join-Path $workspace "build/live-validation/$Preset" }
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$configPath = Join-Path $OutputDirectory 'config.toml'
$cachePath = (Join-Path $OutputDirectory 'cache').Replace('\', '/')
@"
fps_cap = 60
enable_audio = false
pause_when_occluded = false
pause_on_battery = false
cache_dir = "$cachePath"
"@ | Set-Content -LiteralPath $configPath

$oldSync = $env:VK_LAYER_VALIDATE_SYNC
$oldLayerFilter = $env:VK_LOADER_LAYERS_DISABLE
try {
    $env:VK_LAYER_VALIDATE_SYNC = '1'
    if ($IsolateLayers) { $env:VK_LOADER_LAYERS_DISABLE = '~implicit~' }
    foreach ($map in $Maps) {
        $stem = $map.Replace('/', '_')
        $logPath = Join-Path $OutputDirectory "$stem.log"
        $stdoutPath = Join-Path $OutputDirectory "$stem.stdout.log"
        $arguments = "--config `"$configPath`" --map $map --fps-cap 60 --smoke-test $Seconds --ignore-occlusion"
        $process = Start-Process -FilePath $daemon -ArgumentList $arguments -WindowStyle Hidden -PassThru `
            -RedirectStandardError $logPath -RedirectStandardOutput $stdoutPath
        if (!$process.WaitForExit(($Seconds + 60) * 1000)) {
            throw "Live validation timed out; see $logPath"
        }
        $process.WaitForExit() # Finish draining redirected output.
        $log = Get-Content -Raw -LiteralPath $logPath
        $errors = @([regex]::Matches($log, '(?m)^.*\[ERR\].*$'))
        $frameSummary = [regex]::Match($log, 'summary \| frames=(\d+)')
        if ($process.ExitCode -ne 0 -or $errors.Count -gt 0) {
            $errors | Select-Object -First 4 | ForEach-Object { Write-Output $_.Value }
            throw "$map failed: exit=$($process.ExitCode), errors=$($errors.Count). See $logPath"
        }
        if (!$log.Contains('validation=ON') -or !$frameSummary.Success -or
            [uint64]$frameSummary.Groups[1].Value -lt 60) {
            throw "$map did not validate at least 60 live frames. See $logPath"
        }
        Write-Output "$map passed: $($frameSummary.Groups[1].Value) live frames, zero errors. Log: $logPath"
    }
} finally {
    $env:VK_LAYER_VALIDATE_SYNC = $oldSync
    $env:VK_LOADER_LAYERS_DISABLE = $oldLayerFilter
}
