param(
    [string]$Python = "python",
    [string]$ProjectRoot = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
Set-Location $ProjectRoot

$logDir = Join-Path $ProjectRoot "outputs\ablation\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Wait-ForExistingAblation {
    while ($true) {
        $running = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" |
            Where-Object { $_.CommandLine -match "scripts\\run_ablation.py" }

        if (-not $running) {
            break
        }

        $pids = ($running | ForEach-Object { $_.ProcessId }) -join ","
        $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        "[$timestamp] Waiting for existing run_ablation.py process(es): $pids" |
            Out-File -FilePath (Join-Path $logDir "remaining_ablation_queue.log") -Append -Encoding utf8
        Start-Sleep -Seconds 60
    }
}

$variants = @(
    "no_recon_loss",
    "random_mask_only",
    "no_curriculum"
)

foreach ($variant in $variants) {
    Wait-ForExistingAblation

    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$timestamp] Starting $variant" | Out-File -FilePath (Join-Path $logDir "remaining_ablation_queue.log") -Append -Encoding utf8

    $proc = Start-Process -FilePath $Python `
        -ArgumentList @("scripts\run_ablation.py", "--config", "configs\default.yaml", "--fold", "all", "--variants", $variant) `
        -WorkingDirectory $ProjectRoot `
        -RedirectStandardOutput (Join-Path $logDir "${variant}_5fold_stdout.log") `
        -RedirectStandardError (Join-Path $logDir "${variant}_5fold_stderr.log") `
        -Wait `
        -PassThru

    $exitCode = $proc.ExitCode
    $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "[$timestamp] Finished $variant with exit code $exitCode" | Out-File -FilePath (Join-Path $logDir "remaining_ablation_queue.log") -Append -Encoding utf8

    if ($exitCode -ne 0) {
        throw "Ablation variant $variant failed with exit code $exitCode"
    }
}

$timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
"[$timestamp] Remaining ablation queue completed" | Out-File -FilePath (Join-Path $logDir "remaining_ablation_queue.log") -Append -Encoding utf8

