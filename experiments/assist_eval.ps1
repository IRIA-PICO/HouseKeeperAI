# Evaluate low-level controllers inside AssistEnv with Lucia's high-level PPO (ppo01).
# Read only: nothing of AssistEnv or of the high-level scripts is modified. Every controller
# plays the same episodes (seeds 1000000+), full task, deterministic.
#
# Run from the HouseKeeperAI folder:
#   powershell -ExecutionPolicy Bypass -File experiments\assist_eval.ps1
param([int]$Episodes = 100, [string]$HighRun = "ppo01")

$python = ".venv\Scripts\python.exe"
$logs = "runs\assist_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONUNBUFFERED = "1"

$controllers = [ordered]@{ "scripted" = $null; "curr_s3" = "models\nav\curr_s3\final_model.zip" }
foreach ($s in 1, 2, 3) {
    $run = Get-ChildItem runs -Directory -Filter "bcppo_s${s}_*" | Sort-Object Name | Select-Object -Last 1
    $controllers["bcppo_s$s"] = "$($run.FullName)\final_model.zip"
}

foreach ($name in $controllers.Keys) {
    Write-Output "$(Get-Date -Format 'HH:mm:ss') AssistEnv with $name"
    $extra = @()
    if ($controllers[$name]) { $extra = @("--nav-model", $controllers[$name]) }
    & $python -m housekeeper.scripts.train_ppo_curriculum --run $HighRun --eval --episodes $Episodes @extra *> "$logs\$name.log"
    if ($LASTEXITCODE -ne 0) { throw "evaluation with $name failed, see $logs\$name.log" }
    Get-Content "$logs\$name.log" | Select-Object -Last 8
}
Write-Output "$(Get-Date -Format 'HH:mm:ss') DONE"
