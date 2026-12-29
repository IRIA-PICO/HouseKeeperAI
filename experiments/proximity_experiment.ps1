# Experiment 1, proximity-aware PPO. Only the proximity penalty changes:
#   v0  original   -0.05 from 0.15 m (control run)
#   v1             -0.10 from 0.30 m
#   v2             -0.20 from 0.30 m
# Conventional PPO (no curriculum), with person, 300k steps, one seed per call, about 1 hour.
# Each final_model.zip is evaluated on the VALIDATION seeds 25000-25499 (500 tasks), together
# with the existing conv_s1..3 as reference. The TEST seeds 40000+ are NOT used here.
#
# Run from the HouseKeeperAI folder:
#   powershell -ExecutionPolicy Bypass -File experiments\proximity_experiment.ps1 -Seed 1
param([int]$Seed = 1, [int]$Timesteps = 300000, [int]$Episodes = 500,
      [string]$Variants = "v0,v1,v2")   # e.g. -Variants v1 trains only that one

$python = ".venv\Scripts\python.exe"
$logs = "runs\proximity_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONUNBUFFERED = "1"
$configs = [ordered]@{
    "v0" = @("-0.05", "0.15")
    "v1" = @("-0.1", "0.3")
    "v2" = @("-0.2", "0.3")
}

function Test-Model($model, $name) {
    Write-Output "$(Get-Date -Format 'HH:mm:ss') validate $name"
    & $python -m housekeeper.scripts.evaluate_nav --model $model --person `
        --seed 25000 --episodes $Episodes *> "$logs\$name.val.log"
    if ($LASTEXITCODE -ne 0) { throw "evaluation of $name failed, see $logs\$name.val.log" }
}

$patterns = @()
foreach ($id in $Variants -split ",") {
    if (-not $configs.Contains($id)) { throw "unknown variant '$id' (use v0, v1 or v2)" }
    $name = "prox_${id}_s$Seed"
    $penalty, $distance = $configs[$id]
    Write-Output "$(Get-Date -Format 'HH:mm:ss') train $name (penalty $penalty from $distance m)"
    & $python -m housekeeper.scripts.train_nav --name $name --timesteps $Timesteps --person --seed $Seed `
        --proximity-penalty $penalty --proximity-distance $distance *> "$logs\$name.log"
    if ($LASTEXITCODE -ne 0) { throw "training of $name failed, see $logs\$name.log" }
    $run = Get-ChildItem runs -Directory -Filter "${name}_*" | Sort-Object Name | Select-Object -Last 1
    Test-Model "$($run.FullName)\final_model.zip" $name
    $patterns += "results/models/${name}_*_person_*"
}

# Reference: the original reward trained earlier with three seeds. Evaluated once.
# Only the folders with the same number of episodes: older evaluations are not comparable.
function Find-Result($name) {
    Get-ChildItem results\models -Directory -Filter "${name}_final_model_person_*" |
        Where-Object { (Get-Content "$($_.FullName)\summary.json" -Raw) -match "`"episodes`": $Episodes," } |
        Sort-Object Name | Select-Object -Last 1
}
foreach ($s in 1, 2, 3) {
    if (-not (Find-Result "conv_s$s")) { Test-Model "models\nav\conv_s$s\final_model.zip" "conv_s$s" }
    $patterns += "results/models/$((Find-Result "conv_s$s").Name)"
}

& $python -m housekeeper.scripts.analyze_results @patterns --out "results/comparison/proximity_s$Seed.csv"
Write-Output "$(Get-Date -Format 'HH:mm:ss') DONE"
