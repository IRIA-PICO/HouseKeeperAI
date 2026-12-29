# Experiment 2, Behavioral Cloning + PPO. For each seed:
#   bc_s<seed>     BC from the 200 expert demonstrations (seconds)
#   bcppo_s<seed>  that model continued with 300k PPO steps (same budget as conv_s1..3)
# Original reward, no curriculum, with person. Every model is evaluated on the VALIDATION
# seeds 25000-25499 (500 tasks), as are curr_s1..3. The TEST seeds 40000+ are NOT used here.
#
# Run from the HouseKeeperAI folder:
#   powershell -ExecutionPolicy Bypass -File experiments\bc_ppo_experiment.ps1
param([int[]]$Seeds = @(1, 2, 3), [int]$Timesteps = 300000, [int]$Episodes = 500,
      [string]$Demos = "data\demos\demos_200_20261204-184231")

$python = ".venv\Scripts\python.exe"
$logs = "runs\bc_ppo_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONUNBUFFERED = "1"

function Write-Step($text) { Write-Output "$(Get-Date -Format 'HH:mm:ss') $text" }

function Test-Model($model, $name) {
    Write-Step "validate $name"
    & $python -m housekeeper.scripts.evaluate_nav --model $model --person `
        --seed 25000 --episodes $Episodes *> "$logs\$name.val.log"
    if ($LASTEXITCODE -ne 0) { throw "evaluation of $name failed, see $logs\$name.val.log" }
}

function Get-LastRun($name) {
    $run = Get-ChildItem runs -Directory -Filter "${name}_*" | Sort-Object Name | Select-Object -Last 1
    "$($run.FullName)\final_model.zip"
}

# Newest result of a model with the same number of episodes (others are not comparable).
function Find-Result($name) {
    Get-ChildItem results\models -Directory -Filter "${name}_*_person_*" |
        Where-Object { (Get-Content "$($_.FullName)\summary.json" -Raw) -match "`"episodes`": $Episodes," } |
        Sort-Object Name | Select-Object -Last 1
}

foreach ($s in $Seeds) {
    Write-Step "behavioral cloning bc_s$s"
    & $python -m housekeeper.scripts.train_bc --demos $Demos --name "bc_s$s" --seed $s *> "$logs\bc_s$s.log"
    if ($LASTEXITCODE -ne 0) { throw "BC bc_s$s failed, see $logs\bc_s$s.log" }
    $bc = Get-LastRun "bc_s$s"
    Test-Model $bc "bc_s$s"

    Write-Step "train bcppo_s$s ($Timesteps PPO steps)"
    & $python -m housekeeper.scripts.train_nav --resume $bc --name "bcppo_s$s" --seed $s `
        --timesteps $Timesteps --person *> "$logs\bcppo_s$s.log"
    if ($LASTEXITCODE -ne 0) { throw "training of bcppo_s$s failed, see $logs\bcppo_s$s.log" }
    Test-Model (Get-LastRun "bcppo_s$s") "bcppo_s$s"
}

foreach ($s in 1, 2, 3) {
    if (-not (Find-Result "curr_s$s")) { Test-Model "models\nav\curr_s$s\final_model.zip" "curr_s$s" }
}

$names = @()
foreach ($group in "bc", "bcppo", "conv", "curr") { foreach ($s in 1, 2, 3) { $names += "${group}_s$s" } }
$folders = $names | ForEach-Object { Find-Result $_ } | Where-Object { $_ } |
    ForEach-Object { "results/models/$($_.Name)" }
& $python -m housekeeper.scripts.analyze_results @folders --out results/comparison/bc_ppo.csv
Write-Step "DONE"
