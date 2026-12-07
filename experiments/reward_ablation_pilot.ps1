# Reward ablation, PILOT: only the collision penalty changes (R01 -2, R02 -5, R03 -8).
# Conventional PPO (no curriculum), with person, 150k steps, seed 1, ~20 minutes in total.
# Each final_model.zip is evaluated on the PILOT VALIDATION seeds 25000-25199 (200 episodes).
# The final TEST seeds 40000+ are NOT used here: they are reserved for the definitive evaluation.
#
# Run from the HouseKeeperAI folder:   powershell -ExecutionPolicy Bypass -File experiments\reward_ablation_pilot.ps1
param([int]$Timesteps = 150000, [int]$Seed = 1)

$python = ".venv\Scripts\python.exe"
$logs = "runs\ablation_logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:PYTHONUNBUFFERED = "1"
$configs = [ordered]@{ "R01" = "-2"; "R02" = "-5"; "R03" = "-8" }

foreach ($id in $configs.Keys) {
    $name = "abl_${id}_s$Seed"
    Write-Output "$(Get-Date -Format 'HH:mm:ss') train $name (collision penalty $($configs[$id]))"
    & $python -m housekeeper.scripts.train_nav --name $name --timesteps $Timesteps --person --seed $Seed `
        --collision-penalty $configs[$id] *> "$logs\$name.log"
    $run = Get-ChildItem runs -Directory -Filter "${name}_*" | Sort-Object Name | Select-Object -Last 1
    Write-Output "$(Get-Date -Format 'HH:mm:ss') validate $($run.Name)"
    & $python -m housekeeper.scripts.evaluate_nav --model "$($run.FullName)\final_model.zip" --person `
        --seed 25000 --episodes 200 *> "$logs\$name.val.log"
}
& $python -m housekeeper.scripts.analyze_results "results/models/abl_R01_s${Seed}_*_person_*" `
    "results/models/abl_R02_s${Seed}_*_person_*" "results/models/abl_R03_s${Seed}_*_person_*" `
    --out "results/comparison/reward_ablation_pilot_s$Seed.csv"
Write-Output "$(Get-Date -Format 'HH:mm:ss') DONE"
