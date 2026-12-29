# Confirmation on a NEW block of AssistEnv seeds (3_000_000+; never used for training or diagnosis):
# scripted, the three original students (lookahead 1.0), and the three DAgger students at round 0 and 4 (lookahead 0.4).
# The final test (seeds 40000+) is not used.
param([int]$Episodes = 100, [int]$Parallel = 8)
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
$env:PYTHONUNBUFFERED = "1"
$logs = "runs\dagger_logs"
$jobs = @()
function Start-Eval($label, $model, $lookahead) {
    $arguments = @("-m", "housekeeper.scripts.diagnose_assist", "--label", "conf_$label", "--episodes", $Episodes, "--first-seed", "3000000")
    if ($model) { $arguments += @("--nav-model", "`"$model`"") }
    if ($lookahead) { $arguments += @("--lookahead", $lookahead) }
    while (@($script:jobs | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep 5 }
    $script:jobs += Start-Process $python -ArgumentList $arguments -PassThru -NoNewWindow `
        -RedirectStandardOutput "$logs\conf_$label.log" -RedirectStandardError "$logs\conf_$label.err"
}
Start-Eval "scripted" $null $null
foreach ($s in 1, 2, 3) {
    $orig = Get-ChildItem runs -Directory -Filter "bcppo_s${s}_*" | Sort-Object Name | Select-Object -Last 1
    $dag = Get-ChildItem runs -Directory -Filter "dagger_s${s}_2*" | Sort-Object Name | Select-Object -Last 1
    Start-Eval "bcppo_s${s}_original" "$($orig.FullName)\final_model.zip" $null
    Start-Eval "dagger_s${s}_r0" "$($dag.FullName)\round_00\model.zip" 0.4
    Start-Eval "dagger_s${s}_r4" "$($dag.FullName)\round_04\model.zip" 0.4
}
$jobs | Wait-Process
