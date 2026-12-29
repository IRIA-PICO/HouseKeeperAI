# DAgger in AssistEnv for the other two students (bcppo_s1, bcppo_s2), in parallel.
# Same configuration as dagger_s3: 4 rounds x 60 episodes, student lookahead 0.4, ScriptedController as the expert.
$python = (Resolve-Path ".venv\Scripts\python.exe").Path
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force runs\dagger_logs | Out-Null
$demos = (Get-ChildItem data\demos -Directory -Filter "demos_200_*" | Select-Object -Last 1).FullName
$jobs = @()
foreach ($s in 1, 2) {
    $run = Get-ChildItem runs -Directory -Filter "bcppo_s${s}_*" | Sort-Object Name | Select-Object -Last 1
    $arguments = @("-m", "housekeeper.scripts.train_dagger", "--student", "`"$($run.FullName)\final_model.zip`"",
                   "--demos", "`"$demos`"", "--name", "dagger_s$s", "--rounds", "4", "--episodes", "60", "--workers", "4")
    $jobs += Start-Process $python -ArgumentList $arguments -PassThru -NoNewWindow `
        -RedirectStandardOutput "runs\dagger_logs\dagger_s$s.log" -RedirectStandardError "runs\dagger_logs\dagger_s$s.err"
}
$jobs | Wait-Process
