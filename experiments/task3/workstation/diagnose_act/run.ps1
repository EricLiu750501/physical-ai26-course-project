$ErrorActionPreference='Stop'
$r=Split-Path -Parent $PSScriptRoot
$run='task3_act_baseline100_resetfix_v1'
$out=Join-Path $r 'evaluation/task3_act_baseline100_v1/diagnostics'
$checkpoint=Join-Path $r "evaluation/$run/checkpoint"
$fixJob=Join-Path $r 'baseline100_act_resetfix/coordinator.pid'
$primary=[int](Get-Content -LiteralPath $fixJob)
$env:OMNI_KIT_ACCEPT_EULA='YES'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUNBUFFERED='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
Set-Location -LiteralPath $r

function Status([string]$Value) {
    "$Value $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')" | Set-Content -LiteralPath (Join-Path $out 'status.txt') -Encoding UTF8
    Write-Output $Value
}

try {
    Status 'waiting_for_public_reevaluation'
    while (Get-Process -Id $primary -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 15 }
    $horizonDir=Join-Path $r 'baseline100_act_horizon5'
    $horizonStatus=Get-Content -LiteralPath (Join-Path $horizonDir 'status.json') -Raw | ConvertFrom-Json
    if ($horizonStatus.stage -like 'evaluation_*' -or $horizonStatus.stage -eq 'reporting') {
        $horizonJob=[int](Get-Content -LiteralPath (Join-Path $horizonDir 'coordinator.pid'))
        Status 'waiting_for_horizon5'
        while (Get-CimInstance Win32_Process -Filter "ProcessId = $horizonJob" | Where-Object { $_.CommandLine -match 'baseline100_act_horizon5[\\/]run\.ps1' }) {
            Start-Sleep -Seconds 15
        }
    }
    foreach ($case in 'original','training_light','training_light_and_damping') {
        if ($case -eq 'training_light_and_damping' -and $lightSuccess -gt 0) { break }
        $existingEpisodes=Join-Path $out "$($case)_episodes.jsonl"
        if ((Test-Path -LiteralPath $existingEpisodes) -and (Test-Path -LiteralPath (Join-Path $out "$($case)_summary.json"))) {
            $records=@(Get-Content -LiteralPath $existingEpisodes | ConvertFrom-Json | Where-Object type -EQ 'episode')
            if ($records.Count -ne 4 -or @($records | Where-Object { $_.status -notin 'succeeded','failed' }).Count) {
                throw "Existing trace $case did not finish four episodes."
            }
            if ($case -eq 'training_light') { $lightSuccess=@($records | Where-Object status -EQ 'succeeded').Count }
            continue
        }
        Status $case
        $env:TASK3_TRACE_LIGHTING=if ($case -eq 'original') {'original'} else {'training'}
        $env:TASK3_TRACE_DAMPING=if ($case -eq 'training_light_and_damping') {'training'} else {'original'}
        $env:TASK3_TRACE_OUTPUT=Join-Path $out "$case.jsonl"
        $log=Join-Path $out "$($case)_rollout.log"
        $ErrorActionPreference='Continue'
        & 'D:/IsaacSim/5.1.0/python.bat' "$r/run_task3_diagnostic.py" --task "$r/evaluation/task3_local_id_eval.py" --policy_checkpoint_path $checkpoint --seed 2417 --eval_rounds 4 --num_envs 4 2>&1 |
            Tee-Object -FilePath $log |
            Where-Object { "$_" -match '\[Evaluation\]|Local LeRobot policy|Traceback|[A-Za-z]+Error:' }
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        $found=Select-String -LiteralPath $log -Pattern '^\[rollout\] per-episode log:\s+(?<path>.+)$' | Select-Object -Last 1
        if ($code -ne 0 -or -not $found -or -not (Test-Path -LiteralPath (Join-Path $out "$($case)_summary.json"))) {
            throw "Trace $case failed. See $log."
        }
        $path=Join-Path (Join-Path $r 'course') ($found.Matches[0].Groups['path'].Value.Trim())
        $destination=Join-Path $out "$($case)_episodes.jsonl"
        Copy-Item -LiteralPath $path -Destination $destination
        $records=@(Get-Content -LiteralPath $destination | ConvertFrom-Json | Where-Object type -EQ 'episode')
        if ($records.Count -ne 4 -or @($records | Where-Object { $_.status -notin 'succeeded','failed' }).Count) {
            throw "Trace $case did not finish four episodes."
        }
        if ($case -eq 'training_light') { $lightSuccess=@($records | Where-Object status -EQ 'succeeded').Count }
    }
    Status 'done'
} catch {
    Status ("failed " + $_.Exception.Message)
    throw
}
