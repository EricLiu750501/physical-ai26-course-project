$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$run='task3_act_baseline100_v1'
$project='/home/user/physical_final/physical-ai26-course-project'
$linuxJob='/mnt/d/IsaacSim/Task3/baseline100_act'
$evaluation=Join-Path $root "evaluation/$run"
$checkpoint=Join-Path $evaluation 'checkpoint'
$trainingOutput=Join-Path $root "training/$run"
$trained=Join-Path $trainingOutput 'checkpoints/020000/pretrained_model'
$trainingLog=Join-Path $root "logs/$run.log"
$reportLog=Join-Path $root "logs/rollout_$($run)_report.log"
$stateFile=Join-Path $PSScriptRoot 'status.json'
$env:OMNI_KIT_ACCEPT_EULA='YES'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUNBUFFERED='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$seed=2417
$rounds=20
$envs=4
Set-Location -LiteralPath $root
[IO.Directory]::CreateDirectory($evaluation) | Out-Null

$state=[ordered]@{
    stage='starting'
    training_steps=20000
    training_episodes=100
    training_root=$trainingOutput
    training_log=$trainingLog
    evaluation_seed=$seed
    evaluation_rounds_per_group=$rounds
    evaluation=@()
}

function Set-Stage([string]$Stage) {
    $state.stage=$Stage
    $state.updated=Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK'
    $state | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $stateFile -Encoding UTF8
    Write-Output "[$($state.updated)] $Stage"
}

function Check-Model([string]$Path) {
    foreach ($name in 'config.json','model.safetensors','policy_preprocessor.json','policy_postprocessor.json','train_config.json') {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $name) -PathType Leaf)) { return $false }
    }
    return $true
}

$existing=Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]baseline100_act[\\/]run\.ps1'
}
if ($existing) { throw 'Baseline ACT job already running.' }

try {
    if (-not (Check-Model $trained) -or -not (Test-Path -LiteralPath $trainingLog) -or -not (Select-String -LiteralPath $trainingLog -SimpleMatch 'End of training' -Quiet)) {
        Set-Stage 'training'
        $arguments=@('-d','Ubuntu-26.04','--cd',$project,'-e','bash',"$linuxJob/train.sh")
        if (Test-Path -LiteralPath $trainingOutput) {
            $last=Get-ChildItem -LiteralPath (Join-Path $trainingOutput 'checkpoints') -Directory |
                Where-Object { $_.Name -match '^\d+$' -and (Check-Model (Join-Path $_.FullName 'pretrained_model')) } |
                Sort-Object Name -Descending | Select-Object -First 1
            if (-not $last) { throw 'Existing training run has no complete checkpoint to resume.' }
            $arguments += "/mnt/d/IsaacSim/Task3/training/$run/checkpoints/$($last.Name)/pretrained_model/train_config.json"
        }
        $ErrorActionPreference='Continue'
        & wsl.exe @arguments 2>&1 | Tee-Object -FilePath $trainingLog -Append |
            Where-Object { "$_" -match 'Creating dataset|Creating policy|Start offline training|step:|checkpoint|End of training|Traceback|[A-Za-z]+Error:' }
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        if ($code -ne 0 -or -not (Check-Model $trained) -or -not (Select-String -LiteralPath $trainingLog -SimpleMatch 'End of training' -Quiet)) {
            throw "Training failed or a final checkpoint is missing. Exit $code. See $trainingLog."
        }
    }

    [IO.Directory]::CreateDirectory($checkpoint) | Out-Null
    Get-ChildItem -LiteralPath $trained -File | Copy-Item -Destination $checkpoint -Force
    $sourceHash=(Get-FileHash -LiteralPath (Join-Path $trained 'model.safetensors') -Algorithm SHA256).Hash
    $evalHash=(Get-FileHash -LiteralPath (Join-Path $checkpoint 'model.safetensors') -Algorithm SHA256).Hash
    if ($sourceHash -ne $evalHash) { throw 'Evaluation checkpoint failed integrity check.' }
    $state.model_hash=$sourceHash

    $tasks=[ordered]@{
        id=(Join-Path $root 'evaluation/task3_local_id_eval.py')
        public=(Join-Path $root 'course/eval/toy_blocks_collection_eval.py')
    }
    foreach ($group in $tasks.Keys) {
        $log=Join-Path $root "logs/rollout_$($run)_$group.log"
        $groupJson=Join-Path $evaluation "$group.jsonl"
        if (-not (Test-Path -LiteralPath $groupJson)) {
            Set-Stage "evaluation_$group"
            $ErrorActionPreference='Continue'
            & 'D:/IsaacSim/5.1.0/python.bat' "$root/run_task3_rollout.py" --task $tasks[$group] --policy_checkpoint_path $checkpoint --seed $seed --eval_rounds $rounds --num_envs $envs 2>&1 |
                Tee-Object -FilePath $log | Where-Object { "$_" -match '\[rollout\]|\[Evaluation\]|Loading local|LeRobot policy|Traceback|Error:|fatal exception' }
            $code=$LASTEXITCODE
            $ErrorActionPreference='Stop'
            $found=Select-String -LiteralPath $log -Pattern '^\[rollout\] per-episode log:\s+(?<path>.+)$' | Select-Object -Last 1
            if ($code -ne 0 -or -not $found -or -not (Select-String -LiteralPath $log -SimpleMatch '[Evaluation] Final success rate:' -Quiet)) {
                throw "Evaluation $group failed or did not finish. Exit $code. See $log."
            }
            $relativeLog=$found.Matches[0].Groups['path'].Value.Trim()
            Copy-Item -LiteralPath (Join-Path (Join-Path $root 'course') $relativeLog) -Destination $groupJson
        }
        $records=@(Get-Content -LiteralPath $groupJson | ConvertFrom-Json | Where-Object { $_.type -eq 'episode' })
        if ($records.Count -ne $rounds -or @($records | Where-Object { $_.status -notin 'succeeded','failed' }).Count) {
            throw "Evaluation $group has an incomplete episode log."
        }
        $state.evaluation+=@{
            group=$group
            episodes=$records.Count
            success=@($records | Where-Object status -EQ 'succeeded').Count
            log=$groupJson
        }
    }

    Set-Stage 'reporting'
    $ErrorActionPreference='Continue'
    & wsl.exe -d Ubuntu-26.04 --cd $project -e ./.venv/bin/python "$linuxJob/report.py" 2>&1 |
        Tee-Object -FilePath $reportLog
    $code=$LASTEXITCODE
    $ErrorActionPreference='Stop'
    if ($code -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $evaluation 'results.json'))) {
        throw "Evaluation reports were not generated. Exit $code. See $reportLog."
    }
    Set-Stage 'done'
} catch {
    $state.error=$_.Exception.Message
    Set-Stage 'failed'
    throw
}
