# Long ACT training (100k steps) -> offline chunk check on every checkpoint -> ID rollout (20 rounds).
# Same evaluation conditions as baseline100_act_resetfix: seed 2417, 4 envs, checkpoint default 25-step horizon.
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$run='task3_act_baseline100_long_v1'
$steps=100000
$saveFreq=10000
$project='/home/user/physical_final/physical-ai26-course-project'
$linuxRoot='/mnt/d/IsaacSim/Task3'
$linuxJob="$linuxRoot/baseline100_act_long"
$trainingOutput=Join-Path $root "training/$run"
$trained=Join-Path $trainingOutput ("checkpoints/{0:D6}/pretrained_model" -f $steps)
$trainingLog=Join-Path $root "logs/$run.log"
$evaluation=Join-Path $root "evaluation/$run"
$checkpoint=Join-Path $evaluation 'checkpoint'
$offlineJson=Join-Path $evaluation 'offline_chunk_check.json'
$offlineLog=Join-Path $root "logs/offline_chunk_check_$run.log"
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
    training_steps=$steps
    save_freq=$saveFreq
    training_episodes=100
    training_root=$trainingOutput
    training_log=$trainingLog
    evaluation_seed=$seed
    evaluation_rounds=$rounds
    evaluation=@()
}

function Set-Stage([string]$Stage) {
    $state.stage=$Stage
    $state.updated=Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK'
    $state | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $stateFile -Encoding UTF8
    Write-Output "[$($state.updated)] $Stage"
}

function Test-Model([string]$Path) {
    foreach ($name in 'config.json','model.safetensors','policy_preprocessor.json','policy_postprocessor.json','train_config.json') {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $name) -PathType Leaf)) { return $false }
    }
    return $true
}

$existing=Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]baseline100_act_long[\\/]run\.ps1'
}
if ($existing) { throw 'Long ACT job already running.' }
if (Get-Process kit -ErrorAction SilentlyContinue) { throw 'Isaac Sim (kit.exe) is already running.' }

try {
    $trainingDone=(Test-Model $trained) -and (Test-Path -LiteralPath $trainingLog) -and (Select-String -LiteralPath $trainingLog -SimpleMatch 'End of training' -Quiet)
    if (-not $trainingDone) {
        Set-Stage 'training'
        $arguments=@('-d','Ubuntu-26.04','--cd',$project,'-e','bash',"$linuxJob/train.sh")
        if (Test-Path -LiteralPath $trainingOutput) {
            $last=Get-ChildItem -LiteralPath (Join-Path $trainingOutput 'checkpoints') -Directory -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -match '^\d+$' -and (Test-Model (Join-Path $_.FullName 'pretrained_model')) } |
                Sort-Object Name -Descending | Select-Object -First 1
            if (-not $last) { throw "Training output $trainingOutput exists but has no complete checkpoint to resume." }
            $arguments += "$linuxRoot/training/$run/checkpoints/$($last.Name)/pretrained_model/train_config.json"
        }
        $ErrorActionPreference='Continue'
        & wsl.exe @arguments
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        if ($code -ne 0 -or -not (Test-Model $trained) -or -not (Select-String -LiteralPath $trainingLog -SimpleMatch 'End of training' -Quiet)) {
            throw "Training failed or the final checkpoint is missing. Exit $code. See $trainingLog."
        }
    }
    $state.model_hash=(Get-FileHash -LiteralPath (Join-Path $trained 'model.safetensors') -Algorithm SHA256).Hash

    if (-not (Test-Path -LiteralPath $offlineJson)) {
        Set-Stage 'offline_check'
        $ckpts=(1..($steps / $saveFreq) | ForEach-Object { '{0:D6}' -f ($_ * $saveFreq) }) -join ','
        $ErrorActionPreference='Continue'
        & wsl.exe -d Ubuntu-26.04 --cd /tmp -e env HF_HUB_OFFLINE=1 "$project/.venv/bin/python" -I "$linuxRoot/diagnose_act/offline_chunk_check.py" `
            --ckpt_dir "$linuxRoot/training/$run/checkpoints" --ckpts $ckpts --out "$linuxRoot/evaluation/$run/offline_chunk_check.json" 2>&1 |
            ForEach-Object { "$_" } | Out-File -FilePath $offlineLog -Encoding utf8
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        if ($code -ne 0 -or -not (Test-Path -LiteralPath $offlineJson)) {
            throw "Offline check failed. Exit $code. See $offlineLog."
        }
    }

    [IO.Directory]::CreateDirectory($checkpoint) | Out-Null
    Get-ChildItem -LiteralPath $trained -File | Copy-Item -Destination $checkpoint -Force
    $evalHash=(Get-FileHash -LiteralPath (Join-Path $checkpoint 'model.safetensors') -Algorithm SHA256).Hash
    if ($state.model_hash -ne $evalHash) { throw 'Evaluation checkpoint failed integrity check.' }

    $group='id'
    $log=Join-Path $root "logs/rollout_$($run)_$group.log"
    $groupJson=Join-Path $evaluation "$group.jsonl"
    if (-not (Test-Path -LiteralPath $groupJson)) {
        Set-Stage "evaluation_$group"
        $ErrorActionPreference='Continue'
        & 'D:/IsaacSim/5.1.0/python.bat' "$root/run_task3_rollout.py" --task (Join-Path $root 'evaluation/task3_local_id_eval.py') --policy_checkpoint_path $checkpoint --seed $seed --eval_rounds $rounds --num_envs $envs 2>&1 |
            ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        $found=Select-String -LiteralPath $log -Pattern '^\[rollout\] per-episode log:\s+(?<path>.+)$' | Select-Object -Last 1
        if ($code -ne 0 -or -not $found -or -not (Select-String -LiteralPath $log -SimpleMatch '[Evaluation] Final success rate:' -Quiet)) {
            throw "Evaluation $group failed or did not finish. Exit $code. See $log."
        }
        Copy-Item -LiteralPath (Join-Path (Join-Path $root 'course') $found.Matches[0].Groups['path'].Value.Trim()) -Destination $groupJson
    }
    $records=@(Get-Content -LiteralPath $groupJson | ConvertFrom-Json | Where-Object { $_.type -eq 'episode' })
    if ($records.Count -ne $rounds -or @($records | Where-Object { $_.status -notin 'succeeded','failed' }).Count) {
        throw "Evaluation $group has an incomplete episode log."
    }
    $state.evaluation=@(@{
        group=$group
        episodes=$records.Count
        success=@($records | Where-Object status -EQ 'succeeded').Count
        log=$groupJson
    })
    Set-Stage 'done'
} catch {
    $state.error=$_.Exception.Message
    Set-Stage 'failed'
    throw
}
