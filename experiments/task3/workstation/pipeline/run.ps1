# One feedback iteration: robust collection -> consolidation + verification -> ACT training -> traced rollouts.
# Every stage is skipped when its output already exists, so the script can be re-run after an interruption.
# Evaluation: seed 2417, 4 envs; each group in -Evals is "<label>:<id|public>:<te|chunk>:<rounds>".
param(
    [Parameter(Mandatory)][string]$Dataset,
    [Parameter(Mandatory)][string]$Run,
    [ValidateSet('recording', 'wide')][string]$Layout = 'recording',
    [int]$Target = 100,
    [int]$SeedBase = 3000,
    [double]$ExpectedSuccess = 0.6,
    [int]$Steps = 100000,
    [string[]]$Evals = @('id_te:id:te:50', 'public_te:public:te:50')
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$project = '/home/user/physical_final/physical-ai26-course-project'
$linuxRoot = '/mnt/d/IsaacSim/Task3'
$stateFile = Join-Path $PSScriptRoot "$Run.status.json"
$trainingOutput = Join-Path $root "training/$Run"
$trained = Join-Path $trainingOutput ('checkpoints/{0:D6}/pretrained_model' -f $Steps)
$trainingLog = Join-Path $root "logs/$Run.log"
$evaluation = Join-Path $root "evaluation/$Run"
$env:OMNI_KIT_ACCEPT_EULA = 'YES'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location -LiteralPath $root
[IO.Directory]::CreateDirectory($evaluation) | Out-Null

$state = [ordered]@{ dataset = $Dataset; run = $Run; layout = $Layout; target = $Target; steps = $Steps; stage = 'starting'; evaluation = @() }
function Set-Stage([string]$Stage) {
    $state.stage = $Stage
    $state.updated = Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK'
    $state | ConvertTo-Json -Depth 7 | Set-Content -LiteralPath $stateFile -Encoding UTF8
    Write-Output "[$($state.updated)] $Stage"
}
function Test-Model([string]$Path) {
    foreach ($name in 'config.json', 'model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json', 'train_config.json') {
        if (-not (Test-Path -LiteralPath (Join-Path $Path $name) -PathType Leaf)) { return $false }
    }
    return $true
}

$existing = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]pipeline[\\/]run\.ps1'
}
if ($existing) { throw 'A pipeline job is already running.' }
if (Get-Process kit -ErrorAction SilentlyContinue) { throw 'Isaac Sim (kit.exe) is already running.' }

try {
    # 1. collection + consolidation + verification
    if (-not (Test-Path -LiteralPath (Join-Path $root "datasets/local/$Dataset/meta/info.json"))) {
        Set-Stage 'collecting'
        & (Join-Path $root 'collection_robust/collect.ps1') -Name $Dataset -Target $Target -Layout $Layout -SeedBase $SeedBase -ExpectedSuccess $ExpectedSuccess
    }
    $info = Get-Content -LiteralPath (Join-Path $root "datasets/local/$Dataset/meta/info.json") -Raw | ConvertFrom-Json
    if ($info.total_episodes -ne $Target) { throw "Dataset $Dataset has $($info.total_episodes) episodes, expected $Target." }
    $state.dataset_frames = $info.total_frames

    # 2. training
    $trainingDone = (Test-Model $trained) -and (Test-Path -LiteralPath $trainingLog) -and (Select-String -LiteralPath $trainingLog -SimpleMatch 'End of training' -Quiet)
    if (-not $trainingDone) {
        Set-Stage 'training'
        $arguments = @('-d', 'Ubuntu-26.04', '--cd', $project, '-e', 'bash', "$linuxRoot/pipeline/train.sh", $Run, $Dataset, "$Steps")
        if (Test-Path -LiteralPath $trainingOutput) {
            $last = Get-ChildItem -LiteralPath (Join-Path $trainingOutput 'checkpoints') -Directory -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -match '^\d+$' -and (Test-Model (Join-Path $_.FullName 'pretrained_model')) } |
                Sort-Object Name -Descending | Select-Object -First 1
            if (-not $last) { throw "Training output $trainingOutput exists but has no complete checkpoint to resume." }
            $arguments += "$linuxRoot/training/$Run/checkpoints/$($last.Name)/pretrained_model/train_config.json"
        }
        $ErrorActionPreference = 'Continue'
        & wsl.exe @arguments
        $code = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($code -ne 0 -or -not (Test-Model $trained) -or -not (Select-String -LiteralPath $trainingLog -SimpleMatch 'End of training' -Quiet)) {
            throw "Training failed or the final checkpoint is missing. Exit $code. See $trainingLog."
        }
    }
    $state.model_hash = (Get-FileHash -LiteralPath (Join-Path $trained 'model.safetensors') -Algorithm SHA256).Hash

    # 3. evaluation checkpoints (plain = 25-step chunks as trained; te = temporal ensembling)
    $plain = Join-Path $evaluation 'checkpoint'
    $te = Join-Path $evaluation 'checkpoint_te'
    if (-not (Test-Model $plain)) {
        [IO.Directory]::CreateDirectory($plain) | Out-Null
        Get-ChildItem -LiteralPath $trained -File | Copy-Item -Destination $plain -Force
    }
    if ((Get-FileHash -LiteralPath (Join-Path $plain 'model.safetensors') -Algorithm SHA256).Hash -ne $state.model_hash) { throw 'Evaluation checkpoint failed integrity check.' }
    if (-not (Test-Model $te)) {
        & wsl.exe -d Ubuntu-26.04 -e python3 "$linuxRoot/pipeline/make_te.py" "$linuxRoot/evaluation/$Run/checkpoint" "$linuxRoot/evaluation/$Run/checkpoint_te"
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the temporal-ensembling checkpoint.' }
    }

    # 4. traced rollouts
    $results = @()
    foreach ($group in $Evals) {
        $label, $scene, $mode, $rounds = $group.Split(':')
        $rounds = [int]$rounds
        $out = Join-Path $evaluation $label
        [IO.Directory]::CreateDirectory($out) | Out-Null
        $episodes = Join-Path $out 'episodes.jsonl'
        if (-not (Test-Path -LiteralPath $episodes)) {
            Set-Stage "evaluation_$label"
            $task = if ($scene -eq 'public') { Join-Path $root 'course/eval/toy_blocks_collection_eval.py' } else { Join-Path $root 'evaluation/task3_local_id_eval.py' }
            $ckpt = if ($mode -eq 'te') { $te } else { $plain }
            $trace = Join-Path $out 'trace.jsonl'
            if (Test-Path -LiteralPath $trace) { Remove-Item -LiteralPath $trace }
            $env:TASK3_TRACE_OUTPUT = $trace
            $env:TASK3_TRACE_LIGHTING = 'original'
            $env:TASK3_TRACE_DAMPING = 'original'
            $env:TASK3_TRACE_FRAMES_DIR = Join-Path $out 'frames'
            $log = Join-Path $out 'rollout.log'
            $ErrorActionPreference = 'Continue'
            & 'D:/IsaacSim/5.1.0/python.bat' "$root/run_task3_diagnostic_v2.py" --task $task --policy_checkpoint_path $ckpt --seed 2417 --eval_rounds $rounds --num_envs 4 2>&1 |
                ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
            $code = $LASTEXITCODE
            $ErrorActionPreference = 'Stop'
            $found = Select-String -LiteralPath $log -Pattern '^\[rollout\] per-episode log:\s+(?<path>.+)$' | Select-Object -Last 1
            if ($code -ne 0 -or -not $found -or -not (Select-String -LiteralPath $log -SimpleMatch '[Evaluation] Final success rate:' -Quiet)) {
                throw "Evaluation $label failed or did not finish. Exit $code. See $log."
            }
            Copy-Item -LiteralPath (Join-Path (Join-Path $root 'course') $found.Matches[0].Groups['path'].Value.Trim()) -Destination $episodes
        }
        $records = @(Get-Content -LiteralPath $episodes | ConvertFrom-Json | Where-Object { $_.type -eq 'episode' })
        if ($records.Count -ne $rounds -or @($records | Where-Object { $_.status -notin 'succeeded', 'failed' }).Count) { throw "Evaluation $label has an incomplete episode log." }
        $success = @($records | Where-Object status -EQ 'succeeded').Count
        "$success/$rounds" | Set-Content -LiteralPath (Join-Path $out 'result.txt') -Encoding UTF8
        $results += @{ group = $label; scene = $scene; mode = $mode; episodes = $rounds; success = $success }
        $state.evaluation = $results
    }
    Set-Stage 'done'
} catch {
    $state.error = $_.Exception.Message
    Set-Stage 'failed'
    throw
}
