# Step 0 evaluations for the 100k ACT checkpoint (seed 2417, 20 episodes, 4 envs, traced, round-0 screenshots).
#   te_id      : temporal ensembling (coeff 0.01, one action per inference) on the local ID eval
#   public     : unchanged 100k checkpoint on the official public eval (course/eval, read-only)
# Score rules are untouched; only the checkpoint config differs in te_id.
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$statusFile=Join-Path $PSScriptRoot 'status.txt'
$env:OMNI_KIT_ACCEPT_EULA='YES'
$env:HF_HUB_OFFLINE='1'
$env:PYTHONUNBUFFERED='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$seed=2417
$rounds=20
$envs=4
Set-Location -LiteralPath $root

function Status([string]$Value) {
    "$Value $(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')" | Set-Content -LiteralPath $statusFile -Encoding UTF8
    Write-Output "[$(Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')] $Value"
}

$existing=Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -match '[\\/]step0[\\/]run\.ps1'
}
if ($existing) { throw 'Step 0 job already running.' }
if (Get-Process kit -ErrorAction SilentlyContinue) { throw 'Isaac Sim (kit.exe) is already running.' }

$cases=@(
    @{ name='te_id';  task=(Join-Path $root 'evaluation/task3_local_id_eval.py');
       checkpoint=(Join-Path $root 'evaluation/task3_act_baseline100_long_te_v1/checkpoint');
       out=(Join-Path $root 'evaluation/task3_act_baseline100_long_te_v1/id_eval') },
    @{ name='public'; task=(Join-Path $root 'course/eval/toy_blocks_collection_eval.py');
       checkpoint=(Join-Path $root 'evaluation/task3_act_baseline100_long_v1/checkpoint');
       out=(Join-Path $root 'evaluation/task3_act_baseline100_long_v1/public_eval') }
)

try {
    foreach ($case in $cases) {
        $name=$case.name
        $out=$case.out
        [IO.Directory]::CreateDirectory($out) | Out-Null
        $episodes=Join-Path $out 'episodes.jsonl'
        if (Test-Path -LiteralPath $episodes) { continue }
        $trace=Join-Path $out 'trace.jsonl'
        if (Test-Path -LiteralPath $trace) { Remove-Item -LiteralPath $trace }
        Status $name
        $env:TASK3_TRACE_OUTPUT=$trace
        $env:TASK3_TRACE_LIGHTING='original'
        $env:TASK3_TRACE_DAMPING='original'
        $env:TASK3_TRACE_FRAMES_DIR=(Join-Path $out 'frames')
        $log=Join-Path $out 'rollout.log'
        $ErrorActionPreference='Continue'
        & 'D:/IsaacSim/5.1.0/python.bat' "$root/run_task3_diagnostic_v2.py" --task $case.task --policy_checkpoint_path $case.checkpoint --seed $seed --eval_rounds $rounds --num_envs $envs 2>&1 |
            ForEach-Object { "$_" } | Out-File -FilePath $log -Encoding utf8
        $code=$LASTEXITCODE
        $ErrorActionPreference='Stop'
        $found=Select-String -LiteralPath $log -Pattern '^\[rollout\] per-episode log:\s+(?<path>.+)$' | Select-Object -Last 1
        if ($code -ne 0 -or -not $found -or -not (Select-String -LiteralPath $log -SimpleMatch '[Evaluation] Final success rate:' -Quiet)) {
            throw "Case $name failed or did not finish. Exit $code. See $log."
        }
        Copy-Item -LiteralPath (Join-Path (Join-Path $root 'course') $found.Matches[0].Groups['path'].Value.Trim()) -Destination $episodes
        $records=@(Get-Content -LiteralPath $episodes | ConvertFrom-Json | Where-Object { $_.type -eq 'episode' })
        if ($records.Count -ne $rounds -or @($records | Where-Object { $_.status -notin 'succeeded','failed' }).Count) {
            throw "Case $name has an incomplete episode log."
        }
        $success=@($records | Where-Object status -EQ 'succeeded').Count
        Write-Output "[$name] $success/$rounds"
        "$success/$rounds" | Set-Content -LiteralPath (Join-Path $out 'result.txt') -Encoding UTF8
    }
    Status 'done'
} catch {
    Status ("failed " + $_.Exception.Message)
    throw
}
